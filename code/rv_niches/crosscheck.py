import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from .atlas import Atlas
from .design import Design, design
from .neighbours import Neighbourhood, context
from .programmes import Float, Index, Mask, Record
from .seurat import read_xenium
from .storage import deposit, write_json


def difference(actual: Float, expected: Float, tolerance: float) -> Record:
    if actual.shape != expected.shape:
        raise ValueError("Incompatible numerical reference")
    error = np.abs(actual - expected)
    if not np.isfinite(error).all():
        raise ValueError("Invalid numerical comparison")
    maximum = float(error.max())
    return {
        "status": "PASS" if maximum <= tolerance else "FAIL",
        "entries": actual.size,
        "maximum_absolute_error": maximum,
        "tolerance": tolerance,
    }


def check_normalization(data: Path, atlas: Atlas) -> Record:
    source = deposit(data, "GSE345643", "ambient_corrected_568651cells.rds")
    raw, symbols, _ = read_xenium(source)
    chosen = ("LPL", "CD36", "PPARG", "PLIN4", "TREM2")
    weights = np.zeros(len(symbols))
    for gene in chosen:
        weights[symbols.index(gene)] = 1 / len(chosen)
    raw_means = np.empty(raw.shape[1])
    for start in range(0, raw.shape[1], 2048):
        stop = min(start + 2048, raw.shape[1])
        columns = raw[:, start:stop].toarray().T
        totals = np.sum(columns, axis=1)
        scaled = columns / totals[:, None] * 100
        logged = np.log(1 + scaled)
        raw_means[start:stop] = (logged * weights).sum(axis=1)
    mean = math.fsum(raw_means) / len(raw_means)
    variance = math.fsum((raw_means - mean) ** 2) / len(raw_means)
    expected = (raw_means - mean) / math.sqrt(variance)
    comparison = difference(atlas.scores[:, 0], expected, 1e-10)
    comparison["features"] = list(chosen)
    comparison["method"] = "Dense all-gene blocks and a five-element weight vector"
    return comparison


def check_geometry(atlas: Atlas, region: Neighbourhood) -> Record:
    compared = 0
    mismatches = 0
    scores = []
    expected_scores = []
    for section in np.unique(atlas.section):
        cells = np.flatnonzero(atlas.section == section)
        target = np.where(atlas.section[region.focal] == section)[0]
        positions = np.linspace(0, len(target) - 1, 5, dtype=int)
        for row in target[positions]:
            centre = region.focal[row]
            delta = atlas.xy[cells] - atlas.xy[centre]
            dist = np.hypot(delta[:, 0], delta[:, 1])
            dist[cells == centre] = np.inf
            ordering = np.argsort(dist, kind="stable")
            neighbours = cells[ordering[:30]]
            mismatches += int(np.sum(neighbours != region.nearby[row]))
            compared += len(neighbours)
            fibroblast = np.isin(
                atlas.subtype[cells], ["Fb1", "Fb2", "Fb3", "Fb4", "Fb5", "Fb6", "Fb7"]
            )
            active = np.isin(atlas.subtype[cells], ["Fb4", "Fb5", "Fb6", "Fb7"])
            expected_scores.extend(
                [
                    float(np.min(dist[fibroblast])),
                    float(np.min(dist[active])),
                    float(np.sum(active[ordering[:30]])) / 30,
                    math.fsum(atlas.scores[neighbours, 3]) / 30,
                ]
            )
            scores.extend(
                [
                    region.distance[row],
                    region.activated_distance[row],
                    region.local["activated"][row],
                    region.local["matrix"][row],
                ]
            )
    result = difference(np.array(scores), np.array(expected_scores), 1e-10)
    result["edges_checked"] = compared
    result["edge_mismatches"] = mismatches
    if mismatches:
        result["status"] = "FAIL"
    return result


def metric_reference(actual: Mask, values: Float) -> Record:
    positive, negative = values[actual], values[~actual]
    wins = 0.0
    for start in range(0, len(positive), 160):
        block = positive[start : start + 160, None]
        wins += float((block > negative).sum()) + float((block == negative).sum()) / 2
    area = wins / (len(positive) * len(negative))
    order = np.argsort(-values, kind="stable")
    tp = np.cumsum(actual[order])
    boundaries = np.flatnonzero(np.r_[np.diff(values[order]) != 0, True])
    gained = np.diff(np.r_[0, tp[boundaries]])
    precision = tp[boundaries] / (boundaries + 1)
    average_precision = np.dot(gained, precision) / len(positive)
    error = math.fsum((float(y) - p) ** 2 for y, p in zip(actual, values, strict=True))
    return {"auroc": area, "auprc": average_precision, "brier": error / len(actual)}


def independent_fold(state: Record, matrix: Design, rows: Index) -> tuple[Float, Float]:
    weights = {name: tensor.numpy() for name, tensor in state["network"].items()}
    scores = []
    masses = []
    for start in range(0, len(rows), 512):
        batch = rows[start : start + 512]
        x = matrix.own[batch].astype(np.float32)
        z = matrix.neighbours[batch].astype(np.float32)
        query = np.einsum("bi,oi->bo", x, weights["self_map.weight"]) + weights["self_map.bias"]
        values = (
            np.einsum("bki,oi->bko", z, weights["context_map.weight"]) + weights["context_map.bias"]
        )
        align = np.einsum("bkh,h->bk", np.tanh(values + query[:, None]), weights["alignment"])
        exponent = np.exp(align - np.max(align, axis=1, keepdims=True))
        normalized = exponent / np.sum(exponent, axis=1, keepdims=True)
        context_vector = np.einsum("bk,bkh->bh", normalized, values)
        self_w, context_w = np.split(weights["readout.weight"].ravel(), 2)
        linear = query @ self_w + context_vector @ context_w + weights["readout.bias"][0]
        scores.append(expit(linear))
        masses.append(np.einsum("bk,bkc->bc", normalized, z[:, :, :12]))
    return np.concatenate(scores).astype(float), np.vstack(masses).astype(float)


def check_saved_folds(matrix: Design, folder: Path, reported: Record) -> Record:
    all_scores = np.full(len(matrix.labels), np.nan)
    all_shares = np.zeros((len(all_scores), 12))
    counts = np.zeros(len(matrix.labels), dtype=int)
    fold_checks = []
    for i, section in enumerate(sorted(set(matrix.section)), 1):
        state = torch.load(folder / f"section_{i:02d}.pt", weights_only=True, map_location="cpu")
        rows = np.where(matrix.section == section)[0]
        train = matrix.labels[matrix.section != section]
        reference = reported["folds"][i - 1]
        training = reference["training"]["slin_gat"]
        estimated, shares = independent_fold(state, matrix, rows)
        counts[rows] += 1
        all_scores[rows] = estimated
        all_shares[rows] = shares
        target = reference["performance"]["slin_gat"]
        metrics = metric_reference(matrix.labels[rows], estimated)
        differences = {key: abs(value - target[key]) for key, value in metrics.items()}
        steps = {int(v["step"]) for v in state["optimizer"]["state"].values()}
        settings_match = (
            steps == {18 * math.ceil(len(train) / 4096)}
            and len(state["history"]) == 18
            and np.isfinite(state["history"]).all()
            and math.isclose(
                training["positive_weight"], float((~train).sum() / train.sum()), rel_tol=1e-6
            )
            and training["held_n"] == len(rows)
            and training["fit_n"] == len(train)
        )
        fold_checks.append(
            {
                "fold": i,
                "status": "PASS" if settings_match and max(differences.values()) < 1e-4 else "FAIL",
                "absolute_errors": differences,
                "steps": sorted(steps),
                "samples": len(rows),
            }
        )
    pooled = metric_reference(matrix.labels, all_scores)
    target = reported["pooled"]["slin_gat"]
    errors = {key: abs(value - target[key]) for key, value in pooled.items()}
    attention_error = []
    labels = (
        "CM",
        "EC",
        "FB",
        "Myeloid",
        "PC",
        "SM",
        "Adipo",
        "NKT",
        "LEC",
        "Endo",
        "Neuron",
        "Epi",
    )
    for name, col in zip(labels, all_shares.T, strict=True):
        expected = reported["attention"][name]
        for group, mask in (("high", matrix.labels), ("low", ~matrix.labels)):
            attention_error.append(abs(expected[group] - col[mask].mean()))
    success = (
        all(check["status"] == "PASS" for check in fold_checks)
        and np.all(counts == 1)
        and max(errors.values()) < 1e-5
        and max(attention_error) < 1e-6
    )
    return {
        "status": "PASS" if success else "FAIL",
        "method": "NumPy contractions, pair counting and precision at grouped score thresholds",
        "folds": fold_checks,
        "once_held_out": int((counts == 1).sum()),
        "pooled": pooled,
        "absolute_errors": errors,
        "max_attention_error": max(attention_error),
        "tolerances": {"fold": 1e-4, "pooled": 1e-5, "attention": 1e-6},
    }


def run(data: Path, work: Path, output: Path, states: Path) -> None:
    torch.set_num_threads(1)
    config = json.loads((output / "settings.json").read_text())
    atlas = Atlas.load(work / "field.npz")
    region = context(atlas, config["engineering"]["seed"])
    features = design(atlas, region)
    report = json.loads((output / "models.json").read_text())
    evidence = {
        "normalization": check_normalization(data, atlas),
        "neighbours": check_geometry(atlas, region),
        "model_metrics": check_saved_folds(features, states, report),
    }
    write_json(output / "independent.json", evidence)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check atlas arithmetic and held-out metrics")
    parser.add_argument("--data", type=Path, default=Path("geo"))
    parser.add_argument("--work", type=Path, default=Path("scratch"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--states", type=Path)
    options = parser.parse_args()
    run(options.data, options.work, options.output, options.states or options.work / "states")


if __name__ == "__main__":
    main()
