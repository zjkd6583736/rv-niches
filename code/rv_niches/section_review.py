import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import zscore
from sklearn.neighbors import BallTree

from .atlas import MAJOR, MYELOID, Atlas
from .design import Design, design, folds
from .neighbours import Neighbourhood, context
from .programmes import STAGES, Float, Index, Mask, Record
from .storage import write_json
from .study import load_field


def maximum_error(first: Float, second: Float) -> float:
    if first.shape != second.shape or first.size == 0:
        raise ValueError("Incompatible spatial observations")
    result = float(np.max(np.abs(first - second)))
    if not math.isfinite(result):
        raise ValueError("Invalid audit value")
    return result


def ball_search(xy: Float, centres: Index, width: int) -> tuple[Index, Float]:
    tree = BallTree(xy, leaf_size=48)
    distances, indices = tree.query(xy[centres], k=width + 2)
    retain = indices != centres[:, None]
    if np.any(retain.sum(axis=1) != width + 1):
        raise ValueError("Missing centre in spatial search")
    ordered = indices[retain].reshape(len(centres), width + 1)
    radii = distances[retain].reshape(len(centres), width + 1)
    tied = np.flatnonzero((np.diff(radii, axis=1) == 0).any(axis=1))
    for row in tied:
        delta = xy - xy[centres[row]]
        squared = np.sum(delta * delta, axis=1)
        squared[centres[row]] = np.inf
        ordered[row] = np.argsort(squared, kind="stable")[: width + 1]
        radii[row] = np.sqrt(squared[ordered[row]])
    return ordered[:, :width], radii[:, :width]


def neighbourhood_review(
    atlas: Atlas, region: Neighbourhood, rows: Index, cells: Index
) -> tuple[Record, Index]:
    centre = region.focal[rows]
    indices, radii = ball_search(atlas.xy[cells], np.searchsorted(cells, centre), 30)
    edges = cells[indices]
    differences = int(np.count_nonzero(edges != region.nearby[rows]))
    types = atlas.subtype[edges]
    counts = []
    residuals = {}
    for i in range(1, 8):
        name = f"Fb{i}"
        frequency = np.count_nonzero(types == name, axis=1) / 30
        counts.append(frequency)
        residuals[name] = maximum_error(frequency, region.local[name][rows])
    stacked = np.asarray(counts)
    for key, start in (("fibroblasts", 0), ("activated", 3)):
        fraction = np.sum(stacked[start:], axis=0)
        residuals[key] = maximum_error(fraction, region.local[key][rows])
        label_set = [f"Fb{i}" for i in range(start + 1, 8)]
        population = cells[np.isin(atlas.subtype[cells], label_set)]
        distances, _ = BallTree(atlas.xy[population]).query(atlas.xy[centre], k=1)
        comparison = region.distance if start == 0 else region.activated_distance
        residuals[key + "_distance"] = maximum_error(distances.ravel(), comparison[rows])
    for name in ("lipid", "matrix", "hypoxia"):
        mean = np.sum(atlas.score(name)[edges], axis=1) / 30
        residuals[name + "_average"] = maximum_error(mean, region.local[name][rows])
    report = {
        "edges": int(edges.size),
        "different_targets": differences,
        "max_errors": residuals,
        "median_radius_15": np.median(radii[:, 14]),
        "median_radius_30": np.median(radii[:, 29]),
        "distinct_neighbours": len(np.unique(edges)),
        "cross_section_edges": int(
            np.count_nonzero(atlas.section[edges] != atlas.section[centre, None])
        ),
    }
    return report, edges


def upper_boundary(values: Float) -> float:
    ordered = np.sort(values)
    position = (len(values) - 1) * 3 / 4
    lower = math.floor(position)
    upper = math.ceil(position)
    return float(ordered[upper] - (upper - position) * (ordered[upper] - ordered[lower]))


def quartile_review(lipid: Float, selected: Mask, signals: dict[str, tuple[Float, Mask]]) -> Record:
    quota = math.ceil(len(lipid) / 4)
    boundary = np.sort(lipid)[-quota]
    unexpected = int(np.count_nonzero(selected & (lipid < boundary)))
    omitted = int(np.count_nonzero(~selected & (lipid > boundary)))
    lipid_count = int(selected.sum())
    conflicts = unexpected + omitted + abs(lipid_count - quota)
    summaries = {}
    for name, (signal, inside) in signals.items():
        cutoff = upper_boundary(signal)
        assignment = signal >= cutoff
        mismatch = int(np.count_nonzero(assignment != inside))
        conflicts += mismatch
        summaries[name] = {
            "threshold": cutoff,
            "selected": int(assignment.sum()),
            "at_boundary": int(np.count_nonzero(signal == cutoff)),
            "lipid_overlap": int(np.count_nonzero(assignment & selected)),
            "assignment_errors": mismatch,
        }
    return {
        "lipid_high": lipid_count,
        "above_boundary": int(np.count_nonzero(lipid > boundary)),
        "ties_available": int(np.count_nonzero(lipid == boundary)),
        "ties_selected": int(np.count_nonzero(selected & (lipid == boundary))),
        "errors": conflicts,
        "niches": summaries,
    }


def expected_features(
    atlas: Atlas, centre: Index, cells: Index, edges: Index, levels: list[str]
) -> tuple[Float, Float, Float, Float]:
    self_scores = np.stack(
        [atlas.score(name)[centre] for name in ("macrophage", "hypoxia")], axis=1
    )
    identity = np.stack([atlas.subtype[centre] == label for label in MYELOID], axis=1)
    own = np.concatenate((zscore(self_scores), identity), axis=1)
    major = atlas.major[edges]
    indicator = major[:, :, None] == np.arange(len(MAJOR))
    xy = np.column_stack([atlas.score("matrix")[cells], atlas.score("hypoxia")[cells]])
    positions = np.searchsorted(cells, edges)
    signal = zscore(xy, axis=0)[positions]
    graph = np.dstack((indicator, signal))
    local = zscore(xy[positions].sum(axis=1) / edges.shape[1], axis=0)
    labels = atlas.subtype[edges]
    fine = (
        np.column_stack([np.count_nonzero(labels == level, axis=1) for level in levels])
        / edges.shape[1]
    )
    return own, graph, local, fine


def input_review(
    atlas: Atlas,
    region: Neighbourhood,
    features: Design,
    rows: Index,
    cells: Index,
    nearest: Index,
    levels: list[str],
) -> Record:
    centre = region.focal[rows]
    own, graph, local, details = expected_features(atlas, centre, cells, nearest, levels)
    shares = graph[:, :, : len(MAJOR)].mean(axis=1)
    combined = np.column_stack((own, shares, local))
    matrices = {
        "self": own,
        "fair": combined,
        "mlp": combined,
        "composition": np.column_stack([shares, local[:, 0]]),
        "subtype": np.column_stack([own, details]),
    }
    errors = {"graph": maximum_error(graph, features.neighbours[rows])}
    dimensions = {}
    for name, expected in matrices.items():
        actual = features.comparator(name)[rows]
        errors[name] = maximum_error(actual, expected)
        dimensions[name] = actual.shape[1]
    return {
        "edges": int(nearest.size),
        "neighbour_width": graph.shape[-1],
        "focal_width": own.shape[1],
        "comparator_widths": dimensions,
        "absolute_errors": errors,
        "label_errors": int(np.count_nonzero(features.labels[rows] != region.lipid_high[rows])),
    }


def section_review(atlas: Atlas, region: Neighbourhood, features: Design) -> Record:
    levels = sorted(set(atlas.subtype.tolist()))
    seen = np.zeros(len(region.focal), dtype=np.int64)
    sections = []
    for fold in folds(features):
        rows = fold.held
        centre = region.focal[rows]
        section_id = atlas.section[centre[0]]
        cells = np.flatnonzero(atlas.section == section_id)
        expected = cells[np.isin(atlas.subtype[cells], MYELOID)]
        if not np.array_equal(expected, np.sort(centre)):
            raise ValueError("Held-out section is incomplete")
        if np.any(atlas.section[region.focal[fold.fit]] == section_id):
            raise ValueError("Mixed training and evaluation sections")
        seen[rows] += 1
        spatial, edges = neighbourhood_review(atlas, region, rows, cells)
        labels = quartile_review(
            atlas.score("lipid")[centre],
            region.lipid_high[rows],
            {
                "activated": (region.local["activated"][rows], region.activated[rows]),
                "matrix": (region.local["matrix"][rows], region.matrix_high[rows]),
            },
        )
        inputs = input_review(atlas, region, features, rows, cells, edges[:, :15], levels)
        largest = max(*inputs["absolute_errors"].values(), *spatial["max_errors"].values())
        counts = [
            spatial["different_targets"],
            spatial["cross_section_edges"],
            labels["errors"],
            inputs["label_errors"],
        ]
        sections.append(
            {
                "fold": fold.number,
                "stage": STAGES[fold.stage],
                "status": "PASS" if largest < 1e-9 and not any(counts) else "FAIL",
                "tissue_cells": len(cells),
                "focal_cells": len(rows),
                "neighbourhood": spatial,
                "quartiles": labels,
                "inputs": inputs,
            }
        )
    return {
        "method": "Section-local ball-tree search with full distance sorting at equal radii. Feature reconstruction uses class indicators and population z-scores within section.",
        "tolerance": 1e-9,
        "once_held_out": int(np.count_nonzero(seen == 1)),
        "sections": sections,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Review neighbourhoods and model inputs across donor sections"
    )
    parser.add_argument("--work", type=Path, default=Path("scratch"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    config = json.loads((args.output / "settings.json").read_text())
    atlas = load_field(args.work)
    region = context(atlas, config["engineering"]["seed"])
    features = design(atlas, region)
    write_json(args.output / "section_review.json", section_review(atlas, region, features))


if __name__ == "__main__":
    main()
