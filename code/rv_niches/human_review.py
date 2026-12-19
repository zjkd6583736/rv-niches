import argparse
import csv
import gzip
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

from scipy.special import fdtrc, stdtr

from .programmes import BULK, Record
from .storage import write_json


def average_ranks(values: list[float]) -> list[float]:
    ordered = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        middle = (start + 1 + end) / 2
        for position in range(start, end):
            result[ordered[position]] = middle
        start = end
    return result


def group_reference(labels: list[int], scores: list[float]) -> Record:
    if len(labels) != len(scores) or set(labels) != {0, 1, 2}:
        raise ValueError("Expected three ordered groups")
    stage_ranks = average_ranks([float(group) for group in labels])
    value_ranks = average_ranks(scores)
    rho = statistics.correlation(stage_ranks, value_ranks)
    n = len(scores)
    statistic = abs(rho) * math.sqrt((n - 2) / (1 - rho**2))
    p = 2 * stdtr(n - 2, -statistic)
    sections = [
        [x for x, group in zip(scores, labels, strict=True) if group == j] for j in range(3)
    ]
    averages = list(map(statistics.fmean, sections))
    grand = statistics.fmean(scores)
    between = sum(
        len(section) * (m - grand) ** 2 for section, m in zip(sections, averages, strict=True)
    )
    residual = sum((x - averages[group]) ** 2 for x, group in zip(scores, labels, strict=True))
    f = (between / 2) / (residual / (n - 3))
    return {"rho": rho, "p": float(p), "anova_p": float(fdtrc(2, n - 3, f)), "means": averages}


def raw_human_atlas(directory: Path) -> tuple[list[int], dict[str, list[float]]]:
    annotation = directory / "GSE345645_series_matrix.txt.gz"
    with gzip.open(annotation, "rt") as stream:
        line = next(row for row in stream if row.startswith("!Sample_title"))
    stages = {"NF": 0, "pRV": 1, "RVF": 2}
    groups = {
        sample: stages[stage] for sample, stage in re.findall(r"RV_(P\d+)_(NF|pRV|RVF)", line)
    }
    genes = set().union(*BULK.values())
    selected: dict[str, list[float]] = {}
    with gzip.open(directory / "GSE345645_gene_counts.csv.gz", "rt") as stream:
        table = csv.reader(stream)
        names = next(table)[1:]
        labels = [groups[name] for name in names]
        for row in table:
            if row[0].upper() in genes:
                selected[row[0].upper()] = [float(x) for x in row[1:]]
    return labels, selected


def raw_failure_series(directory: Path) -> tuple[list[int], dict[str, list[float]]]:
    path = directory / "GSE120852_Heart_BiV_Results.csv.gz"
    symbols = set().union(*BULK.values())
    blocks: dict[str, list[list[float]]] = defaultdict(list)
    with gzip.open(path, "rt", encoding="latin1") as stream:
        rows = csv.reader(stream)
        header = next(row for row in rows if row and row[0] == "test_id")
        positions = {}
        for index, column in enumerate(header):
            match = re.fullmatch(r"FPKM_\s*(NF|LV-HF|BiV-HF)_RV[1-5]", column)
            if match:
                positions[index] = ("NF", "LV-HF", "BiV-HF").index(match[1])
        if len(positions) != 15:
            raise ValueError("Unexpected right ventricle FPKM coverage")
        for row in rows:
            if row and row[1].strip().upper() in symbols:
                blocks[row[1].strip().upper()].append([float(row[i]) for i in positions])
    values = {}
    for name, vectors in blocks.items():
        values[name] = [math.fsum(column) for column in zip(*vectors, strict=True)]
    return list(positions.values()), values


def score_reference(genes: list[str], values: dict[str, list[float]]) -> list[float]:
    profiles = []
    for gene in genes:
        if gene not in values:
            continue
        logged = [math.log2(1 + y) for y in values[gene]]
        mean = statistics.fmean(logged)
        sd = statistics.stdev(logged)
        if sd > 0:
            profiles.append([(x - mean) / sd for x in logged])
    if not profiles:
        raise ValueError("No variable member genes")
    return [statistics.fmean(column) for column in zip(*profiles, strict=True)]


def check_human(directory: Path, stored: Record) -> Record:
    reports = {}
    for series, reader in (("GSE345645_RV", raw_human_atlas), ("GSE120852_RV", raw_failure_series)):
        labels, counts = reader(directory)
        result = {}
        for name, symbols in BULK.items():
            expected = group_reference(labels, score_reference(symbols, counts))
            initial = stored[series]["programmes"][name]["statistics"]
            errors = {key: abs(initial[key] - expected[key]) for key in ("rho", "p", "anova_p")}
            group_means = [record["mean"] for record in initial["groups"].values()]
            errors["group_mean"] = max(
                abs(x - y) for x, y in zip(group_means, expected["means"], strict=True)
            )
            result[name] = {
                "status": "PASS" if max(errors.values()) < 1e-10 else "FAIL",
                "samples": len(labels),
                "absolute_error": errors,
            }
        reports[series] = result
    return {
        "method": "Independent CSV selection and scalar log2 scores with midrank correlation and between-group sums of squares",
        "absolute_tolerance": 1e-10,
        "checks": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ordered human bulk contrasts")
    parser.add_argument("--data", type=Path, default=Path("geo"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    original = json.loads((args.output / "bulk.json").read_text())
    write_json(args.output / "human_review.json", check_human(args.data, original["studies"]))


if __name__ == "__main__":
    main()
