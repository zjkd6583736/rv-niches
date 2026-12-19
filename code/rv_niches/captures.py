import csv
import gzip
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix

from .programmes import Index, Record


def align_axis(labels: list[str], lookup: dict[str, int]) -> Index:
    if len(labels) != len(set(labels)) or not labels:
        raise ValueError("Empty or repeated regional axis")
    try:
        return np.asarray([lookup[key] for key in labels], dtype=np.int64)
    except KeyError:
        raise ValueError("Regional feature or barcode missing from merged object") from None


def read_region(path: Path, genes: list[str], merged: dict[str, int]) -> tuple[csc_matrix, Index]:
    import h5py

    with h5py.File(path, "r") as source:
        group = source["matrix"]
        features = group["features/name"].asstr()[:].tolist()
        types = group["features/feature_type"].asstr()[:]
        cells = group["barcodes"].asstr()[:].tolist()
        shape = tuple(group["shape"][:])
        if shape != (len(genes), len(cells)) or len(features) != len(genes):
            raise ValueError("Incompatible regional dimensions")
        if len(types) != len(features) or not np.all(types == "Gene Expression"):
            raise ValueError("Expected a Xenium gene panel")
        rows = align_axis(features, {name: i for i, name in enumerate(genes)})
        columns = align_axis(cells, merged)
        matrix = csc_matrix(
            (group["data"][:], group["indices"][:], group["indptr"][:]), shape=shape
        )
    matrix.check_format(full_check=True)
    if (
        not matrix.has_canonical_format
        or not np.isfinite(matrix.data).all()
        or np.any(matrix.data < 0)
    ):
        raise ValueError("Invalid regional sparse counts")
    return matrix[np.argsort(rows), :], columns


def check_annotations(path: Path, columns: Index, meta: Record) -> Record:
    centroids = {}
    observed: Counter[tuple[str, str]] = Counter()
    ids = set()
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            point = (float(row["x_centroid"]), float(row["y_centroid"]))
            if not row["cell_id"] or row["cell_id"] in ids or point in centroids:
                raise ValueError("Ambiguous capture annotations")
            ids.add(row["cell_id"])
            key = (row["patient"], row["group"])
            observed[key] += 1
            centroids[point] = (*key, row["cell_type_rctd_doublet"])
    retained: Counter[tuple[str, str]] = Counter()
    points = set()
    unmatched = 0
    conflicts = 0
    for i in columns:
        pair = (meta["patient"][i], meta["group"][i])
        retained[pair] += 1
        location = (meta["x_centroid"][i], meta["y_centroid"][i])
        if location in points:
            raise ValueError("Duplicate cell coordinates within capture")
        points.add(location)
        label = centroids.get(location)
        if label is None:
            unmatched += 1
        elif label[:2] != pair:
            raise ValueError("Stage or section differs for a shared centroid")
        elif label[2] != meta["cell_type_rctd_doublet"][i]:
            conflicts += 1
    if set(observed) != set(retained) or retained - observed:
        raise ValueError("Inconsistent capture populations")
    matched = len(columns) - unmatched
    return {
        "stats_rows": len(ids),
        "shared_centroids": matched,
        "unmatched_atlas_centroids": unmatched,
        "unmatched_stats_centroids": len(ids) - matched,
        "major_label_agreements": matched - conflicts,
        "major_label_conflicts": conflicts,
        "shared_label_equality": "FAIL" if conflicts else ("PASS" if matched else "NOT_RUN"),
    }


def compare_regions(
    directory: Path, rows: list[dict[str, str]], counts: csc_matrix, genes: list[str], meta: Record
) -> Record:
    merged = {name: i for i, name in enumerate(meta["barcode"])}
    if len(merged) != counts.shape[1]:
        raise ValueError("Merged barcode index is ambiguous")
    seen = np.zeros(counts.shape[1], dtype=bool)
    sections: set[str] = set()
    reports = []
    for row in rows:
        region = row["title"].rsplit(" ", 1)[-1]
        gsm = row["gsm"]
        if not re.fullmatch(r"\d+_Region\d+", region) or not re.fullmatch(r"GSM\d+", gsm):
            raise ValueError("Unrecognised Xenium capture")
        stem = f"{gsm}_{region}_"
        matrix, columns = read_region(
            directory / (stem + "ambient_corrected_matrix.h5"), genes, merged
        )
        if seen[columns].any():
            raise ValueError("Barcode assigned to multiple captures")
        seen[columns] = True
        if (counts[:, columns] != matrix).nnz:
            raise ValueError("Regional counts differ from the merged assay")
        stages = Counter(meta["group"][columns].tolist())
        if set(stages) != {item.strip() for item in row["treatment"].split(";")}:
            raise ValueError("Stage composition differs from the GEO sample")
        donors = set(meta["patient"][columns].tolist())
        if sections.intersection(donors):
            raise ValueError("A section spans multiple capture regions")
        sections.update(donors)
        review = check_annotations(directory / (stem + "cells_stats.csv.gz"), columns, meta)
        reports.append(
            {
                "accession": gsm,
                "sections": len(donors),
                "cells": len(columns),
                "stages": dict(stages),
                "counts_equal": "PASS",
                **review,
            }
        )
    if not seen.all():
        raise ValueError("Regional matrices do not cover the merged assay")
    totals = {
        key: sum(report[key] for report in reports)
        for key in (
            "sections",
            "cells",
            "stats_rows",
            "shared_centroids",
            "unmatched_atlas_centroids",
            "unmatched_stats_centroids",
            "major_label_agreements",
            "major_label_conflicts",
        )
    }
    return {
        "count_join": "Complete barcode and gene name, with exact sparse value comparison",
        "label_join": "Unique exact centroid within each capture for comparison only",
        "analysis_labels": "Merged Xenium metadata only",
        "totals": totals,
        "regions": reports,
    }
