from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csc_matrix

from .captures import compare_regions
from .programmes import PANEL, STAGES, Float, Index, Mask, Record, Str, coverage, standardize
from .seurat import read_xenium
from .storage import annotations, atomic, deposit

MYELOID = ("CCR2- rMac1", "CCR2- rMac2", "CCR2+ rMac", "iMac", "TREM2 Mac", "Mono", "DCs")
MAJOR = ("CM", "EC", "FB", "Myeloid", "PC", "SM", "Adipo", "NKT", "LEC", "Endo", "Neuron", "Epi")
FIBROBLAST = tuple(f"Fb{i}" for i in range(1, 8))
ACTIVE = FIBROBLAST[3:]


def encode(values: Str, classes: tuple[str, ...]) -> Index:
    index = {name: i for i, name in enumerate(classes)}
    if len(index) != len(classes):
        raise ValueError("Repeated category")
    result = np.full(len(values), -1, dtype=np.int64)
    for label, i in index.items():
        result[values == label] = i
    if (result < 0).any():
        raise ValueError("Unrecognised atlas category")
    return result


@dataclass(frozen=True)
class Atlas:
    xy: Float
    section: Index
    stage: Index
    subtype: Str
    major: Index
    scores: Float
    illustration: Mask

    def check(self) -> None:
        n = len(self.section)
        if self.xy.shape != (n, 2) or self.scores.shape != (n, len(PANEL)):
            raise ValueError("Inconsistent cell axis")
        for col in (self.stage, self.subtype, self.major, self.illustration, self.section):
            if col.shape != (n,):
                raise ValueError("Inconsistent annotation length")
        if not np.isfinite(self.xy).all() or not np.isfinite(self.scores).all():
            raise ValueError("Invalid coordinates or scores")
        if n == 0 or (self.major < 0).any() or (self.major >= len(MAJOR)).any():
            raise ValueError("Invalid major cell types")
        if (self.stage < 0).any() or (self.stage >= len(STAGES)).any():
            raise ValueError("Unrecognised stage")
        for unit in np.unique(self.section):
            if len(np.unique(self.stage[self.section == unit])) != 1:
                raise ValueError("A section spans multiple stages")
        if np.any(self.stage[self.illustration] != STAGES.index("RVF")):
            raise ValueError("Figure field must be a failing section")

    def score(self, name: str) -> Float:
        return self.scores[:, list(PANEL).index(name)]

    def myeloid(self) -> Index:
        return np.flatnonzero(np.isin(self.subtype, MYELOID)).astype(np.int64)

    def save(self, path: Path) -> None:
        self.check()
        arrays = {field.name: getattr(self, field.name) for field in fields(self)}
        with atomic(path) as temporary:
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, **arrays)

    @classmethod
    def load(cls, path: Path) -> "Atlas":
        with np.load(path, allow_pickle=False) as archive:
            data = cls(**{key: archive[key] for key in archive.files})
        data.check()
        return data


def cell_programmes(matrix: csc_matrix, genes: list[str]) -> tuple[Float, Record]:
    if matrix.shape[0] != len(genes):
        raise ValueError("Panel length differs from assay")
    library = np.asarray(matrix.sum(axis=0), dtype=np.float64).ravel()
    if np.any(library <= 0) or not np.isfinite(library).all():
        raise ValueError("Invalid cell library")
    if (matrix.data < 0).any():
        raise ValueError("Negative expression")
    groups = coverage(genes, PANEL)
    summaries = {}
    signals = []
    for name, group in groups.items():
        selected = matrix[group.indices].toarray().astype(np.float64)
        logged = np.log1p(selected * (100.0 / library))
        raw = logged.mean(axis=0)
        signals.append(standardize(raw))
        summaries[name] = dict(group.summary(), raw_mean=raw.mean(), raw_sd=raw.std())
    return np.column_stack(signals), summaries


def build_atlas(directory: Path, verify_captures: bool = False) -> tuple[Atlas, Record]:
    accession = "GSE345643"
    rows = annotations(directory, accession)
    if len(rows) != 6 or not all(
        "Xenium" in row["title"] and row["tissue"].startswith("right ventricle") for row in rows
    ):
        raise ValueError("Expected spatial sample annotations")
    file = deposit(directory, accession, "ambient_corrected_568651cells.rds")
    counts, genes, meta = read_xenium(file)
    if counts.shape != (477, 568651):
        raise ValueError("Incorrect GSE345643 assay dimensions")
    scores, genes_used = cell_programmes(counts, genes)
    donors, section = np.unique(meta["patient"], return_inverse=True)
    xy = np.column_stack([meta["x_centroid"], meta["y_centroid"]]).astype(np.float64)
    stage = encode(meta["group"], STAGES)
    major = encode(meta["cell_type_rctd_doublet"], MAJOR)
    failing = np.bincount(section[stage == STAGES.index("RVF")], minlength=len(donors))
    illustration = section == np.argmax(failing)
    atlas = Atlas(xy, section, stage, meta["cell_type_seurat"], major, scores, illustration)
    atlas.check()
    stages = [int(stage[section == i][0]) for i in range(len(donors))]
    if np.bincount(stages).tolist() != [3, 3, 3]:
        raise ValueError("Unexpected number of sections per stage")
    myeloid = atlas.myeloid()
    summary: dict[str, Any] = {
        "accession": accession,
        "capture_regions": len(rows),
        "sections": len(donors),
        "cells": len(section),
        "genes": len(genes),
        "nonzero": counts.nnz,
        "myeloid": len(myeloid),
        "programme_coverage": genes_used,
        "annotations": {"subtype": "cell_type_seurat", "major": "cell_type_rctd_doublet"},
        "major_counts": dict(zip(MAJOR, np.bincount(major), strict=True)),
        "stage_counts": dict(zip(STAGES, np.bincount(stage), strict=True)),
    }
    if verify_captures:
        summary["capture_review"] = compare_regions(directory, rows, counts, genes, meta)
    return atlas, summary
