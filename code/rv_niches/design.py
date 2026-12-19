from dataclasses import dataclass

import numpy as np

from .atlas import MAJOR, MYELOID, Atlas, encode
from .neighbours import GRAPH_K, Neighbourhood
from .programmes import Float, Index, Mask, protect_inputs, standardize

COMPARATORS = ("composition", "self", "fair", "subtype")
MODELS = ("slin_gat", *COMPARATORS, "mlp")


def by_section(matrix: Float, units: Index) -> Float:
    if len(matrix) != len(units):
        raise ValueError("Section labels must align with features")
    scaled = np.empty_like(matrix, dtype=np.float64)
    for donor in np.unique(units):
        rows = units == donor
        scaled[rows] = standardize(matrix[rows])
    return scaled


def fractions(labels: Index, categories: int) -> Float:
    if labels.ndim != 2 or labels.shape[1] == 0:
        raise ValueError("Expected a neighbour index matrix")
    if np.any(labels < 0) or np.any(labels >= categories):
        raise ValueError("Invalid class index")
    result = np.zeros((len(labels), categories))
    np.add.at(result, (np.arange(len(labels))[:, None], labels), 1)
    return np.asarray(result / labels.shape[1], dtype=np.float64)


@dataclass(frozen=True)
class Design:
    own: Float
    neighbours: Float
    major: Index
    local: Float
    detailed: Float
    section: Index
    stage: Index
    labels: Mask

    def comparator(self, name: str) -> Float:
        if name == "self":
            return self.own
        if name == "subtype":
            return np.column_stack([self.own, self.detailed])
        composition = fractions(self.major, len(MAJOR))
        if name == "composition":
            return np.column_stack([composition, self.local[:, 0]])
        if name in ("fair", "mlp"):
            return np.column_stack([self.own, composition, self.local])
        raise ValueError(f"Unknown comparator {name}")

    def check(self) -> None:
        n = len(self.labels)
        shape = (n, GRAPH_K, len(MAJOR) + 2)
        if self.neighbours.shape != shape or self.own.shape != (n, len(MYELOID) + 2):
            raise ValueError("Incorrect graph features")
        if not np.array_equal(self.neighbours[:, :, :-2].argmax(axis=2), self.major):
            raise ValueError("Incorrect class mapping")
        if not np.all(self.neighbours[:, :, :-2].sum(axis=2) == 1):
            raise ValueError("Expected one major class per neighbour")
        if self.labels.dtype != bool or self.labels.ndim != 1:
            raise ValueError("Expected binary lipid state")
        for block in (
            self.own,
            self.neighbours,
            self.local,
            self.detailed,
            self.section,
            self.stage,
        ):
            if len(block) != n or not np.isfinite(block).all():
                raise ValueError("Non-finite or unaligned design")


def design(atlas: Atlas, region: Neighbourhood) -> Design:
    protect_inputs(("macrophage", "hypoxia", "matrix"))
    focal = region.focal
    units = atlas.section[focal]
    nearby = region.nearby[:, :GRAPH_K]
    own = np.column_stack([atlas.score("macrophage")[focal], atlas.score("hypoxia")[focal]])
    codes = encode(atlas.subtype[focal], MYELOID)
    own_features = np.column_stack([by_section(own, units), np.eye(len(MYELOID))[codes]])
    major = atlas.major[nearby]
    continuous = np.column_stack([atlas.score("matrix"), atlas.score("hypoxia")])
    scaled = by_section(continuous, atlas.section)
    neighbour_features = np.concatenate([np.eye(len(MAJOR))[major], scaled[nearby]], axis=2)
    local = by_section(continuous[nearby].mean(axis=1), units)
    levels, subtype_codes = np.unique(atlas.subtype, return_inverse=True)
    fine = fractions(subtype_codes[nearby], len(levels))
    result = Design(
        own_features,
        neighbour_features,
        major,
        local,
        fine,
        units,
        atlas.stage[focal],
        region.lipid_high,
    )
    result.check()
    return result


@dataclass(frozen=True)
class Fold:
    number: int
    stage: int
    fit: Index
    held: Index

    def validate(self, matrix: Design) -> None:
        if np.intersect1d(self.fit, self.held).size:
            raise ValueError("Overlapping cell sets")
        if np.intersect1d(matrix.section[self.fit], matrix.section[self.held]).size:
            raise ValueError("Section leakage")
        for rows in (self.fit, self.held):
            if np.unique(matrix.labels[rows]).size != 2:
                raise ValueError("Both outcome classes are required per split")
        if np.unique(matrix.section[self.held]).size != 1:
            raise ValueError("Validation must cover a single donor")
        if np.unique(matrix.stage[self.held]).size != 1:
            raise ValueError("Inconsistent disease stage")


def folds(matrix: Design) -> list[Fold]:
    partitions = []
    seen = np.zeros(len(matrix.labels), dtype=int)
    for i, group in enumerate(np.unique(matrix.section), 1):
        fit = np.flatnonzero(matrix.section != group)
        held = np.flatnonzero(matrix.section == group)
        fold = Fold(i, int(matrix.stage[held[0]]), fit, held)
        fold.validate(matrix)
        partitions.append(fold)
        seen[held] += 1
    if not np.all(seen == 1):
        raise ValueError("Incomplete validation coverage")
    return partitions
