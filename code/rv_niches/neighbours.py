from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .atlas import ACTIVE, FIBROBLAST, Atlas
from .programmes import Float, Index, Mask

NICHE_K = 30
GRAPH_K = 15


def section_neighbours(xy: Float, targets: Index, k: int) -> Index:
    if k < 1 or len(xy) <= k:
        raise ValueError("Insufficient cells for requested neighbourhood")
    if targets.size == 0 or (targets < 0).any() or (targets >= len(xy)).any():
        raise ValueError("Invalid focal cell indices")
    tree = cKDTree(xy)
    distances, indices = tree.query(xy[targets], k=min(len(xy), k + 2))
    result = np.empty((len(targets), k), dtype=np.int64)
    for row, cell in enumerate(targets):
        keep = indices[row] != cell
        candidates = indices[row][keep]
        radii = distances[row][keep]
        if len(candidates) > k and radii[k - 1] == radii[k]:
            radius = np.nextafter(radii[k], np.inf)
            close = np.array(tree.query_ball_point(xy[cell], radius), dtype=np.int64)
            candidates = close[close != cell]
            radii = np.linalg.norm(xy[candidates] - xy[cell], axis=1)
        order = np.lexsort((candidates, radii))
        result[row] = candidates[order[:k]]
    return result


def nearest(xy: Float, targets: Index, selector: Mask) -> Float:
    if not selector.any():
        raise ValueError("No reference fibroblast in section")
    tree = cKDTree(xy[selector])
    distance, _ = tree.query(xy[targets], k=1)
    return np.asarray(distance, dtype=np.float64)


def upper_quartile(signal: Float, section: Index) -> Mask:
    if signal.shape != section.shape or not np.isfinite(signal).all():
        raise ValueError("Invalid section-specific signal")
    high = np.zeros(len(signal), dtype=bool)
    for group in np.unique(section):
        inside = section == group
        high[inside] = signal[inside] >= np.quantile(signal[inside], 0.75)
    return high


def lipid_quartile(signal: Float, section: Index, seed: int) -> Mask:
    if signal.shape != section.shape or not np.isfinite(signal).all():
        raise ValueError("Invalid lipid signal")
    selected = np.zeros(len(signal), dtype=bool)
    generator = np.random.default_rng(seed)
    for unit in np.unique(section):
        rows = np.flatnonzero(section == unit)
        count = (len(rows) + 3) // 4
        cut = np.partition(signal[rows], -count)[-count]
        selected[rows] = signal[rows] > cut
        ties = rows[signal[rows] == cut]
        need = count - int(selected[rows].sum())
        selected[generator.choice(ties, need, replace=False)] = True
    return selected


@dataclass(frozen=True)
class Neighbourhood:
    focal: Index
    nearby: Index
    distance: Float
    activated_distance: Float
    local: dict[str, Float]
    lipid_high: Mask
    activated: Mask
    matrix_high: Mask

    def validate(self, atlas: Atlas) -> None:
        n = len(self.focal)
        if self.nearby.shape != (n, NICHE_K):
            raise ValueError("Incorrect neighbour count")
        if not np.array_equal(self.focal, atlas.myeloid()):
            raise ValueError("Focal cells do not match deposited subtypes")
        if np.any(self.nearby == self.focal[:, None]):
            raise ValueError("Self in neighbourhood")
        if np.any(np.diff(np.sort(self.nearby, axis=1), axis=1) == 0):
            raise ValueError("Repeated neighbour")
        if np.any(atlas.section[self.nearby] != atlas.section[self.focal, None]):
            raise ValueError("Neighbour from a different section")
        if np.any(self.distance > self.activated_distance + 1e-10):
            raise ValueError("Invalid distance to fibroblast subset")
        for feature in self.local.values():
            if feature.shape != (n,) or not np.isfinite(feature).all():
                raise ValueError("Invalid neighbourhood summary")


def context(atlas: Atlas, seed: int) -> Neighbourhood:
    atlas.check()
    focal = atlas.myeloid()
    sections = atlas.section[focal]
    neighbours = np.empty((len(focal), NICHE_K), dtype=np.int64)
    all_fb = np.empty(len(focal))
    active_fb = np.empty(len(focal))
    for section in np.unique(atlas.section):
        cells = np.flatnonzero(atlas.section == section)
        selected = sections == section
        positions = np.searchsorted(cells, focal[selected])
        xy = atlas.xy[cells]
        types = atlas.subtype[cells]
        neighbours[selected] = cells[section_neighbours(xy, positions, NICHE_K)]
        all_fb[selected] = nearest(xy, positions, np.isin(types, FIBROBLAST))
        active_fb[selected] = nearest(xy, positions, np.isin(types, ACTIVE))
    local = {}
    for label in FIBROBLAST:
        local[label] = (atlas.subtype == label)[neighbours].mean(axis=1)
    for key, labels in (("fibroblasts", FIBROBLAST), ("activated", ACTIVE)):
        local[key] = np.isin(atlas.subtype, labels)[neighbours].mean(axis=1)
    for key in ("matrix", "hypoxia", "lipid"):
        local[key] = atlas.score(key)[neighbours].mean(axis=1)
    result = Neighbourhood(
        focal,
        neighbours,
        all_fb,
        active_fb,
        local,
        lipid_quartile(atlas.score("lipid")[focal], sections, seed),
        upper_quartile(local["activated"], sections),
        upper_quartile(local["matrix"], sections),
    )
    result.validate(atlas)
    return result
