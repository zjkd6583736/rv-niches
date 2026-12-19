import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

from .atlas import Atlas
from .neighbours import Neighbourhood, context
from .programmes import STAGES, Float, Index, Mask, Record
from .settings import settings
from .storage import write_json


@dataclass(frozen=True)
class Boundary:
    fixed: Mask
    tied: Mask
    quota: int

    @classmethod
    def determine(cls, score: Float) -> "Boundary":
        if not len(score) or not np.isfinite(score).all():
            raise ValueError("Empty or invalid lipid score")
        total = int(np.ceil(len(score) / 4))
        cutoff = np.sort(score)[len(score) - total]
        fixed = score > cutoff
        tied = score == cutoff
        quota = total - int(fixed.sum())
        if not 1 <= quota <= tied.sum():
            raise ArithmeticError("Invalid cutoff allocation")
        return cls(fixed, tied, quota)

    def check(self, observed: Mask) -> None:
        if np.any(self.fixed & ~observed):
            raise ValueError("Dropped an unambiguous positive")
        if np.any(observed & ~(self.fixed | self.tied)):
            raise ValueError("Included a value below the rank boundary")
        if np.count_nonzero(observed & self.tied) != self.quota:
            raise ValueError("Wrong number of tied positives")

    def support(self, inside: Mask) -> tuple[int, Float]:
        locked_inside = int(np.count_nonzero(self.fixed & inside))
        available = int(self.tied.sum())
        possible_inside = int(np.count_nonzero(inside & self.tied))
        minimum = max(0, self.quota - (available - possible_inside))
        maximum = min(self.quota, possible_inside)
        outcomes = np.arange(minimum, maximum + 1)
        probabilities = hypergeom.pmf(outcomes, available, possible_inside, self.quota)
        if abs(probabilities.sum() - 1) > 1e-8:
            raise ArithmeticError("Incomplete tie distribution")
        return locked_inside + minimum, np.asarray(probabilities / probabilities.sum(), dtype=float)


def odds(overlap: int, inside: int, positives: int, total: int) -> float | None:
    absent = total - inside - positives + overlap
    denominator = (inside - overlap) * (positives - overlap)
    if denominator == 0:
        return None
    return overlap * absent / denominator


def allocation_distribution(score: Float, groups: Index, inside: Mask, high: Mask) -> Record:
    if score.shape != groups.shape or score.shape != inside.shape or high.shape != groups.shape:
        raise ValueError("Misaligned tie diagnostics")
    start = 0
    law = np.ones(1)
    ambiguous = 0
    flexible_labels = 0
    for section in np.unique(groups):
        selected = groups == section
        rule = Boundary.determine(score[selected])
        rule.check(high[selected])
        if rule.quota < rule.tied.sum():
            ambiguous += 1
            flexible_labels += int(rule.tied.sum())
        offset, weights = rule.support(inside[selected])
        start += offset
        law = np.convolve(law, weights)
    mass = math.fsum(law)
    if not math.isclose(mass, 1.0, abs_tol=1e-10) or np.any(law < 0):
        raise ArithmeticError("Invalid combined overlap probabilities")
    law = law / mass
    cdf = np.cumsum(law)
    cdf[-1] = 1
    support = start + np.arange(len(law))
    observed = int((high & inside).sum())
    if observed < start or observed > support[-1]:
        raise ArithmeticError("Observed overlap outside attainable set")
    quantiles = support[np.searchsorted(cdf, [0.025, 0.5, 0.975])]
    inputs = (int(inside.sum()), int(high.sum()), len(score))
    expectation = float(support @ law)
    variance = float((support - expectation) ** 2 @ law)
    null = inputs[0] * inputs[1] / inputs[2]
    return {
        "n": len(score),
        "sections_with_ambiguous_labels": ambiguous,
        "cells_at_ambiguous_cutoffs": flexible_labels,
        "fixed_positive_count": inputs[1],
        "inside_count": inputs[0],
        "selected_overlap": observed,
        "expected_overlap": expectation,
        "sd_overlap": np.sqrt(variance),
        "overlap_bounds": [int(support[0]), int(support[-1])],
        "attainable_or": [odds(int(i), *inputs) for i in (support[0], support[-1])],
        "or_quantiles": [odds(int(i), *inputs) for i in quantiles],
        "probability_of_enrichment": math.fsum(law[support > null]) / math.fsum(law),
    }


def score_diagnostics(score: Float, labels: Mask, sections: Index, inside: Mask) -> Record:
    if not np.any(inside) or np.all(inside):
        raise ValueError("Both niche groups required")
    difference = score[inside].mean() - score[~inside].mean()
    leave_one_out = []
    for unit in np.unique(sections):
        keep = sections != unit
        if not np.any(inside[keep]) or np.all(inside[keep]):
            continue
        reduced = score[keep & inside].mean() - score[keep & ~inside].mean()
        leave_one_out.append(float(reduced))
    return {
        "continuous_difference": difference,
        "without_each_section": leave_one_out,
        "sign_reversals": int(np.count_nonzero(np.array(leave_one_out) * difference < 0)),
        "binary": allocation_distribution(score, sections, inside, labels),
    }


def sensitivity(atlas: Atlas, region: Neighbourhood) -> Record:
    focal = region.focal
    score = atlas.score("lipid")[focal]
    group = atlas.section[focal]
    stage = atlas.stage[focal]
    levels = {"all": np.ones(len(focal), dtype=bool)}
    levels.update({name: stage == i for i, name in enumerate(STAGES)})
    results: Record = {}
    for name, rows in levels.items():
        entries = {}
        for niche, selected in (("activated", region.activated), ("matrix", region.matrix_high)):
            entries[niche] = score_diagnostics(
                score[rows], region.lipid_high[rows], group[rows], selected[rows]
            )
        results[name] = entries
    return {
        "scope": "Engineering sensitivity analysis. Conditional on the fixed per-section lipid-high counts and observed niche memberships.",
        "method": "Exact hypergeometric allocation at tied boundaries, independent across sections. Quantiles refer only to random selection among ties.",
        "continuous": "Differences use all scores and do not depend on tied labels. Omission order follows the donor folds within each stage.",
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Assess lipid quartile tie sensitivity")
    parser.add_argument("--work", type=Path, default=Path("scratch"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=settings().engineering.seed)
    args = parser.parse_args()
    atlas = Atlas.load(args.work / "field.npz")
    result = sensitivity(atlas, context(atlas, args.seed))
    write_json(args.output / "tie_analysis.json", result)


if __name__ == "__main__":
    main()
