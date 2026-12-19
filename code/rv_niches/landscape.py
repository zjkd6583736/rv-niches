import numpy as np

from .atlas import MYELOID, Atlas
from .contrasts import binary_table, distribution, donor_tests, mean_contrast, ranks, trend
from .neighbours import Neighbourhood
from .programmes import PANEL, STAGES, Float, Index, Mask, Record


def enrichment(values: Float, high: Mask, inside: Mask) -> Record:
    table = binary_table(inside, high)
    result: Record = {
        "binary": table,
        "n_inside": int(inside.sum()),
        "n_outside": int((~inside).sum()),
    }
    if inside.sum() >= 2 and (~inside).sum() >= 2:
        result["continuous"] = mean_contrast(values[inside], values[~inside])
    elif inside.any() and not inside.all():
        result["continuous"] = {"difference": values[inside].mean() - values[~inside].mean()}
    else:
        result["continuous"] = None
    return result


def paired_sections(
    score: Float, sections: Index, stages: Index, inside: Mask, high: Mask, direction: int
) -> Record:
    summaries = []
    differences = []
    odds = []
    for number, donor in enumerate(np.unique(sections), 1):
        rows = sections == donor
        entry = enrichment(score[rows], high[rows], inside[rows])
        entry["fold"] = number
        entry["stage"] = STAGES[stages[rows][0]]
        summaries.append(entry)
        if entry["continuous"] is not None:
            differences.append(direction * entry["continuous"]["difference"])
        ratio = entry["binary"]["odds_ratio"]
        if ratio is not None and ratio > 0:
            odds.append(direction * np.log(ratio))
    return {
        "orientation": "in_minus_out" if direction > 0 else "out_minus_in",
        "by_section_in_minus_out": summaries,
        "paired": donor_tests(np.asarray(differences)) if differences else None,
        "paired_finite_log_odds": donor_tests(np.asarray(odds)) if odds else None,
    }


def section_cutpoints(signal: Float, sections: Index, high: Mask) -> list[Record]:
    result = []
    for i, donor in enumerate(np.unique(sections), 1):
        values = signal[sections == donor]
        threshold = float(np.quantile(values, 0.75))
        result.append(
            {
                "fold": i,
                "q75": threshold,
                "tied_at_q75": int((values == threshold).sum()),
                "strict_count": int((values > threshold).sum()),
                "inclusive_count": int((values >= threshold).sum()),
                "selected": int(high[sections == donor].sum()),
            }
        )
    return result


def myeloid_profile(atlas: Atlas, region: Neighbourhood) -> Record:
    targets = region.focal
    group = atlas.stage[targets]
    subtypes = atlas.subtype[targets]
    high = region.lipid_high
    lipid = atlas.score("lipid")[targets]
    by_type = {}
    for name in MYELOID:
        rows = subtypes == name
        if rows.any():
            by_type[name] = dict(distribution(lipid[rows]), high_percent=100 * high[rows].mean())
    by_stage = {name: trend(atlas.score(name)[targets], group, STAGES) for name in PANEL}
    return {
        "cells": len(targets),
        "subtypes": by_type,
        "stage": by_stage,
        "pRV_minus_NF": mean_contrast(lipid[group == 1], lipid[group == 0]),
        "thresholds": section_cutpoints(lipid, atlas.section[targets], high),
    }


def landscape(atlas: Atlas, region: Neighbourhood) -> Record:
    targets = region.focal
    stage = atlas.stage[targets]
    section = atlas.section[targets]
    score = atlas.score("lipid")[targets]
    high = region.lipid_high
    profile = myeloid_profile(atlas, region)
    contrasts: Record = {}
    for name, inside, direction in (
        ("activated", region.activated, 1),
        ("matrix", region.matrix_high, -1),
    ):
        summary = enrichment(score, high, inside)
        by_stage = {}
        for i, label in enumerate(STAGES):
            keep = stage == i
            by_stage[label] = enrichment(score[keep], high[keep], inside[keep])
        contrasts[name] = {
            "all": summary,
            "stages": by_stage,
            "donors": paired_sections(score, section, stage, inside, high, direction),
            "thresholds": section_cutpoints(region.local[name], section, inside),
        }
    correlations = dict(region.local)
    correlations["distance"] = region.distance
    correlations["macrophage"] = atlas.score("macrophage")[targets]
    correlations["activated_distance"] = region.activated_distance
    distances = {
        name: mean_contrast(values[high], values[~high])
        for name, values in (("any", region.distance), ("activated", region.activated_distance))
    }
    primary = contrasts["activated"]["all"]["continuous"]
    return {
        "profile": profile,
        "niches": contrasts,
        "descriptive_cell_correlations": {
            name: ranks(score, values) for name, values in correlations.items()
        },
        "high_minus_low_distance": distances,
        "cell_criterion_welch": bool(
            primary
            and primary["difference"] > 0
            and primary["welch_p"] is not None
            and primary["welch_p"] < 0.001
        ),
    }
