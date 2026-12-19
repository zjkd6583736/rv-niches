from dataclasses import dataclass
from typing import Self

import numpy as np

from .programmes import Float, Index, Mask, Record

PROTEINS = ("fabp4", "scd36", "scd163", "tgfb1")
ROUTINE = ("age", "sex", "bmi", "spo2")
EXCLUSIONS = (
    "copd",
    "left_heart_failure",
    "congenital_heart_disease",
    "pulmonary_embolism",
    "severe_renal",
    "severe_hepatic",
    "active_malignancy",
)
FOLLOW_UP = ("unplanned_rhf", "evacuation", "rvef_drop_points", "death")
CONTINUOUS = (
    "age",
    "altitude",
    "residence_years",
    "bmi",
    "spo2",
    "rvsp",
    "tapse",
    "ntprobnp",
    "ecv_percent",
    *PROTEINS,
)
INDICATORS = (
    "sex",
    "remodelling",
    "other_ph_cause",
    "pulmonary_hypertension",
    "structural_heart_disease",
    "lge",
    *EXCLUSIONS,
)


@dataclass(frozen=True)
class Cohort:
    measurements: dict[str, Float]
    hhd: Mask
    fibrosis: Mask
    worsening: Float
    screening: Record

    @classmethod
    def screen(cls, source: dict[str, Float]) -> Self:
        required = set(CONTINUOUS + INDICATORS + FOLLOW_UP)
        if set(source) != required:
            raise ValueError("Only protocol fields are permitted")
        n = len(source["age"])
        if n == 0 or any(row.shape != (n,) for row in source.values()):
            raise ValueError("Incomplete clinical columns")
        for key, col in source.items():
            if np.isinf(col).any():
                raise ValueError("Nonfinite measurement")
            if key in INDICATORS + ("unplanned_rhf", "evacuation", "death"):
                if not np.isin(col[np.isfinite(col)], [0, 1]).all():
                    raise ValueError("Expected binary coding")
        complete = np.logical_and.reduce(
            [np.isfinite(source[key]) for key in CONTINUOUS + INDICATORS]
        )
        for name in (*PROTEINS, "ntprobnp", "bmi"):
            if np.any(source[name][complete] <= 0):
                raise ValueError(f"Nonpositive value for {name}")
        for name in ("spo2", "ecv_percent"):
            percents = source[name][complete]
            if ((percents < 0) | (percents > 100)).any():
                raise ValueError(f"Invalid percent for {name}")
        eligible = (
            (source["age"] >= 18) & (source["altitude"] >= 3500) & (source["residence_years"] >= 5)
        )
        exclusions = np.logical_or.reduce([source[key] == 1 for key in EXCLUSIONS])
        case = (
            (source["rvsp"] > 35) & (source["remodelling"] == 1) & (source["other_ph_cause"] == 0)
        )
        control = (
            (~case)
            & (source["pulmonary_hypertension"] == 0)
            & (source["structural_heart_disease"] == 0)
        )
        remaining = np.ones(n, dtype=bool)
        flow = {"screened": n}
        for reason, excluded in (
            ("missing", ~complete),
            ("residence_or_age", ~eligible),
            ("exclusion", exclusions),
            ("neither_group", ~(case | control)),
        ):
            flow[reason] = int(np.sum(remaining & excluded))
            remaining &= ~excluded
        if not remaining.any():
            raise ValueError("No eligible records")
        values = {key: col[remaining] for key, col in source.items()}
        fibrosis = (values["lge"] == 1) | (values["ecv_percent"] >= 30)
        worsening = composite(values)
        flow["included"] = len(fibrosis)
        flow["hhd"] = int(case[remaining].sum())
        return cls(values, case[remaining], fibrosis, worsening, flow)

    def target_counts(self) -> None:
        if len(self.hhd) != 312 or self.hhd.sum() != 228 or (~self.hhd).sum() != 84:
            raise ValueError("Screened group counts differ from the registered targets")

    def subgroups(self) -> dict[str, Mask]:
        sex = self.measurements["sex"] == 1
        young = self.measurements["age"] < 50
        return {
            "hhd": self.hhd,
            "control": ~self.hhd,
            "sex_0": ~sex,
            "sex_1": sex,
            "under_50": young,
            "at_least_50": ~young,
        }


def composite(values: dict[str, Float]) -> Float:
    events = [values[key] == 1 for key in ("unplanned_rhf", "evacuation", "death")]
    events.append(values["rvef_drop_points"] >= 5)
    found = np.logical_or.reduce(events)
    missing = np.logical_or.reduce([~np.isfinite(values[key]) for key in FOLLOW_UP])
    result = found.astype(np.float64)
    result[missing & ~found] = np.nan
    return np.asarray(result, dtype=np.float64)


@dataclass(frozen=True)
class LockedSplit:
    development: Index
    validation: Index

    def validate(self, group: Mask, endpoint: Mask) -> None:
        n = len(group)
        if n != len(endpoint) or n != 3 * len(self.validation):
            raise ValueError("Expected a 2 to 1 split")
        combined = np.concatenate((self.development, self.validation))
        if not np.array_equal(np.sort(combined), np.arange(n)):
            raise ValueError("Overlapping or missing records")
        for case in (False, True):
            for event in (False, True):
                rows = (group == case) & (endpoint == event)
                if abs(rows[self.validation].sum() - rows.sum() / 3) >= 1:
                    raise ValueError("Incorrect group-by-fibrosis balance")
        for rows in (self.development, self.validation):
            if len(np.unique(endpoint[rows])) < 2:
                raise ValueError("No endpoint variation in split")


def stratified_split(group: Mask, fibrosis: Mask, seed: int) -> LockedSplit:
    if group.shape != fibrosis.shape or group.ndim != 1 or len(group) % 3:
        raise ValueError("Invalid stratification arrays")
    rng = np.random.default_rng(seed)
    strata = 2 * group.astype(np.int64) + fibrosis.astype(np.int64)
    counts = np.bincount(strata, minlength=4)
    allocation = counts // 3
    required = len(group) // 3 - allocation.sum()
    priority = np.lexsort((rng.random(4), -(counts % 3)))
    allocation[priority[:required]] += 1
    held: list[int] = []
    for stratum, size in enumerate(allocation):
        candidates = np.flatnonzero(strata == stratum)
        held.extend(rng.permutation(candidates)[:size])
    validation = np.asarray(sorted(held), dtype=np.int64)
    development = np.setdiff1d(np.arange(len(group)), validation)
    result = LockedSplit(development, validation)
    result.validate(group, fibrosis)
    return result


def log_proteins(measurements: dict[str, Float]) -> Float:
    concentrations = np.column_stack([measurements[name] for name in PROTEINS])
    if np.any(concentrations <= 0) or not np.isfinite(concentrations).all():
        raise ValueError("CLMS requires complete positive concentrations")
    return np.log2(concentrations)


@dataclass(frozen=True)
class PlasmaReference:
    centres: Float
    scales: Float
    clms_sd: float

    @classmethod
    def estimate(cls, log_panel: Float, development: Index) -> Self:
        values = log_panel[development]
        if values.ndim != 2 or values.shape[1] != 4 or len(values) < 2:
            raise ValueError("Expected four logged proteins per subject")
        centres = values.mean(axis=0)
        scales = values.std(axis=0, ddof=1)
        if np.any(scales <= 0) or not np.isfinite(values).all():
            raise ValueError("Invalid plasma reference range")
        score = ((values - centres) / scales).mean(axis=1)
        spread = float(np.std(score, ddof=1))
        if spread < 1e-12:
            raise ValueError("CLMS invariant in development")
        return cls(centres, scales, spread)

    def clms(self, log_panel: Float) -> Float:
        if log_panel.ndim != 2 or log_panel.shape[1] != 4:
            raise ValueError("Missing plasma marker")
        return np.asarray(((log_panel - self.centres) / self.scales).mean(axis=1), dtype=float)


def predictors(cohort: Cohort, split: LockedSplit) -> dict[str, Float]:
    values = cohort.measurements
    logged = log_proteins(values)
    reference = PlasmaReference.estimate(logged, split.development)
    clms = reference.clms(logged) / reference.clms_sd
    routine = np.column_stack([values[name] for name in ROUTINE])
    echo = np.column_stack([routine, values["rvsp"], values["tapse"], np.log2(values["ntprobnp"])])
    return {
        "routine": routine,
        "routine_clms": np.column_stack([routine, clms]),
        "echo": echo,
        "echo_clms": np.column_stack([echo, clms]),
    }
