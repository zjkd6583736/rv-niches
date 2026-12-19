from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .contrasts import binary_table, mean_contrast
from .delong import decision_curve, decision_grid, delong
from .programmes import Float, Index, Mask, Record
from .protocol import CONTINUOUS, Cohort, LockedSplit, predictors


@dataclass(frozen=True)
class LogisticFit:
    intercept: float
    coefficients: Float
    iterations: int

    def linear(self, features: Float) -> Float:
        if features.ndim != 2 or features.shape[1] != len(self.coefficients):
            raise ValueError("Incorrect covariate count")
        return np.asarray(self.intercept + features @ self.coefficients, dtype=float)


def likelihood_fit(features: Float, outcome: Mask, limit: int = 100) -> LogisticFit | None:
    if features.ndim != 2 or features.shape[0] != len(outcome) or outcome.dtype != bool:
        raise ValueError("Invalid logistic regression inputs")
    if not np.isfinite(features).all():
        raise ValueError("Missing covariates")
    if len(outcome) <= features.shape[1] + 1 or not outcome.any() or outcome.all():
        return None
    centre = features.mean(axis=0)
    scale = features.std(axis=0)
    if (scale < 1e-12).any():
        return None
    x = np.column_stack([np.ones(len(outcome)), (features - centre) / scale])
    if np.linalg.matrix_rank(x) < x.shape[1]:
        return None
    beta = np.zeros(x.shape[1])
    y = outcome.astype(float)
    for i in range(1, limit + 1):
        linear = x @ beta
        probability = expit(linear)
        weight = probability * (1 - probability)
        fisher = x.T @ (weight[:, None] * x)
        if np.linalg.cond(fisher) >= 1e12 or np.max(np.abs(beta)) > 35:
            return None
        delta = np.linalg.solve(fisher, x.T @ (y - probability))
        objective = np.sum(np.logaddexp(0, linear) - y * linear)
        damping = 1.0
        while damping > 1e-8:
            trial = x @ (beta + damping * delta)
            candidate = np.sum(np.logaddexp(0, trial) - y * trial)
            if candidate <= objective + 1e-10:
                break
            damping *= 0.5
        if damping <= 1e-8:
            return None
        beta += damping * delta
        if np.max(np.abs(delta)) < 1e-8:
            coefficients = beta[1:] / scale
            offset = beta[0] - np.dot(coefficients, centre)
            return LogisticFit(float(offset), coefficients, i)
    return None


def bootstrap_association(features: Float, response: Mask, seed: int, draws: int = 400) -> Record:
    if draws < 2:
        raise ValueError("At least two resamples are required")
    base = likelihood_fit(features, response)
    if base is None:
        return {"status": "BLOCKED", "reason": "unidentifiable adjustment model"}
    rng = np.random.default_rng(seed)
    effects = []
    for _ in range(draws):
        indices = rng.integers(len(response), size=len(response))
        fit = likelihood_fit(features[indices], response[indices])
        if fit is not None:
            effects.append(float(fit.coefficients[-1]))
    interval = None
    if len(effects) > 1:
        interval = np.exp(np.percentile(effects, [2.5, 97.5])).tolist()
    return {
        "odds_ratio_per_sd": np.exp(base.coefficients[-1]),
        "fit_iterations": base.iterations,
        "percentile_ci95": interval,
        "resamples": draws,
        "estimable": len(effects),
        "failed": draws - len(effects),
    }


def clinical_descriptions(cohort: Cohort, selected: Index) -> Record:
    hhd = cohort.hhd[selected]
    if min(hhd.sum(), (~hhd).sum()) < 2:
        raise ValueError("Both clinical groups are required")
    continuous = {}
    for name in CONTINUOUS:
        values = cohort.measurements[name][selected]
        summary = mean_contrast(values[hhd], values[~hhd])
        continuous[name] = {
            "hhd": summary["exposed"],
            "control": summary["reference"],
            "mann_whitney_p": summary["mann_whitney_p"],
        }
    outcomes = {
        "sex_1": cohort.measurements["sex"][selected] == 1,
        "fibrosis": cohort.fibrosis[selected],
        "lge": cohort.measurements["lge"][selected] == 1,
        "remodelling": cohort.measurements["remodelling"][selected] == 1,
    }
    categorical = {}
    for key, event in outcomes.items():
        table = binary_table(hhd, event)
        categorical[key] = {
            "hhd_n": table["counts"][0][0],
            "hhd_percent": 100 * table["rate_inside"],
            "control_n": table["counts"][1][0],
            "control_percent": 100 * table["rate_outside"],
            "fisher_p": table["fisher_p"],
        }
    return {"continuous": continuous, "categorical": categorical}


def clinical_scores(outcome: Mask, linear: Float, thresholds: Float) -> Record:
    probability = expit(linear)
    result = delong(outcome, probability).interval(0)
    calibration = likelihood_fit(linear[:, None], outcome)
    result["brier"] = float(np.mean((probability - outcome) ** 2))
    result["calibration"] = None
    if calibration is not None:
        result["calibration"] = {
            "slope": calibration.coefficients[0],
            "intercept": calibration.intercept,
        }
    result["thresholds"] = thresholds
    result["net_benefit"] = decision_curve(outcome, probability, thresholds)
    return result


def compare_models(outcome: Mask, original: Float, augmented: Float, thresholds: Float) -> Record:
    probabilities = expit(np.column_stack([original, augmented]))
    estimates = delong(outcome, probabilities)
    comparison = estimates.paired(0, 1)
    base = decision_curve(outcome, probabilities[:, 0], thresholds)
    added = decision_curve(outcome, probabilities[:, 1], thresholds)
    benefit = added - base
    target = np.flatnonzero(thresholds == 0.3)
    if len(target) != 1:
        raise ValueError("The 0.3 decision threshold must appear once")
    comparison["net_benefit_increment"] = benefit
    comparison["increment_at_0.3"] = float(benefit[target[0]])
    return comparison


def subgroup_assessment(outcome: Mask, estimates: dict[str, Float], thresholds: Float) -> Record:
    event_count = int(outcome.sum())
    counts = {"n": len(outcome), "events": event_count}
    if min(event_count, len(outcome) - event_count) < 2:
        return {**counts, "status": "BLOCKED", "reason": "too few cases or controls for covariance"}
    summaries = {
        name: clinical_scores(outcome, values, thresholds) for name, values in estimates.items()
    }
    paired = {
        key: compare_models(outcome, estimates[key], estimates[key + "_clms"], thresholds)
        for key in ("routine", "echo")
    }
    prevalence = outcome.mean()
    all_benefit = prevalence - (1 - prevalence) * thresholds / (1 - thresholds)
    return {
        **counts,
        "models": summaries,
        "paired": paired,
        "treat_all": all_benefit,
        "treat_none": np.zeros_like(thresholds),
    }


def endpoint_analysis(
    cohort: Cohort,
    split: LockedSplit,
    design: dict[str, Float],
    response: Float,
    thresholds: Float,
    seed: int,
    primary: bool,
) -> Record:
    observed = np.isfinite(response)
    dev = split.development[observed[split.development]]
    held = split.validation[observed[split.validation]]
    fit_y = response[dev].astype(bool)
    held_y = response[held].astype(bool)
    estimates = {}
    adjusted = {}
    for index, (name, values) in enumerate(design.items()):
        features = values[dev]
        fit = likelihood_fit(features, fit_y)
        if fit is None:
            return {
                "status": "BLOCKED",
                "reason": "unidentifiable development model",
                "model": name,
            }
        estimates[name] = fit.linear(values[held])
        if name.endswith("_clms"):
            adjusted[name] = bootstrap_association(features, fit_y, seed + index)
    overall = subgroup_assessment(held_y, estimates, thresholds)
    subsets = {}
    for label, mask in cohort.subgroups().items():
        selected = mask[held]
        subset = {name: values[selected] for name, values in estimates.items()}
        subsets[label] = subgroup_assessment(held_y[selected], subset, thresholds)
    result: Record = {
        "development": len(dev),
        "validation": len(held),
        "missing_endpoint": int((~observed).sum()),
        "adjusted_associations": adjusted,
        "locked_assessment": overall,
        "subgroups": subsets,
    }
    if primary and "paired" in overall:
        comparison = overall["paired"]["routine"]
        result["prespecified_criterion"] = bool(
            comparison["delta"] >= 0.05 and comparison["increment_at_0.3"] > 0
        )
    return result


def analyse_protocol(cohort: Cohort, split: LockedSplit, seed: int, decision_step: float) -> Record:
    cohort.target_counts()
    split.validate(cohort.hhd, cohort.fibrosis)
    design = predictors(cohort, split)
    thresholds = decision_grid(decision_step)
    primary = cohort.fibrosis.astype(np.float64)
    return {
        "screening": cohort.screening,
        "development": clinical_descriptions(cohort, split.development),
        "validation": clinical_descriptions(cohort, split.validation),
        "fibrosis": endpoint_analysis(cohort, split, design, primary, thresholds, seed, True),
        "worsening_12m": endpoint_analysis(
            cohort, split, design, cohort.worsening, thresholds, seed, False
        ),
    }
