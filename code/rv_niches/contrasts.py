from collections.abc import Sequence

import numpy as np
from scipy import stats

from .programmes import Array, Float, Index, Mask, Record


def sample(values: Array, minimum: int = 1) -> Float:
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1 or len(vector) < minimum or not np.isfinite(vector).all():
        raise ValueError("Expected a complete numeric sample")
    return vector


def distribution(values: Array) -> Record:
    data = sample(values)
    lower, middle, upper = np.quantile(data, [0.25, 0.5, 0.75])
    return {
        "n": len(data),
        "mean": data.mean(),
        "sd": data.std(ddof=1) if len(data) > 1 else None,
        "q25": lower,
        "median": middle,
        "q75": upper,
    }


def ranks(first: Array, second: Array) -> Record:
    x = sample(first, 2)
    y = sample(second, 2)
    if x.shape != y.shape:
        raise ValueError("Rank correlation needs matched values")
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"rho": None, "p": None, "n": len(x)}
    result = stats.spearmanr(x, y, alternative="two-sided")
    return {"rho": result.statistic, "p": result.pvalue if len(x) > 2 else None, "n": len(x)}


def mean_contrast(exposed: Array, reference: Array) -> Record:
    x = sample(exposed, 2)
    y = sample(reference, 2)
    diff = x.mean() - y.mean()
    sums = (len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)
    pooled = np.sqrt(sums / (len(x) + len(y) - 2))
    test = stats.mannwhitneyu(x, y, alternative="two-sided")
    welch = None
    if pooled > 0:
        welch = stats.ttest_ind(x, y, equal_var=False, alternative="two-sided").pvalue
    return {
        "difference": diff,
        "cohen_d": diff / pooled if pooled > 0 else None,
        "welch_p": welch,
        "mann_whitney_u": test.statistic,
        "mann_whitney_p": test.pvalue,
        "exposed": distribution(x),
        "reference": distribution(y),
    }


def trend(scores: Float, order: Index, groups: Sequence[str]) -> Record:
    if len(order) != len(scores) or set(order) != set(range(len(groups))):
        raise ValueError("Inconsistent stage ordering")
    observations = [sample(scores[order == i], 2) for i in range(len(groups))]
    result = ranks(scores, order)
    varied = any(np.ptp(g) > 0 for g in observations)
    result["anova_p"] = stats.f_oneway(*observations).pvalue if varied else None
    result["groups"] = dict(zip(groups, map(distribution, observations), strict=True))
    result["last_minus_first"] = mean_contrast(observations[-1], observations[0])
    return result


def binary_table(exposure: Mask, outcome: Mask) -> Record:
    if exposure.shape != outcome.shape or exposure.ndim != 1 or len(exposure) == 0:
        raise ValueError("Binary variables must be paired")
    if exposure.dtype != bool or outcome.dtype != bool:
        raise ValueError("Boolean indicators required")
    a = int(np.sum(exposure & outcome))
    b = int(np.sum(exposure & ~outcome))
    c = int(np.sum(~exposure & outcome))
    d = int(np.sum(~exposure & ~outcome))
    table = [[a, b], [c, d]]
    fisher = stats.fisher_exact(table, alternative="two-sided")
    return {
        "counts": table,
        "odds_ratio": a * d / (b * c) if b * c else None,
        "unbounded": bool(a * d and not b * c),
        "rate_inside": a / (a + b) if a + b else None,
        "rate_outside": c / (c + d) if c + d else None,
        "fisher_p": fisher.pvalue,
    }


def donor_tests(differences: Float) -> Record:
    data = sample(differences)
    nonzero = data[data != 0]
    positive = int(np.sum(nonzero > 0))
    if len(nonzero) > 0:
        sign = stats.binomtest(positive, len(nonzero), 0.5, alternative="two-sided").pvalue
        wilcoxon = stats.wilcoxon(nonzero, alternative="two-sided").pvalue
    else:
        sign = None
        wilcoxon = None
    return {
        "n": len(data),
        "positive": positive,
        "negative": len(nonzero) - positive,
        "ties": len(data) - len(nonzero),
        "median": np.median(data),
        "min": data.min(),
        "max": data.max(),
        "sign_p": sign,
        "wilcoxon_p": wilcoxon,
    }
