from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri

from .programmes import Float, Mask, Record


def placements(values: Float, reference: Float) -> Float:
    ordered = np.sort(reference)
    left = np.searchsorted(ordered, values, side="left")
    right = np.searchsorted(ordered, values, side="right")
    return (left + right).astype(np.float64) / (2 * len(reference))


@dataclass(frozen=True)
class DeLong:
    areas: Float
    covariance: Float

    def interval(self, column: int) -> Record:
        area = float(self.areas[column])
        error = float(np.sqrt(max(0.0, self.covariance[column, column])))
        margin = float(ndtri(0.975) * error)
        return {
            "auroc": area,
            "se": error,
            "ci95": [max(0.0, area - margin), min(1.0, area + margin)],
        }

    def paired(self, base: int, expanded: int) -> Record:
        contrast = np.zeros_like(self.areas)
        if base == expanded:
            raise ValueError("Two model columns required")
        contrast[base] = -1
        contrast[expanded] = 1
        increment = float(contrast @ self.areas)
        variance = float(contrast @ self.covariance @ contrast)
        if variance < -1e-12:
            raise ValueError("Negative variance of paired difference")
        if variance <= 1e-15:
            return {"delta": increment, "se": 0.0, "p": None, "ci95": None}
        se = float(np.sqrt(variance))
        p = float(2 * ndtr(-abs(increment) / se))
        half = float(ndtri(0.975) * se)
        return {"delta": increment, "se": se, "p": p, "ci95": [increment - half, increment + half]}


def delong(outcomes: Mask, scores: Float) -> DeLong:
    if outcomes.dtype != bool or outcomes.ndim != 1:
        raise ValueError("Binary outcomes required")
    matrix = scores[:, None] if scores.ndim == 1 else scores
    if matrix.ndim != 2 or len(matrix) != len(outcomes) or not np.isfinite(matrix).all():
        raise ValueError("Scores do not match endpoint")
    cases, controls = matrix[outcomes], matrix[~outcomes]
    if min(len(cases), len(controls)) < 2:
        raise ValueError("At least two cases and two controls required")
    case_scores = []
    control_scores = []
    for a, b in zip(cases.T, controls.T, strict=True):
        case_scores.append(placements(a, b))
        control_scores.append(1 - placements(b, a))
    positive = np.asarray(case_scores)
    negative = np.asarray(control_scores)
    means = positive.mean(axis=1)
    if not np.allclose(means, negative.mean(axis=1)):
        raise ArithmeticError("Inconsistent rank placements")
    matrix_a = np.atleast_2d(np.cov(positive, ddof=1)) / len(cases)
    matrix_b = np.atleast_2d(np.cov(negative, ddof=1)) / len(controls)
    return DeLong(means, matrix_a + matrix_b)


def decision_curve(outcomes: Mask, probabilities: Float, thresholds: Float) -> Float:
    if outcomes.shape != probabilities.shape or outcomes.ndim != 1 or len(outcomes) == 0:
        raise ValueError("Expected paired validation outcomes")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Invalid probability")
    if not np.isfinite(thresholds).all() or np.any((thresholds <= 0) | (thresholds >= 1)):
        raise ValueError("Threshold must be internal to the unit interval")
    selected = probabilities[:, None] >= thresholds
    tp = (selected & outcomes[:, None]).mean(axis=0)
    fp = (selected & ~outcomes[:, None]).mean(axis=0)
    return np.asarray(tp - fp * thresholds / (1 - thresholds), dtype=float)


def decision_grid(step: float) -> Float:
    if not 0 < step <= 0.1:
        raise ValueError("Invalid probability grid")
    grid = np.arange(0.2, 0.6, step)
    return np.unique(np.round(np.append(grid, [0.2, 0.3, 0.6]), 10))
