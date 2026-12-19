import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from .atlas import MAJOR
from .design import MODELS, Design, Fold, folds
from .programmes import STAGES, Float, Mask, Record
from .settings import Settings
from .training import Nodes, Workers, graph_fold

LOGGER = logging.getLogger(__name__)


def metrics(actual: Mask, probability: Float) -> Record:
    if actual.shape != probability.shape or actual.ndim != 1:
        raise ValueError("Outcome and score axes differ")
    if set(np.unique(actual)) != {False, True}:
        raise ValueError("Both outcome classes required")
    if not np.isfinite(probability).all() or (probability < 0).any() or (probability > 1).any():
        raise ValueError("Invalid held-out probability")
    precision, recall, _ = precision_recall_curve(actual, probability)
    return {
        "auroc": float(roc_auc_score(actual, probability)),
        "auprc": float(average_precision_score(actual, probability)),
        "pr_trapezoid": float(auc(recall, precision)),
        "brier": float(brier_score_loss(actual, probability)),
    }


def attention_summary(shares: Float, high: Mask) -> Record:
    if shares.shape != (len(high), len(MAJOR)) or np.any(shares < 0):
        raise ValueError("Incorrect attention matrix")
    if not np.allclose(shares.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Lost attention mass")
    if not high.any() or high.all():
        raise ValueError("Missing comparison group")
    return {
        name: {"high": row[high].mean(), "low": row[~high].mean(), "all": row.mean()}
        for name, row in zip(MAJOR, shares.T, strict=True)
    }


def fit_baseline(
    name: str, matrix: Design, fold: Fold, config: Settings, seed: int
) -> tuple[Float, Record]:
    features = matrix.comparator(name)
    defaults = config.engineering
    if name == "mlp":
        model = MLPClassifier(
            hidden_layer_sizes=(config.reported.mlp_width,),
            activation="relu",
            solver="adam",
            batch_size=min(defaults.mlp_batch, len(fold.fit)),
            max_iter=defaults.mlp_iterations,
            learning_rate_init=defaults.mlp_rate,
            alpha=defaults.mlp_alpha,
            random_state=seed,
        )
    else:
        model = LogisticRegression(
            C=defaults.logistic_c,
            solver="lbfgs",
            max_iter=defaults.logistic_iterations,
            random_state=seed,
        )
    with threadpool_limits(limits=1):
        model.fit(features[fold.fit], matrix.labels[fold.fit])
        held = model.predict_proba(features[fold.held])[:, 1]
    details = {
        "features": features.shape[1],
        "iterations": int(np.max(model.n_iter_)),
        "at_iteration_limit": bool(np.max(model.n_iter_) >= model.max_iter),
    }
    return np.asarray(held, dtype=np.float64), details


class PooledScores:
    def __init__(self, outcomes: Mask):
        self.outcomes = outcomes
        self.predictions = {name: np.full(len(outcomes), np.nan) for name in MODELS}
        self.shares = np.full((len(outcomes), len(MAJOR)), np.nan)
        self.folds: list[Record] = []

    def add(
        self, fold: Fold, probabilities: dict[str, Float], mass: Float, details: Record
    ) -> None:
        if set(probabilities) != set(MODELS):
            raise ValueError("A comparator is missing")
        rows = fold.held
        if np.any(np.isfinite(self.shares[rows])) or len(np.unique(rows)) != len(rows):
            raise ValueError("Repeated held-out cell")
        label = self.outcomes[rows]
        summary = {name: metrics(label, prob) for name, prob in probabilities.items()}
        info = {
            "fold": fold.number,
            "stage": STAGES[fold.stage],
            "prevalence": label.mean(),
            "performance": summary,
            "attention": attention_summary(mass, label),
            "training": details,
        }
        self.folds.append(info)
        self.shares[rows] = mass
        for name, values in probabilities.items():
            self.predictions[name][rows] = values

    def summary(self) -> Record:
        pooled = {name: metrics(self.outcomes, values) for name, values in self.predictions.items()}
        graph = pooled["slin_gat"]
        aurocs = [row["performance"]["slin_gat"]["auroc"] for row in self.folds]
        return {
            "cells": len(self.outcomes),
            "folds": self.folds,
            "pooled": pooled,
            "held_auroc_range": [min(aurocs), max(aurocs)],
            "graph_minus_fair": {key: value - pooled["fair"][key] for key, value in graph.items()},
            "graph_minus_composition_auroc": graph["auroc"] - pooled["composition"]["auroc"],
            "fair_minus_self_auroc": pooled["fair"]["auroc"] - pooled["self"]["auroc"],
            "attention": attention_summary(self.shares, self.outcomes),
        }


def cross_validate(matrix: Design, config: Settings, states: Path, resume: bool = False) -> Record:
    torch.set_num_threads(config.engineering.cpu_threads)
    nodes = Nodes.from_design(matrix)
    collector = PooledScores(matrix.labels)
    splits = folds(matrix)
    if len(splits) != config.reported.folds:
        raise ValueError("Unexpected donor count")
    workers = Workers.current()
    for fold in splits:
        seed = config.engineering.seed + fold.number
        scores, mass, record = graph_fold(nodes, fold, config.reported, seed, states, resume)
        if workers.rank == 0:
            values = {"slin_gat": scores}
            details = {"slin_gat": record}
            for name in MODELS[1:]:
                values[name], details[name] = fit_baseline(name, matrix, fold, config, seed)
            collector.add(fold, values, mass, details)
            LOGGER.info("Section %d complete, %d held-out nodes", fold.number, len(scores))
        workers.synchronize()
    if workers.rank == 0:
        return collector.summary()
    return {"worker": workers.rank, "completed_folds": len(splits)}
