import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.special import expit, softmax

from .attention import positive_weight
from .design import Design, Fold, design, folds
from .neighbours import context
from .programmes import Float, Record
from .settings import Settings, settings
from .storage import write_json
from .study import load_field
from .training import Fit, Nodes


def numerical_weights(fit: Fit) -> dict[str, Float]:
    return {
        name: parameter.detach().double().numpy().copy()
        for name, parameter in fit.network.named_parameters()
    }


def objective_derivatives(
    parameters: dict[str, Float],
    features: Float,
    neighbours: Float,
    target: Float,
    multiplier: float,
) -> tuple[float, Float, Float, dict[str, Float]]:
    query = features @ parameters["self_map.weight"].T + parameters["self_map.bias"]
    values = neighbours @ parameters["context_map.weight"].T + parameters["context_map.bias"]
    hidden = np.tanh(query[:, None, :] + values)
    weights = softmax(hidden @ parameters["alignment"], axis=1)
    pooled = np.sum(weights[:, :, None] * values, axis=1)
    combined = np.column_stack((query, pooled))
    output = parameters["readout.weight"][0]
    logits = combined @ output + parameters["readout.bias"][0]
    losses = np.logaddexp(0, logits) * (1 - target) + multiplier * target * np.logaddexp(0, -logits)
    derivative = ((1 - target) * expit(logits) - multiplier * target * expit(-logits)) / len(target)
    direct, contextual = np.split(derivative[:, None] * output, 2, axis=1)
    sensitivities = np.einsum("bkh,bh->bk", values - pooled[:, None, :], contextual)
    attention_gradient = weights * sensitivities
    affine_grad = attention_gradient[:, :, None] * parameters["alignment"] * (1 - hidden**2)
    self_grad = direct + affine_grad.sum(axis=1)
    context_grad = contextual[:, None, :] * weights[:, :, None] + affine_grad
    gradients = {
        "readout.bias": np.array([derivative.sum()]),
        "readout.weight": (derivative @ combined)[None, :],
        "alignment": np.einsum("bk,bkh->h", attention_gradient, hidden),
        "self_map.bias": self_grad.sum(axis=0),
        "self_map.weight": self_grad.T @ features,
        "context_map.bias": context_grad.sum(axis=(0, 1)),
        "context_map.weight": np.einsum("bkh,bki->hi", context_grad, neighbours),
    }
    return math.fsum(losses.tolist()), logits, weights, gradients


def deviation(observed: Float, expected: Float) -> float:
    if observed.shape != expected.shape:
        raise ValueError("Parameter shapes do not agree")
    difference = np.abs(observed - expected)
    if not np.isfinite(difference).all():
        raise ArithmeticError("Nonfinite parameter differences")
    return float(difference.max())


def adam_diagnostics(fit: Fit, before: dict[str, Float], gradients: dict[str, Float]) -> Record:
    after = numerical_weights(fit)
    if before.keys() != gradients.keys() or after.keys() != gradients.keys():
        raise ValueError("A parameter is missing from the derivative check")
    errors: dict[str, float] = {}
    steps: dict[str, float] = {}
    changes = {}
    moments = []
    for name, parameter in fit.network.named_parameters():
        if parameter.grad is None:
            raise ValueError("Missing loss derivative")
        actual = parameter.grad.detach().numpy().astype(float)
        errors[name] = deviation(actual, gradients[name])
        adjusted = actual + before[name] * fit.spec.weight_decay
        initial_update = fit.spec.learning_rate * adjusted / (np.abs(adjusted) + 1e-8)
        steps[name] = deviation(after[name], before[name] - initial_update)
        state = fit.optimizer.state[parameter]
        if float(state["step"]) != 1:
            raise ValueError("Adam audit must begin from the initial parameters")
        moments.append(deviation(state["exp_avg"].numpy(), adjusted * 0.1))
        moments.append(deviation(state["exp_avg_sq"].numpy(), adjusted**2 * 0.001))
        changes[name] = float(np.linalg.norm(after[name] - before[name]))
    return {
        "gradient_errors": errors,
        "adam_errors": steps,
        "max_moment_error": max(moments),
        "update_norms": changes,
    }


def verify_state(first: Fit, nodes: Nodes, following: torch.Tensor, weight: torch.Tensor) -> Record:
    with TemporaryDirectory() as folder:
        file = Path(folder) / "training.pt"
        first.save(file)
        second = Fit(first.spec, first.seed, first.signature)
        second.restore(file)
        left = numerical_weights(first)
        right = numerical_weights(second)
        if any(not np.array_equal(left[key], right[key]) for key in left):
            raise ValueError("Reloaded weights differ")
        first_loss = first.step(nodes, following, weight)
        second_loss = second.step(nodes, following, weight)
        left = numerical_weights(first)
        right = numerical_weights(second)
        max_weight_error = max(deviation(left[key], right[key]) for key in left)
        moment_errors = []
        for a, b in zip(first.network.parameters(), second.network.parameters(), strict=True):
            one = first.optimizer.state[a]
            two = second.optimizer.state[b]
            for name in ("exp_avg", "exp_avg_sq", "step"):
                moment_errors.append(float(torch.max(torch.abs(one[name] - two[name]))))
        return {
            "second_loss_error": abs(first_loss - second_loss),
            "second_parameter_error": max_weight_error,
            "second_state_error": max(moment_errors),
        }


def first_batches(nodes: Nodes, fold: Fold, config: Settings) -> Record:
    seed = config.engineering.seed + fold.number
    trainer = Fit(config.reported, seed, nodes.signature(fold))
    members = torch.as_tensor(fold.fit)
    shuffled = members[torch.randperm(len(members), generator=trainer.order)]
    size = config.reported.batch_size
    initial = shuffled[:size]
    following = shuffled[size : 2 * size]
    if not len(following) or np.intersect1d(shuffled.numpy(), fold.held).size:
        raise ValueError("Need two training batches separate from held-out cells")
    if not np.array_equal(np.sort(shuffled.numpy()), np.sort(fold.fit)):
        raise ValueError("Training does not cover the fold")
    positive = int(torch.count_nonzero(nodes.label[members]))
    ratio = (len(members) - positive) / positive
    weight = positive_weight(nodes.label[members])
    before = numerical_weights(trainer)
    focal = nodes.own[initial]
    nearby = nodes.neighbours[initial]
    targets = nodes.label[initial].double().numpy()
    total, logits, attention, gradients = objective_derivatives(
        before, focal.double().numpy(), nearby.double().numpy(), targets, ratio
    )
    with torch.no_grad():
        scores, masses = trainer.network(focal, nearby)
    computed = trainer.step(nodes, initial, weight)
    errors = {
        "logits": deviation(scores.numpy(), logits),
        "attention": deviation(masses.numpy(), attention),
        "mean_loss": abs(computed - total) / len(initial),
        "class_weight": abs(ratio - weight.item()),
    }
    diagnostics = adam_diagnostics(trainer, before, gradients)
    restored = verify_state(trainer, nodes, following, weight)
    maxima = [
        *errors.values(),
        *diagnostics["gradient_errors"].values(),
        *diagnostics["adam_errors"].values(),
        diagnostics["max_moment_error"],
    ]
    valid = (
        max(maxima) < 1e-5
        and max(restored.values()) == 0
        and min(diagnostics["update_norms"].values()) > 0
    )
    return {
        "fold": fold.number,
        "status": "PASS" if valid else "FAIL",
        "fit_size": len(members),
        "first_batch": len(initial),
        "second_batch": len(following),
        "positive_training": positive,
        "positive_first_batch": int(targets.sum()),
        "mean_loss": computed / len(initial),
        "absolute_errors": errors,
        "continuation": restored,
        **diagnostics,
    }


def training_review(matrix: Design, config: Settings) -> Record:
    nodes = Nodes.from_design(matrix)
    entries = [first_batches(nodes, fold, config) for fold in folds(matrix)]
    return {
        "method": "Two consecutive batches of recorded Xenium cells per training split. Analytic derivatives in double precision. Adam moments and first update from measured gradients. Exact continuation after saving and loading.",
        "tolerance": 1e-5,
        "folds": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check training derivatives and state on Xenium observations"
    )
    parser.add_argument("--work", type=Path, default=Path("scratch"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    config = settings()
    saved = json.loads((args.output / "settings.json").read_text())
    if asdict(config) != saved:
        raise ValueError("Use the recorded study settings for batch comparisons")
    torch.set_num_threads(config.engineering.cpu_threads)
    atlas = load_field(args.work)
    matrix = design(atlas, context(atlas, config.engineering.seed))
    write_json(args.output / "batch_review.json", training_review(matrix, config))


if __name__ == "__main__":
    main()
