import hashlib
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, distributed
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Adam

from .attention import SLiNGAT, class_attention, positive_weight, weighted_loss
from .design import Design, Fold
from .programmes import Float, Record
from .settings import Reported
from .storage import atomic


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass(frozen=True)
class Workers:
    rank: int
    count: int

    @classmethod
    def current(cls) -> "Workers":
        if distributed.is_initialized():
            return cls(distributed.get_rank(), distributed.get_world_size())
        return cls(0, 1)

    def synchronize(self) -> None:
        if self.count > 1:
            distributed.barrier()

    def portion(self, batch: Tensor) -> Tensor:
        if len(batch) < self.count:
            raise ValueError("More workers than nodes in final batch")
        return torch.tensor_split(batch, self.count)[self.rank]


@dataclass(frozen=True)
class Nodes:
    own: Tensor
    neighbours: Tensor
    major: Tensor
    label: Tensor

    @classmethod
    def from_design(cls, design: Design) -> "Nodes":
        return cls(
            torch.as_tensor(design.own, dtype=torch.float32),
            torch.as_tensor(design.neighbours, dtype=torch.float32),
            torch.as_tensor(design.major, dtype=torch.long),
            torch.as_tensor(design.labels, dtype=torch.float32),
        )

    def signature(self, fold: Fold) -> str:
        hasher = hashlib.sha256()
        for tensor in (self.own, self.neighbours, self.label):
            hasher.update(tensor.contiguous().numpy().tobytes())
        hasher.update(fold.fit.tobytes())
        hasher.update(fold.held.tobytes())
        return hasher.hexdigest()


class Fit:
    def __init__(self, spec: Reported, seed: int, signature: str):
        set_seed(seed)
        self.spec = spec
        self.seed = seed
        self.signature = signature
        self.network = SLiNGAT(spec.projection)
        self.optimizer = Adam(
            self.network.parameters(), lr=spec.learning_rate, weight_decay=spec.weight_decay
        )
        self.order = torch.Generator().manual_seed(seed)
        self.history: list[float] = []
        self.workers = Workers.current()
        self.trainable: Any = self.network
        if self.workers.count > 1:
            self.trainable = DistributedDataParallel(self.network)

    def save(self, path: Path) -> None:
        if self.workers.rank == 0:
            state = {
                "network": self.network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "seed": self.seed,
                "shuffle": self.order.get_state(),
                "random": torch.get_rng_state(),
                "history": self.history,
                "settings": asdict(self.spec),
                "signature": self.signature,
            }
            with atomic(path) as temporary:
                torch.save(state, temporary)
        self.workers.synchronize()

    def restore(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["settings"] != asdict(self.spec) or state["signature"] != self.signature:
            raise ValueError("Incompatible training state or data split")
        if state["seed"] != self.seed:
            raise ValueError("Training seed changed")
        set_seed(state["seed"])
        self.network.load_state_dict(state["network"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.order.set_state(state["shuffle"])
        torch.set_rng_state(state["random"])
        self.history = list(state["history"])
        if len(self.history) > self.spec.epochs or not np.isfinite(self.history).all():
            raise ValueError("Invalid saved loss series")

    def step(self, nodes: Nodes, batch: Tensor, weight: Tensor) -> float:
        rows = self.workers.portion(batch)
        self.optimizer.zero_grad(set_to_none=True)
        logits, _ = self.trainable(nodes.own[rows], nodes.neighbours[rows])
        loss = weighted_loss(logits, nodes.label[rows], weight)
        factor = len(rows) * self.workers.count / len(batch)
        torch.autograd.backward(loss * factor)
        for parameter in self.network.parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise FloatingPointError("Missing or non-finite gradients")
        self.optimizer.step()
        total = loss.detach() * len(rows)
        if self.workers.count > 1:
            distributed.all_reduce(total)
        return float(total.item())

    def epoch(self, nodes: Nodes, fit: Tensor) -> float:
        self.network.train()
        weight = positive_weight(nodes.label[fit])
        order = fit[torch.randperm(len(fit), generator=self.order)]
        total = 0.0
        for batch in torch.split(order, self.spec.batch_size):
            total += self.step(nodes, batch, weight)
        average = total / len(fit)
        self.history.append(average)
        return average

    def held_out(self, nodes: Nodes, fold: Fold) -> tuple[Float, Float]:
        self.network.eval()
        probabilities = []
        masses = []
        with torch.no_grad():
            for rows in torch.split(torch.as_tensor(fold.held), self.spec.batch_size):
                logits, weights = self.network(nodes.own[rows], nodes.neighbours[rows])
                probabilities.append(torch.sigmoid(logits))
                masses.append(class_attention(weights, nodes.major[rows]))
        return torch.cat(probabilities).double().numpy(), torch.cat(masses).double().numpy()


def graph_fold(
    nodes: Nodes, fold: Fold, spec: Reported, seed: int, directory: Path, resume: bool
) -> tuple[Float, Float, Record]:
    state = directory / f"section_{fold.number:02d}.pt"
    signature = nodes.signature(fold)
    fit = Fit(spec, seed, signature)
    if resume and state.exists():
        fit.restore(state)
    train_rows = torch.as_tensor(fold.fit)
    while len(fit.history) < spec.epochs:
        fit.epoch(nodes, train_rows)
        fit.save(state)
    restored = Fit(spec, seed, signature)
    restored.restore(state)
    if not all(
        torch.equal(a, b)
        for a, b in zip(fit.network.parameters(), restored.network.parameters(), strict=True)
    ):
        raise ValueError("Saved parameter mismatch")
    scores, shares = restored.held_out(nodes, fold)
    record = {
        "loss_by_epoch": fit.history,
        "seed": seed,
        "positive_weight": float(positive_weight(nodes.label[train_rows])),
        "fit_n": len(train_rows),
        "held_n": len(fold.held),
        "fit_positive": int(nodes.label[train_rows].sum()),
        "parameters": sum(p.numel() for p in fit.network.parameters()),
        "updates": len(fit.history) * ((len(train_rows) + spec.batch_size - 1) // spec.batch_size),
    }
    return scores, shares, record
