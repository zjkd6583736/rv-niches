from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from .atlas import MAJOR
from .neighbours import GRAPH_K


@dataclass(frozen=True)
class Reported:
    projection: int
    mlp_width: int
    neighbours: int
    major_classes: int
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    optimizer: str
    folds: int


@dataclass(frozen=True)
class Engineering:
    seed: int
    cpu_threads: int
    logistic_c: float
    logistic_iterations: int
    mlp_iterations: int
    mlp_alpha: float
    mlp_batch: int
    mlp_rate: float
    display_limit: int
    map_limit: int
    decision_step: float


@dataclass(frozen=True)
class Settings:
    reported: Reported
    engineering: Engineering


def settings(overrides: list[str] | None = None) -> Settings:
    source = Path(__file__).with_name("sections.yaml")
    conf = OmegaConf.load(source)
    if overrides:
        names = {f"engineering.{field.name}" for field in fields(Engineering)}
        for item in overrides:
            if item.partition("=")[0] not in names or "=" not in item:
                raise ValueError("Only documented engineering defaults may be changed")
        conf = OmegaConf.merge(conf, OmegaConf.from_dotlist(overrides))
    spec: Any = OmegaConf.to_container(conf, resolve=True)
    reported = Reported(**spec["reported"])
    default = Engineering(**spec["engineering"])
    if reported.neighbours != GRAPH_K or reported.major_classes != len(MAJOR):
        raise ValueError("Neighbour dimensions differ from section design")
    if reported.optimizer != "Adam" or reported.epochs <= 0 or reported.batch_size < 1:
        raise ValueError("Invalid training settings")
    for field in fields(default):
        value = getattr(default, field.name)
        if type(value) is not field.type or value <= 0:
            raise ValueError(f"Invalid engineering setting {field.name}")
    if default.seed >= 2**32 - reported.folds:
        raise ValueError("Seed exceeds numerical library range")
    if default.decision_step > 0.1 or default.decision_step < 0.001:
        raise ValueError("Invalid decision threshold spacing")
    return Settings(reported, default)
