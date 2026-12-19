from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .atlas import Atlas
from .neighbours import Neighbourhood
from .programmes import STAGES, Float, Index, Record
from .storage import atomic

BLUE = "#446d9d"
RED = "#b94648"
ORANGE = "#d0783c"
INK = "#243844"
GREY = "#98a7b2"
TEAL = "#327c74"
COLORS = dict(zip(STAGES, (BLUE, ORANGE, RED), strict=True))


def canvas(widths: tuple[float, float, float]) -> tuple[Figure, list[Axes]]:
    figure = Figure(figsize=(14.2, 4.7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = list(figure.subplots(ncols=3, gridspec_kw={"width_ratios": widths}))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GREY)
        ax.tick_params(labelsize=9, colors=INK, length=3)
        ax.set_axisbelow(True)
    return figure, axes


def title(ax: Axes, letter: str, text: str) -> None:
    ax.set_title(letter + "   " + text, loc="left", pad=17, fontsize=12, weight="bold", color=INK)


def export(figure: Figure, destination: Path) -> None:
    with matplotlib.rc_context({"font.family": "DejaVu Sans"}), atomic(destination) as temporary:
        figure.savefig(temporary, format="png", dpi=180, metadata={"Software": None})
    figure.clear()


def draw_subset(indices: Index, maximum: int, rng: np.random.Generator) -> Index:
    if len(indices) <= maximum:
        return indices
    return np.asarray(rng.choice(indices, size=maximum, replace=False), dtype=np.int64)


def violins(ax: Axes, values: list[Float], names: list[str], colors: list[str]) -> None:
    if any(len(sample) < 2 or np.ptp(sample) == 0 for sample in values):
        raise ValueError("Violin plots need variable groups")
    artists: dict[str, Any] = ax.violinplot(values, showextrema=False, widths=0.86)
    for shape, color in zip(artists["bodies"], colors, strict=True):
        shape.set_facecolor(color)
        shape.set_alpha(0.5)
    ax.boxplot(
        values,
        widths=0.20,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": "white", "edgecolor": INK},
        medianprops={"color": INK, "linewidth": 1.6},
    )
    ax.set_xticks(range(1, len(names) + 1), labels=names)
    ax.grid(axis="y", alpha=0.15)


def draw_atlas(
    atlas: Atlas,
    region: Neighbourhood,
    summary: Record,
    destination: Path,
    rng: np.random.Generator,
    display: int,
    map_limit: int,
) -> Record:
    figure, (stages, subtypes, tissue) = canvas((1, 1.07, 1.35))
    targets = region.focal
    values = atlas.score("lipid")
    groups = [targets[atlas.stage[targets] == i] for i in range(len(STAGES))]
    samples = [values[draw_subset(group, display, rng)] for group in groups]
    violins(stages, samples, list(STAGES), list(COLORS.values()))
    title(stages, "A", "Myeloid lipid score by stage")
    stages.yaxis.set_major_locator(MaxNLocator(6))
    stages.set_ylabel("Lipid score (SD)")
    labels = summary["profile"]["subtypes"]
    visible = [name for name in labels if name != "DCs"]
    visible.sort(key=lambda label: labels[label]["mean"])
    means = [labels[label]["mean"] for label in visible]
    subtypes.barh(visible, means, color=BLUE, height=0.74)
    subtypes.axvline(0, color=INK, linewidth=0.75)
    subtypes.set_xlabel("Mean lipid score (SD)")
    title(subtypes, "B", "Myeloid subtypes")
    background = draw_subset(np.flatnonzero(atlas.illustration), map_limit, rng)
    field = targets[atlas.illustration[targets]]
    if len(field) == 0:
        raise ValueError("Missing failing tissue field")
    tissue.scatter(
        atlas.xy[background, 0],
        atlas.xy[background, 1],
        s=0.4,
        color="#d6dce0",
        linewidths=0,
        alpha=0.7,
    )
    points = tissue.scatter(
        atlas.xy[field, 0],
        atlas.xy[field, 1],
        c=values[field],
        cmap="coolwarm",
        s=2,
        linewidths=0,
        vmin=-1.5,
        vmax=2.5,
    )
    tissue.invert_yaxis()
    tissue.set_aspect("equal")
    tissue.set_axis_off()
    title(tissue, "C", "Failing right ventricle")
    legend = figure.colorbar(points, ax=tissue, shrink=0.72, pad=0.025)
    legend.set_label("Lipid score (SD)")

    export(figure, destination)
    return {
        "stage_n_displayed": dict(zip(STAGES, map(len, samples), strict=True)),
        "background_cells": len(background),
        "myeloid_overlay": len(field),
        "subtypes": visible,
        "mean_scores": means,
    }


def paired_bars(
    ax: Axes,
    labels: list[str],
    first: list[float],
    second: list[float],
    legends: tuple[str, str],
    colors: tuple[str, str],
) -> None:
    center = np.arange(len(labels))
    for shift, data, label, color in zip(
        (-0.2, 0.2), (first, second), legends, colors, strict=True
    ):
        ax.bar(center + shift, data, width=0.38, label=label, color=color)
    ax.set_xticks(center, labels)
    ax.axhline(0, color=INK, linewidth=0.75)
    ax.legend(frameon=False, fontsize=8)
    ax.margins(y=0.18)


def draw_landscape(
    atlas: Atlas,
    region: Neighbourhood,
    summary: Record,
    destination: Path,
    rng: np.random.Generator,
    display: int,
) -> Record:
    figure, (contrast, proximity, correlates) = canvas((1.1, 0.9, 1.2))
    deltas = {}
    for name, entry in summary["niches"].items():
        deltas[name] = [entry["stages"][stage]["continuous"]["difference"] for stage in STAGES]
    paired_bars(
        contrast,
        list(STAGES),
        deltas["activated"],
        deltas["matrix"],
        ("Activated fibroblasts", "Matrix-high"),
        (RED, GREY),
    )
    title(contrast, "A", "Niche enrichment")
    contrast.set_ylabel("Inside minus outside (SD)")
    samples = [
        region.distance[draw_subset(np.flatnonzero(mask), display, rng)]
        for mask in (~region.lipid_high, region.lipid_high)
    ]
    violins(proximity, samples, ["Lipid-low", "Lipid-high"], [BLUE, RED])
    proximity.set_ylabel("Nearest fibroblast (Xenium units)")
    title(proximity, "B", "Fibroblast proximity")
    labels = {
        "Fb5": "Fb5 fraction",
        "Fb2": "Fb2 fraction",
        "activated": "Fb4–Fb7 fraction",
        "distance": "Nearest fibroblast",
        "matrix": "Local matrix",
        "macrophage": "Macrophage identity",
    }
    rho = [summary["descriptive_cell_correlations"][key]["rho"] for key in labels]
    correlates.barh(list(labels.values()), rho, color=[RED if x >= 0 else BLUE for x in rho])
    correlates.axvline(0, linewidth=0.8, color=INK)
    correlates.set_xlabel("Spearman ρ")
    title(correlates, "C", "Lipid score correlates")
    export(figure, destination)
    return {
        "differences": deltas,
        "distance_n": list(map(len, samples)),
        "rho": dict(zip(labels, rho, strict=True)),
    }


def draw_models(results: Record, destination: Path) -> Record:
    figure, (fold_axis, shares, models) = canvas((1.12, 1, 1.18))
    folds = results["folds"]
    names = [entry["stage"] for entry in folds]
    performance = [entry["performance"]["slin_gat"]["auroc"] for entry in folds]
    fold_axis.bar(np.arange(len(folds)), performance, color=[COLORS[s] for s in names])
    fold_axis.set_xticks(np.arange(len(folds)), [str(row["fold"]) for row in folds])
    fold_axis.set_xlabel("Held-out section")
    fold_axis.set_ylabel("AUROC")
    handles = [Patch(color=color, label=label) for label, color in COLORS.items()]
    fold_axis.legend(handles=handles, ncols=3, frameon=False, fontsize=8)
    title(fold_axis, "A", "Leave-one-donor-out")
    classes = ["CM", "EC", "FB", "Myeloid", "SM"]
    attention = results["attention"]
    high = [attention[name]["high"] for name in classes]
    low = [attention[name]["low"] for name in classes]
    paired_bars(shares, classes, high, low, ("Lipid-high", "Lipid-low"), (RED, GREY))
    title(shares, "B", "Neighbour attention")
    shares.set_ylabel("Mean share")
    methods = ["composition", "self", "fair", "slin_gat"]
    aucs = [results["pooled"][name]["auroc"] for name in methods]
    bars = models.bar(np.arange(4), aucs, color=[GREY, TEAL, BLUE, RED])
    models.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    models.set_xticks(np.arange(4), ["Local", "Self", "Fair", "SLiN-GAT"])
    models.set_ylabel("Pooled AUROC")
    title(models, "C", "Shared validation folds")
    for ax, values in ((fold_axis, performance), (models, aucs)):
        ax.axhline(0.5, linewidth=0.8, linestyle="--", color=INK)
        ax.set_ylim(min(0.45, min(values) - 0.04), min(1.05, max(values) + 0.09))
    export(figure, destination)
    return {"held_auroc": performance, "high": high, "low": low, "methods": methods, "auroc": aucs}
