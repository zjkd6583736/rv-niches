import argparse
import json
import logging
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
from torch import distributed

from .acquisition import retrieve
from .atlas import Atlas, build_atlas
from .bulk import bulk_analysis
from .design import design
from .figures import draw_atlas, draw_landscape, draw_models
from .landscape import landscape
from .neighbours import context
from .performance import cross_validate
from .settings import Settings, settings
from .storage import digest, source_inventory, write_json
from .training import Workers


def prepare(directory: Path, destination: Path, output: Path, captures: bool = False) -> None:
    atlas, report = build_atlas(directory, captures)
    archive = destination / "field.npz"
    atlas.save(archive)
    report["cache_sha256"] = digest(archive)
    write_json(destination / "panel.json", report)
    if output != destination:
        write_json(output / "panel.json", report)


def load_field(directory: Path) -> Atlas:
    field = directory / "field.npz"
    panel = json.loads((directory / "panel.json").read_text())
    if digest(field) != panel["cache_sha256"]:
        raise ValueError("Atlas cache differs from recorded input")
    return Atlas.load(field)


def render(directory: Path, output: Path, config: Settings) -> None:
    opts = config.engineering
    atlas = load_field(directory)
    neighbourhood = context(atlas, opts.seed)
    rng = np.random.default_rng(opts.seed)
    spatial = json.loads((output / "spatial.json").read_text())
    models = json.loads((output / "models.json").read_text())
    if (
        spatial["profile"]["cells"] != models["cells"]
        or len(neighbourhood.focal) != models["cells"]
    ):
        raise ValueError("Mismatched analysis populations")
    if models["folds"][0]["training"]["slin_gat"]["seed"] != opts.seed + 1:
        raise ValueError("Figure seed differs from analysis")
    atlas_source = draw_atlas(
        atlas,
        neighbourhood,
        spatial,
        output / "myeloid.png",
        rng,
        opts.display_limit,
        opts.map_limit,
    )
    niche_source = draw_landscape(
        atlas, neighbourhood, spatial, output / "niches.png", rng, opts.display_limit
    )
    fold_source = draw_models(models, output / "folds.png")
    write_json(
        output / "panels.json",
        {"figure1": atlas_source, "figure2": niche_source, "figure3": fold_source},
    )


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="rv-niches", description="RV myeloid spatial analyses")
    parser.add_argument(
        "task",
        choices=(
            "download",
            "check",
            "prepare",
            "bulk",
            "niches",
            "train",
            "figures",
            "all",
        ),
    )
    parser.add_argument("--data", type=Path, default=Path("geo"))
    parser.add_argument("--work", type=Path, default=Path("scratch"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--inventory", type=Path, default=Path("evidence/geo_files.json"))
    parser.add_argument("--links", type=Path, default=Path("dataset_urls.txt"))
    parser.add_argument("--set", action="append", dest="changes")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--scope",
        choices=("all", "bulk", "spatial"),
        help="Limit download or check to one assay family",
    )
    parser.add_argument(
        "--verify-captures",
        action="store_true",
        help="Include the six paired regional matrices and annotation tables for GSE345643",
    )
    return parser.parse_args()


def execute(args: argparse.Namespace, config: Settings) -> None:
    task = args.task
    workers = Workers.current()
    lead = workers.rank == 0
    opts = config.engineering
    if args.scope is not None and task not in ("download", "check"):
        raise ValueError("Scope applies only to download and check")
    scope = args.scope or {"prepare": "spatial", "bulk": "bulk"}.get(task, "all")
    review = args.verify_captures
    if review and (task not in ("download", "check", "prepare", "all") or scope == "bulk"):
        raise ValueError("Capture review requires a spatial input stage")
    if task == "download":
        retrieve(args.data, args.links, args.inventory, scope, review)
        return
    if task in ("all", "check", "bulk", "prepare"):
        if lead:
            inventory = source_inventory(args.data, args.inventory, scope, review)
            logging.info("Validated %d source files", len(inventory))
        workers.synchronize()
    if task == "check":
        return
    if task in ("bulk", "all") and lead:
        write_json(args.output / "bulk.json", bulk_analysis(args.data))
    if task in ("prepare", "all"):
        if lead:
            prepare(args.data, args.work, args.output, review)
        workers.synchronize()
    if task in ("niches", "train", "all"):
        atlas = load_field(args.work)
        region = context(atlas, opts.seed)
        if task in ("niches", "all") and lead:
            write_json(args.output / "spatial.json", landscape(atlas, region))
        if task in ("train", "all"):
            result = cross_validate(
                design(atlas, region), config, args.work / "states", args.resume
            )
            if lead:
                write_json(args.output / "models.json", result)
                write_json(args.output / "settings.json", asdict(config))
    if task in ("figures", "all") and lead:
        render(args.work, args.output, config)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = arguments()
    config = settings(args.changes)
    multiple = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if multiple:
        if args.task != "train":
            raise ValueError("Use distributed execution for the training stage")
        distributed.init_process_group(backend="gloo")
    try:
        execute(args, config)
    finally:
        if multiple:
            distributed.destroy_process_group()


if __name__ == "__main__":
    main()
