import csv
import gzip
import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

from .programmes import Record


@contextmanager
def atomic(destination: Path) -> Iterator[Path]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def public_value(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return public_value(asdict(value))
    if isinstance(value, dict):
        return {str(key): public_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [public_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return public_value(value.tolist())
    if isinstance(value, np.generic):
        return public_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("Non-finite statistics require explicit missing-value handling")
    return value


def write_json(destination: Path, value: Any) -> None:
    text = json.dumps(public_value(value), indent=2, allow_nan=False, ensure_ascii=False)
    with atomic(destination) as temporary:
        temporary.write_text(text + "\n", encoding="utf8")


def digest(source: Path) -> str:
    with source.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def annotations(root: Path, accession: str) -> list[dict[str, str]]:
    path = root / f"{accession}_series_matrix.txt.gz"
    rows: list[dict[str, str]] = []
    series = ""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for cells in csv.reader(stream, delimiter="\t"):
            if not cells:
                continue
            field, *values = cells
            if field == "!Series_geo_accession":
                series = values[0]
            if field == "!Sample_title":
                rows = [{"title": label.strip()} for label in values]
            if field == "!Sample_geo_accession":
                for row, sample in zip(rows, values, strict=True):
                    row["gsm"] = sample
            if field == "!Sample_characteristics_ch1":
                for row, entry in zip(rows, values, strict=True):
                    name, sep, value = entry.partition(": ")
                    if sep:
                        row[name.lower()] = value.strip()
    if series != accession or not rows:
        raise ValueError("Mismatched GEO series matrix")
    if len(set(row["gsm"] for row in rows)) != len(rows):
        raise ValueError("Repeated GEO accession")
    return rows


def deposit(root: Path, accession: str, suffix: str) -> Path:
    paths = list(root.glob(f"{accession}_*{suffix}"))
    if len(paths) != 1:
        raise ValueError(f"Expected one {accession} {suffix} deposit")
    return paths[0]


def selected_files(catalogue: Path, scope: str, captures: bool) -> list[Record]:
    if scope not in ("all", "bulk", "spatial") or (captures and scope == "bulk"):
        raise ValueError("Invalid combination of assay scope and capture review")
    records: list[Record] = json.loads(catalogue.read_text(encoding="utf8"))
    requested = []
    seen = set()
    for record in records:
        name = record["file"]
        if name != Path(name).name or name in seen or not name.startswith(("GSE", "GSM")):
            raise ValueError("Unexpected or duplicate deposit name")
        seen.add(name)
        if name.startswith("GSM"):
            if captures:
                requested.append(record)
        elif scope == "all" or (scope == "spatial") == name.startswith("GSE345643_"):
            requested.append(record)
    if not requested:
        raise ValueError("No files selected for this assay")
    return requested


def source_inventory(
    directory: Path, catalogue: Path, scope: str = "all", captures: bool = False
) -> list[Record]:
    records = selected_files(catalogue, scope, captures)
    checked = []
    for item in records:
        source = directory / item["file"]
        if source.stat().st_size != item["bytes"] or digest(source) != item["sha256"]:
            raise ValueError(f"File differs from reviewed version of {source.name}")
        checked.append(item)
    return checked
