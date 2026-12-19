import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .protocol import Cohort, LockedSplit, stratified_split


def cohort_fingerprint(cohort: Cohort) -> str:
    hasher = hashlib.sha256()
    for name, column in sorted(cohort.measurements.items()):
        hasher.update(name.encode())
        data = np.asarray(column, dtype="<f8").copy()
        data[np.isnan(data)] = np.nan
        hasher.update(data.tobytes())
    for vector in (cohort.hhd, cohort.fibrosis, cohort.worsening):
        hasher.update(np.asarray(vector, dtype="<f8").tobytes())
    return hasher.hexdigest()


def split_digest(data_hash: str, seed: int, indices: list[int]) -> str:
    payload = json.dumps([data_hash, seed, indices], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def freeze_split(cohort: Cohort, seed: int, destination: Path) -> LockedSplit:
    cohort.target_counts()
    split = stratified_split(cohort.hhd, cohort.fibrosis, seed)
    fingerprint = cohort_fingerprint(cohort)
    indices = [int(i) for i in split.validation]
    state = {
        "fingerprint": fingerprint,
        "seed": seed,
        "validation_rows": indices,
        "digest": split_digest(fingerprint, seed, indices),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(state, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return split


def load_split(cohort: Cohort, source: Path) -> LockedSplit:
    cohort.target_counts()
    saved = json.loads(source.read_text())
    fingerprint = cohort_fingerprint(cohort)
    if saved["fingerprint"] != fingerprint:
        raise ValueError("Screened records differ from the locked order")
    indices = saved["validation_rows"]
    if not isinstance(indices, list) or any(type(x) is not int for x in indices):
        raise ValueError("Invalid stored row positions")
    if saved["digest"] != split_digest(fingerprint, saved["seed"], indices):
        raise ValueError("Stored split has changed")
    held = np.array(indices, dtype=np.int64)
    development = np.setdiff1d(np.arange(len(cohort.hhd)), held)
    split = LockedSplit(development, held)
    split.validate(cohort.hhd, cohort.fibrosis)
    return split
