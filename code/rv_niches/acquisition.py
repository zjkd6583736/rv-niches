import json
import re
import shutil
import time
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

from .programmes import Record
from .storage import atomic, digest, selected_files, source_inventory


def download_plan(url_list: Path, inventory: Path) -> dict[str, str]:
    links = url_list.read_text(encoding="utf8").splitlines()
    records = json.loads(inventory.read_text(encoding="utf8"))
    expected = {record["file"] for record in records}
    if not expected or len(expected) != len(records):
        raise ValueError("Invalid GEO catalogue")
    result = {}
    for url in links:
        parts = urlsplit(url)
        if (
            parts.scheme != "https"
            or parts.netloc != "ftp.ncbi.nlm.nih.gov"
            or parts.query
            or parts.fragment
        ):
            raise ValueError("Unexpected GEO data location")
        segments = parts.path.strip("/").split("/")
        if len(segments) != 6 or segments[0] != "geo":
            raise ValueError("Incorrect GEO hierarchy")
        _, collection, bucket, accession, folder, name = segments
        if not re.fullmatch(r"GS[EM]\d{4,}", accession):
            raise ValueError("Expected a GEO series or sample")
        if not name.startswith(accession + "_") or name not in expected or name in result:
            raise ValueError("Unlisted or duplicate deposit")
        sample = accession.startswith("GSM")
        subdir = "matrix" if name.endswith("_series_matrix.txt.gz") else "suppl"
        if (
            collection != ("samples" if sample else "series")
            or bucket != accession[:-3] + "nnn"
            or folder != subdir
            or (sample and folder != "suppl")
        ):
            raise ValueError("Mismatched GEO directory")
        result[name] = url
    if set(result) != expected:
        raise ValueError("Incomplete accession list")
    return result


def fetch_deposit(url: str, entry: Record, destination: Path) -> None:
    for attempt in range(3):
        try:
            with atomic(destination) as temporary:
                with urlopen(url, timeout=300) as stream, temporary.open("wb") as handle:
                    shutil.copyfileobj(stream, handle, length=1 << 20)
                if temporary.stat().st_size < entry["bytes"]:
                    raise IncompleteRead(b"", entry["bytes"] - temporary.stat().st_size)
                if (
                    temporary.stat().st_size != entry["bytes"]
                    or digest(temporary) != entry["sha256"]
                ):
                    raise ValueError(f"GEO supplied a different file for {destination.name}")
            return
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as error:
            if attempt == 2 or (
                isinstance(error, HTTPError) and error.code not in (408, 429, 500, 502, 503, 504)
            ):
                raise
            time.sleep(2**attempt)


def retrieve(
    directory: Path, url_list: Path, inventory: Path, scope: str = "all", captures: bool = False
) -> None:
    plan = download_plan(url_list, inventory)
    for entry in selected_files(inventory, scope, captures):
        name = entry["file"]
        destination = directory / name
        if destination.exists():
            if digest(destination) != entry["sha256"]:
                raise ValueError(f"Refusing to overwrite a different local version of {name}")
        else:
            fetch_deposit(plan[name], entry, destination)
    source_inventory(directory, inventory, scope, captures)
