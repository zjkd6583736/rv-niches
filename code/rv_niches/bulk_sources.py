import csv
import gzip
import re
import tarfile
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from openpyxl import load_workbook

from .programmes import STAGES, Float, Index, Record
from .storage import annotations, deposit


@dataclass(frozen=True)
class Bulk:
    accession: str
    tissue: str
    transform: str
    genes: list[str]
    expression: Float
    groups: tuple[str, ...]
    order: Index
    library: Float
    provenance: Record

    def validate(self) -> None:
        if self.expression.shape != (len(self.genes), len(self.order)):
            raise ValueError("Misaligned bulk expression matrix")
        if self.transform not in ("counts", "fpkm", "cpm", "normalized"):
            raise ValueError("Unspecified assay transformation")
        if len(set(self.genes)) != len(self.genes) or not self.genes:
            raise ValueError("Duplicate or missing bulk features")
        if len(self.library) != len(self.order) or (self.library <= 0).any():
            raise ValueError("Invalid bulk library sizes")
        if not np.isfinite(self.expression).all() or (self.expression < 0).any():
            raise ValueError("Invalid bulk expression")
        if set(self.order) != set(range(len(self.groups))):
            raise ValueError("Group design does not match matrix")


class GeneRows:
    def __init__(self, samples: int):
        self.samples = samples
        self.total = np.zeros(samples, dtype=np.float64)
        self.values: dict[str, Float] = {}
        self.repeats: Counter[str] = Counter()
        self.unassigned = 0

    def add(self, symbol: str | None, values: Sequence[Any]) -> None:
        row = np.asarray(values, dtype=np.float64)
        if row.shape != (self.samples,) or not np.isfinite(row).all() or np.any(row < 0):
            raise ValueError("Invalid bulk count row")
        self.total += row
        key = symbol.strip().upper() if symbol else ""
        if not key or "," in key or key == "-":
            self.unassigned += 1
            return
        if key in self.values:
            self.values[key] += row
        else:
            self.values[key] = row.copy()
        self.repeats[key] += 1

    def build(
        self,
        accession: str,
        tissue: str,
        method: str,
        groups: tuple[str, ...],
        assignments: list[str],
        expected: tuple[int, ...],
    ) -> Bulk:
        if (
            len(assignments) != self.samples
            or tuple(assignments.count(group) for group in groups) != expected
        ):
            raise ValueError(f"Unexpected sample counts for {accession}")
        if len(set(groups)) != len(groups) or sum(expected) != self.samples:
            raise ValueError("Invalid group definitions")
        order = np.asarray([groups.index(label) for label in assignments], dtype=np.int64)
        provenance = {
            "unassigned_rows": self.unassigned,
            "collapsed_rows": sum(self.repeats.values()) - len(self.values),
            "genes": len(self.values),
            "selected": self.samples,
            "groups": dict(zip(groups, expected, strict=True)),
        }
        result = Bulk(
            accession,
            tissue,
            method,
            list(self.values),
            np.stack(list(self.values.values())),
            groups,
            order,
            self.total,
            provenance,
        )
        result.validate()
        return result


@contextmanager
def sheet_rows(source: Path) -> Iterator[Iterator[tuple[Any, ...]]]:
    book = load_workbook(source, read_only=True, data_only=True)
    try:
        if len(book.worksheets) != 1:
            raise ValueError("Ambiguous workbook")
        sheet = book.worksheets[0]
        sheet.reset_dimensions()
        yield iter(sheet.iter_rows(values_only=True))
    finally:
        book.close()


def select_columns(columns: list[str], requested: list[str]) -> list[int]:
    counts = Counter(columns)
    if len(requested) != len(set(requested)):
        raise ValueError("Repeated selection")
    if any(counts[name] != 1 for name in requested):
        raise ValueError("Ambiguous sample columns")
    return [columns.index(label) for label in requested]


def human_atlas(root: Path) -> Bulk:
    accession = "GSE345645"
    meta = annotations(root, accession)
    groups = {}
    for row in meta:
        prefix, key, suffix = row["title"].split("_")
        if (
            prefix != "RV"
            or suffix != row["disease state"]
            or key in groups
            or not row["tissue"].startswith("right ventricle")
        ):
            raise ValueError("Inconsistent atlas annotation")
        groups[key] = suffix
    with gzip.open(deposit(root, accession, "gene_counts.csv.gz"), "rt") as stream:
        table = csv.reader(stream)
        gene, *names = next(table)
        if gene != "target_id" or len(set(names)) != len(names) or set(names) != set(groups):
            raise ValueError("Atlas matrix and sample sheet differ")
        data = GeneRows(len(names))
        for symbol, *counts in table:
            data.add(symbol, counts)
    labels = [groups[name] for name in names]
    return data.build(accession, "RV", "counts", STAGES, labels, (29, 78, 35))


def failure_series(root: Path) -> Bulk:
    accession = "GSE120852"
    records = annotations(root, accession)
    conditions = {
        "Not Failing": "NF",
        "Left Ventricle Heart Failure": "LV-HF",
        "BiVentricular Heart Failure": "BiV-HF",
    }
    stages = tuple(conditions.values())
    targets = []
    groups = []
    for record in records:
        stage = conditions[record["condition"]]
        title = record["title"]
        if title.split("_")[0] != stage:
            raise ValueError("Heart failure condition and sample title differ")
        if record["tissue"].lower() == "right ventricle":
            targets.append(title)
            groups.append(stage)
        elif record["tissue"].lower() != "left ventricle":
            raise ValueError("Unrecognised ventricular tissue")
    with gzip.open(deposit(root, accession, ".csv.gz"), "rt", encoding="latin1") as handle:
        rows = csv.reader(handle)
        first = next(rows)
        units = next(rows)
        if first[3] != "RIGHT VENTRICLE" or not units[3].startswith("Fragment Per"):
            raise ValueError("Missing RV FPKM block")
        next(rows)
        header = [col.replace(" ", "") for col in next(rows)]
        selected = select_columns(header, ["FPKM_" + name for name in targets])
        if not all(3 <= i < 18 for i in selected):
            raise ValueError("Selected wrong ventricle or raw fragments")
        data = GeneRows(len(targets))
        symbol_index = header.index("gene")
        for fields in rows:
            if fields and fields[0]:
                data.add(fields[symbol_index], [fields[i] for i in selected])
    return data.build(accession, "RV", "fpkm", stages, groups, (5, 5, 5))


def sugen(root: Path) -> tuple[Bulk, dict[str, str]]:
    accession = "GSE186989"
    meta = annotations(root, accession)
    subjects = {}
    for record in meta:
        name = record["title"].removeprefix("Heart ")
        group, number = name.rsplit("_", 1)
        treatment = re.search(r"\((CTRL|SU_HX|Chrysin)\)", record["treatment"])
        if (
            record["tissue"] != "Heart"
            or not number.isdigit()
            or not treatment
            or treatment[1] != group
            or name in subjects
        ):
            raise ValueError("Inconsistent SU/HX treatment labels")
        subjects[name] = group
    selected = [name for name, group in subjects.items() if group != "Chrysin"]
    targets = [subjects[name] for name in selected]
    data = GeneRows(len(selected))
    gene_map: dict[str, set[str]] = defaultdict(set)
    with sheet_rows(deposit(root, accession, ".xlsx")) as rows:
        columns = [str(name) for name in next(rows)]
        labels = []
        for header in columns:
            parts = header.split(" - ")
            if len(parts) == 3 and parts[-1] == "Normalized expression values":
                normalized = parts[1].replace("Chryshin_", "Chrysin_")
                if subjects.get(normalized) != parts[0].replace("/", "_"):
                    raise ValueError("Normalized expression header does not match treatment")
                labels.append(normalized)
            else:
                labels.append("")
        if Counter(filter(None, labels)) != Counter(subjects.keys()):
            raise ValueError("Incomplete SU/HX workbook")
        indices = select_columns(labels, selected)
        symbol_index = columns.index("Feature ID")
        identifier_index = columns.index("CTRL - CTRL_1 - Gene ID")
        for row in rows:
            if not row:
                continue
            symbol = str(row[symbol_index]).strip() if row[symbol_index] else ""
            identifier = str(row[identifier_index]).split(".")[0]
            if identifier.startswith("ENSRNOG") and symbol:
                gene_map[identifier].add(symbol.upper())
            data.add(symbol, [row[i] for i in indices])
    mapping = {key: next(iter(values)) for key, values in gene_map.items() if len(values) == 1}
    result = data.build(accession, "RV", "normalized", ("CTRL", "SU_HX"), targets, (4, 4))
    result.provenance["unique_ensembl_mappings"] = len(mapping)
    return result, mapping


def count_file(archive: tarfile.TarFile, member: tarfile.TarInfo) -> dict[str, int]:
    stream = archive.extractfile(member)
    if stream is None or not member.isfile():
        raise ValueError("Missing count stream")
    counts = {}
    with stream, gzip.open(stream, "rt") as handle:
        first = next(handle)
        if "featureCounts" not in first:
            raise ValueError("Expected featureCounts output")
        rows = csv.reader(handle, delimiter="\t")
        columns = next(rows)
        if columns[0] != "Geneid" or len(columns) != 7:
            raise ValueError("Unexpected featureCounts header")
        for fields in rows:
            identifier = fields[0].split(".")[0]
            if identifier in counts:
                raise ValueError("Duplicate rat Ensembl ID")
            counts[identifier] = int(fields[-1])
    return counts


def altitude(root: Path, mapping: dict[str, str]) -> Bulk:
    accession = "GSE245300"
    rows = annotations(root, accession)
    if any(r["tissue"] != "cardiac muscles" for r in rows):
        raise ValueError("Noncardiac sample in high-altitude series")
    samples = {}
    with tarfile.open(deposit(root, accession, "RAW.tar"), "r") as archive:
        for member in archive:
            if member.name == "filelist.txt":
                continue
            match = re.fullmatch(r"(GSM\d+)_S\d+\.txt\.gz", member.name)
            if not match or not member.isfile() or match[1] in samples:
                raise ValueError("Unexpected featureCounts member")
            samples[match[1]] = count_file(archive, member)
    if set(samples) != {row["gsm"] for row in rows}:
        raise ValueError("Missing rat library")
    ordered = [samples[row["gsm"]] for row in rows]
    if any(col.keys() != ordered[0].keys() for col in ordered[1:]):
        raise ValueError("Inconsistent rat annotations")
    data = GeneRows(len(rows))
    for gene in ordered[0]:
        data.add(mapping.get(gene), [col[gene] for col in ordered])
    groups = ("normoxia", "high altitudes at 5000m")
    return data.build(accession, "LV", "cpm", groups, [r["treatment"] for r in rows], (6, 6))


def paired_ventricles(samples: list[dict[str, str]]) -> dict[str, list[int]]:
    pairs: dict[str, dict[str, int]] = defaultdict(dict)
    tissues = {"Left Ventricle": "LV", "Right Ventricle": "RV"}
    for i, sample in enumerate(samples):
        match = re.fullmatch(r"(RM(?:NT|CH)\d+)(LV|RV)", sample["title"])
        if not match or tissues.get(sample["tissue"]) != match[2]:
            raise ValueError("Ventricle suffix differs from tissue annotation")
        animal, tissue = match.groups()
        if tissue in pairs[animal]:
            raise ValueError("Repeated chamber in paired study")
        pairs[animal][tissue] = i
    if any(set(pair) != {"RV", "LV"} for pair in pairs.values()):
        raise ValueError("Incomplete ventricular pair")
    return {tissue: [pair[tissue] for pair in pairs.values()] for tissue in ("RV", "LV")}


def normobaric(root: Path) -> list[Bulk]:
    accession = "GSE133402"
    samples = annotations(root, accession)
    labels = [r["title"] for r in samples]
    chambers = paired_ventricles(samples)
    gene_counts: list[dict[str, float]] = [defaultdict(float) for _ in labels]
    with sheet_rows(deposit(root, accession, ".xlsx")) as rows:
        header = [str(cell) for cell in next(rows)]
        starts = select_columns(header, [title + "2" for title in labels])
        if any(header[i + 2] != "counts" for i in starts):
            raise ValueError("Missing paired ventricular counts")
        for record in rows:
            for target, start in zip(gene_counts, starts, strict=True):
                if len(record) <= start or record[start] is None:
                    continue
                symbol = str(record[start]).upper().strip()
                target[symbol] += float(record[start + 2])
    complete = set.intersection(*(set(sample) for sample in gene_counts))
    if any(set(sample) != complete for sample in gene_counts):
        raise ValueError("Missing sample-specific feature in paired ventricle study")
    results = []
    for tissue, indices in chambers.items():
        conditions = {"RMNT": "normoxia", "RMCH": "hypoxia"}
        groups = [conditions[labels[i][:4]] for i in indices]
        data = GeneRows(len(indices))
        for gene in sorted(complete):
            data.add(gene, [gene_counts[i][gene] for i in indices])
        results.append(
            data.build(accession, tissue, "cpm", tuple(conditions.values()), groups, (3, 3))
        )
    return results


EXPOSURES = {"untreated/normoxia": "NMX", "4 day hypoxia": "D4", "14 day hypoxia": "D14"}


def mouse_columns(header: list[str], records: list[dict[str, str]]) -> tuple[list[int], list[str]]:
    genotypes = {"EC-SODloxp/loxp (Floxed WT)": "Lox", "EC-SODloxp/loxp x Tgcre/SMMHC": "KO"}
    expected: Counter[tuple[str, str]] = Counter()
    for r in records:
        if r["tissue"] != "lung" or r["cell type"] not in (
            "intersitial macrophage",
            "interstitial macrophage",
        ):
            raise ValueError("Unexpected mouse cell source")
        expected[(genotypes[r["genotype"]], EXPOSURES[r["treatment"]])] += 1
    found: Counter[tuple[str, str]] = Counter()
    groups = []
    indices = []
    if len(set(header)) != len(header):
        raise ValueError("Repeated mouse sample column")
    for index, name in enumerate(header):
        if name in ("Gene Name", "Gene ID"):
            continue
        match = re.fullmatch(r"(Lox|KO)_(NMX|D4|D14)_\d+", name)
        if not match:
            raise ValueError("Unknown mouse sample column")
        found[match[1], match[2]] += 1
        if match[1] == "Lox":
            groups.append(match[2])
            indices.append(index)
    if found != expected:
        raise ValueError("Mouse genotype or exposure mismatch")
    return indices, groups


def mouse_lung(root: Path) -> Bulk:
    accession = "GSE283567"
    records = annotations(root, accession)
    with sheet_rows(deposit(root, accession, ".xlsx")) as rows:
        header = [str(name) for name in next(rows)]
        indices, groups = mouse_columns(header, records)
        data = GeneRows(len(indices))
        symbol_index = header.index("Gene Name")
        for row in rows:
            if row and row[0]:
                data.add(row[symbol_index], [row[i] for i in indices])
    return data.build(accession, "lung_IM", "cpm", tuple(EXPOSURES.values()), groups, (3, 3, 3))


def studies(directory: Path) -> Iterator[Bulk]:
    yield human_atlas(directory)
    yield failure_series(directory)
    rat, annotation = sugen(directory)
    yield rat
    yield altitude(directory, annotation)
    yield from normobaric(directory)
    yield mouse_lung(directory)
