import argparse
import csv
import gzip
import json
import math
import statistics
import tarfile
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
from scipy.special import stdtr

from .programmes import BULK, Record
from .storage import write_json

TRACKED = frozenset(symbol for genes in BULK.values() for symbol in genes)


@dataclass
class Library:
    arm: str
    chamber: str
    abundance: dict[str, float] = field(default_factory=dict)
    total: float = 0.0

    def record(self, gene: str, value: float) -> None:
        if value < 0 or not math.isfinite(value):
            raise ValueError("Invalid read abundance")
        self.total += value
        if gene in TRACKED:
            self.abundance[gene] = self.abundance.get(gene, 0.0) + value

    def logarithm(self, gene: str, per_million: bool) -> float:
        value = self.abundance.get(gene, 0.0)
        if per_million:
            if self.total <= 0:
                raise ArithmeticError("No mapped reads")
            value = 1e6 * value / self.total
        return math.log1p(value) / math.log(2)


def worksheet(file: Path) -> Iterator[Sequence[Any]]:
    workbook = load_workbook(file, read_only=True, data_only=True)
    try:
        table = workbook.worksheets[0]
        table.reset_dimensions()
        yield from table.values
    finally:
        workbook.close()


def read_sugen(directory: Path) -> tuple[list[Library], dict[str, str]]:
    rows = worksheet(directory / "GSE186989_CTRL_vs._SU_HX_vs._Chrysin.xlsx")
    header = next(rows)
    columns = {}
    for i, field_name in enumerate(header):
        label = str(field_name)
        if not label.endswith(" - Normalized expression values"):
            continue
        treatment = label.partition(" - ")[0]
        if treatment in ("CTRL", "SU/HX"):
            columns[i] = Library(treatment.replace("/", "_"), "RV")
    if Counter(sample.arm for sample in columns.values()) != {"CTRL": 4, "SU_HX": 4}:
        raise ValueError("Invalid SU/HX replicate counts")
    names = header.index("Feature ID")
    identifiers = header.index("CTRL - CTRL_1 - Gene ID")
    aliases: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        symbol = str(row[names] or "").strip().upper()
        for i, library in columns.items():
            library.record(symbol, float(row[i]))
        key = str(row[identifiers]).partition(".")[0]
        if symbol and key.startswith("ENSRNOG"):
            aliases[key].add(symbol)
    mapping = {k: next(iter(v)) for k, v in aliases.items() if len(v) == 1 and v.issubset(TRACKED)}
    return list(columns.values()), mapping


def read_altitude(directory: Path, mapping: dict[str, str]) -> list[Library]:
    with gzip.open(directory / "GSE245300_series_matrix.txt.gz", "rt") as file:
        fields = {
            row[0]: row[1:]
            for row in csv.reader(file, delimiter="\t")
            if row and row[0] in ("!Sample_title", "!Sample_geo_accession")
        }
    samples = {}
    for gsm, title in zip(fields["!Sample_geo_accession"], fields["!Sample_title"], strict=True):
        if "normoxia 10m" in title:
            arm = "normoxia"
        elif "5000m" in title:
            arm = "high altitudes at 5000m"
        else:
            raise ValueError("Unclassified altitude sample")
        samples[gsm] = Library(arm, "LV")
    with tarfile.open(directory / "GSE245300_RAW.tar") as archive:
        for fileinfo in archive.getmembers():
            if not fileinfo.name.endswith(".txt.gz"):
                continue
            sample = samples[fileinfo.name.partition("_")[0]]
            stream = archive.extractfile(fileinfo)
            if stream is None or sample.total:
                raise ValueError("Missing or repeated count stream")
            with stream, gzip.open(stream, "rt") as lines:
                for line in lines:
                    if not line.startswith("ENSRNOG"):
                        continue
                    identity = line.partition("\t")[0].split(".")[0]
                    sample.record(mapping.get(identity, ""), int(line.rsplit("\t", 1)[1]))
    return list(samples.values())


def read_pairs(directory: Path) -> list[Library]:
    rows = worksheet(directory / "GSE133402_Rat_RVandLV_HypoxiaNormoxia_Processed.xlsx")
    header = next(rows)
    columns = {}
    subjects: dict[str, set[str]] = defaultdict(set)
    for i, label in enumerate(header):
        if label != "counts":
            continue
        prefix = str(header[i - 2]).removesuffix("2")
        animal, chamber = prefix[:-2], prefix[-2:]
        group = {"RMCH": "hypoxia", "RMNT": "normoxia"}[animal[:4]]
        subjects[animal].add(chamber)
        columns[i] = Library(group, chamber)
    if len(subjects) != 6 or any(pair != {"LV", "RV"} for pair in subjects.values()):
        raise ValueError("Unpaired ventricular expression columns")
    for row in rows:
        for column, library in columns.items():
            if column < len(row) and row[column - 2] is not None:
                library.record(str(row[column - 2]).strip().upper(), float(row[column]))
    return list(columns.values())


def read_lung(directory: Path) -> list[Library]:
    rows = worksheet(directory / "GSE283567_normalized_counts_ECSODSMCKO.xlsx")
    header = next(rows)
    names = header.index("Gene Name")
    columns = {
        i: Library(str(value).split("_")[1], "lung_IM")
        for i, value in enumerate(header)
        if str(value).startswith("Lox_")
    }
    if Counter(v.arm for v in columns.values()) != {"NMX": 3, "D4": 3, "D14": 3}:
        raise ValueError("Incomplete lung exposures")
    for row in rows:
        if row and row[0]:
            gene = str(row[names]).strip().upper()
            for i, v in columns.items():
                v.record(gene, float(row[i]))
    return list(columns.values())


def component_scores(
    libraries: list[Library], genes: list[str], per_million: bool
) -> dict[str, list[float]]:
    scaled = {}
    for gene in genes:
        if not any(gene in v.abundance for v in libraries):
            continue
        levels = [v.logarithm(gene, per_million) for v in libraries]
        scale = statistics.stdev(levels)
        if scale <= 1e-12:
            continue
        centre = statistics.fmean(levels)
        scaled[gene] = [(level - centre) / scale for level in levels]
    if not scaled:
        raise ValueError("No measured variable member")
    return scaled


def two_arm_review(
    components: dict[str, list[float]], exposed: list[int], baseline: list[int], observed: Record
) -> Record:
    def individual(rows: list[int]) -> list[float]:
        return [statistics.fmean(series[index] for series in components.values()) for index in rows]

    treated = individual(exposed)
    control = individual(baseline)
    diff = statistics.fmean(treated) - statistics.fmean(control)
    va = statistics.variance(treated) / len(treated)
    vb = statistics.variance(control) / len(control)
    df = (va + vb) ** 2 / (va * va / (len(treated) - 1) + vb * vb / (len(control) - 1))
    probability = float(2 * stdtr(df, -abs(diff) / math.sqrt(va + vb)))
    contributions = {}
    for gene, series in components.items():
        first = statistics.fmean(series[i] for i in exposed)
        second = statistics.fmean(series[i] for i in baseline)
        contributions[gene] = (first - second) / len(components)
    errors = {
        "difference": abs(observed["difference"] - diff),
        "welch_p": abs(observed["welch_p"] - probability),
        "gene_sum": abs(math.fsum(contributions.values()) - diff),
        "exposed_mean": abs(observed["exposed"]["mean"] - statistics.fmean(treated)),
        "reference_mean": abs(observed["reference"]["mean"] - statistics.fmean(control)),
    }
    return {
        "status": "PASS" if max(errors.values()) < 1e-9 else "FAIL",
        "absolute_errors": errors,
        "difference": diff,
        "welch_p": probability,
        "gene_contributions": contributions,
    }


def confirm_assay(
    accession: str, libraries: list[Library], chamber: str, reference: str, stored: Record
) -> Record:
    matched = [i for i, lib in enumerate(libraries) if lib.chamber == chamber]
    groups = Counter(libraries[i].arm for i in matched)
    if groups != stored["metadata"]["groups"]:
        raise ValueError("Animal groups differ from assay records")
    contrasts = {arm: [i for i in matched if libraries[i].arm == arm] for arm in groups}
    controls = contrasts.pop(reference)
    if accession == "GSE283567":
        contrasts["both_exposures"] = contrasts["D4"] + contrasts["D14"]
    result = {}
    for programme, genes in BULK.items():
        levels = component_scores(libraries, genes, accession != "GSE186989")
        original = stored["programmes"][programme]
        included = set(original["coverage"]["present"]) - set(original["constant_genes"])
        if set(levels) != included:
            raise ValueError("Inconsistent rodent gene coverage")
        comparisons = original["statistics"]["contrasts"]
        if comparisons.keys() != contrasts.keys():
            raise ValueError("Treatment arm missing")
        result[programme] = {
            arm: two_arm_review(levels, rows, controls, comparisons[arm])
            for arm, rows in contrasts.items()
        }
    return {"samples": len(matched), "reference": reference, "programmes": result}


def review(directory: Path, stored: Record) -> Record:
    heart, annotation = read_sugen(directory)
    pairs = read_pairs(directory)
    sources = [
        ("GSE186989", heart, "RV", "CTRL"),
        ("GSE245300", read_altitude(directory, annotation), "LV", "normoxia"),
        ("GSE133402", pairs, "RV", "normoxia"),
        ("GSE133402", pairs, "LV", "normoxia"),
        ("GSE283567", read_lung(directory), "lung_IM", "NMX"),
    ]
    reports = {}
    for accession, libraries, chamber, reference in sources:
        key = accession + "_" + chamber
        reports[key] = confirm_assay(accession, libraries, chamber, reference, stored[key])
    return {
        "method": "Independent workbook and count archive selection. Each gene contributes its difference in mean z-score divided by the number of scored genes.",
        "tolerance": 1e-9,
        "studies": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconcile animal expression contrasts by gene")
    parser.add_argument("--data", type=Path, default=Path("geo"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    stored = json.loads((args.output / "bulk.json").read_text())
    write_json(args.output / "rodent_review.json", review(args.data, stored["studies"]))


if __name__ == "__main__":
    main()
