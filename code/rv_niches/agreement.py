import argparse
import json
import math
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

from .programmes import BULK, Record
from .storage import write_json


def published_precision(value: str | int, observed: float | None) -> Record:
    if observed is None:
        return {"status": "BLOCKED", "printed": value, "observed": None}
    if not math.isfinite(observed):
        raise ValueError("No comparison possible with a nonfinite observation")
    if isinstance(value, int):
        return {
            "status": "PASS" if observed == value else "FAIL",
            "printed": value,
            "observed": observed,
            "tolerance": 0,
        }
    if value.startswith("<"):
        threshold = Decimal(value[1:])
        success = Decimal(str(observed)) < threshold
        return {"status": "PASS" if success else "FAIL", "printed": value, "observed": observed}
    number = Decimal(value)
    exponent = int(number.as_tuple().exponent)
    tolerance = Decimal("0.5").scaleb(exponent)
    difference = Decimal(str(observed)) - number
    return {
        "status": "PASS" if abs(difference) <= tolerance else "FAIL",
        "printed": value,
        "observed": observed,
        "difference": float(difference),
        "tolerance": float(tolerance),
    }


class Comparisons:
    def __init__(self, expectations: Record):
        self.expectations = expectations
        self.items: dict[str, Record] = {}

    def add(self, section: str, label: str, expected: str | int, actual: float | None) -> None:
        group = self.items.setdefault(section, {})
        if label in group:
            raise ValueError(f"Duplicate comparison for {section} {label}")
        group[label] = published_precision(expected, actual)

    def series(
        self, table: str, prefix: str, values: list[Any], record: Record, keys: tuple[str, ...]
    ) -> None:
        for key, expected in zip(keys, values, strict=True):
            self.add(table, prefix + "." + key, expected, record[key])

    def inputs(self, panel: Record, bulk: Record) -> None:
        table = "Table 1"
        row = self.expectations[table]
        self.add(table, "bulk", row["bulk"], bulk["n_samples"])
        for field in ("cells", "genes", "sections", "myeloid"):
            self.add(table, field, row[field], panel[field])
        for study, reported in row["groups"].items():
            groups = bulk["studies"][study]["metadata"]["groups"]
            self.series(table, study, reported, groups, tuple(groups))
        table = "Table 3"
        for name, (bulk_count, spatial_count) in self.expectations[table].items():
            self.add(table, name + ".bulk", bulk_count, len(BULK[name]))
            self.add(
                table, name + ".panel", spatial_count, panel["programme_coverage"][name]["count"]
            )

    def bulk(self, studies: Record) -> None:
        table = "Table 4"
        programmes = ("lipid", "macrophage", "foam", "matrix")
        for study, values in self.expectations[table].items():
            observed = studies[study]["programmes"]
            for offset, name in enumerate(programmes):
                row = observed[name]["statistics"]
                expected = values[offset * 2 : offset * 2 + 2]
                if "rho" in row:
                    measures = ("rho", "p")
                else:
                    alternatives = row["contrasts"]
                    if study == "GSE283567_lung_IM":
                        row = alternatives["both_exposures"]
                    elif len(alternatives) == 1:
                        row = next(iter(alternatives.values()))
                    else:
                        raise ValueError("Ambiguous rodent contrast")
                    measures = ("difference", "welch_p")
                self.series(table, study + "." + name, expected, row, measures)
        text = "Section 3.1"
        for study, symbols in self.expectations[text].items():
            for symbol, change in symbols.items():
                item = studies[study]["key_genes_log2"].get(symbol)
                delta = None
                if item is not None:
                    if "last_minus_first" in item:
                        delta = item["last_minus_first"]["difference"]
                    else:
                        comparisons = item["contrasts"]
                        if len(comparisons) != 1:
                            raise ValueError("Ambiguous key-gene direction")
                        delta = next(iter(comparisons.values()))["difference"]
                self.add(text, study + "." + symbol, change, delta)

    def cell_states(self, profile: Record) -> None:
        table = "Table 5"
        expected = self.expectations[table]
        for label, row in expected["subtypes"].items():
            actual = profile["subtypes"][label]
            self.series(table, label, row, actual, ("n", "mean", "high_percent"))
        lipid = profile["stage"]["lipid"]
        for name, row in expected["stages"].items():
            self.series(table, name, row, lipid["groups"][name], ("n", "mean", "sd"))
        self.series(table, "trend", expected["trend"], lipid, ("rho", "p"))
        keys = ("difference", "cohen_d", "welch_p")
        self.series(table, "RVF_vs_NF", expected["RVF_vs_NF"], lipid["last_minus_first"], keys)
        self.series(table, "pRV_vs_NF", expected["pRV_vs_NF"], profile["pRV_minus_NF"], keys)

    def niches(self, spatial: Record) -> None:
        table = "Table 6"
        reported = self.expectations[table]
        for label in ("activated", "matrix"):
            summary = spatial["niches"][label]
            for group, expected in reported[label].items():
                record = summary["all"] if group == "all" else summary["stages"][group]
                prefix = label + "." + group
                self.add(table, prefix + ".cells", expected[0], record["n_inside"])
                self.series(
                    table, prefix, expected[1:3], record["continuous"], ("difference", "cohen_d")
                )
                self.series(
                    table, prefix, expected[3:], record["binary"], ("odds_ratio", "fisher_p")
                )
            paired = summary["donors"]["paired"]
            self.series(
                table,
                label + ".paired",
                reported["donors"][label],
                paired,
                ("positive", "median", "sign_p", "wilcoxon_p"),
            )
        for feature, expected in reported["correlations"].items():
            observed = spatial["descriptive_cell_correlations"][feature]
            self.series(table, "correlation." + feature, expected, observed, ("rho", "p"))
        for target, expected in reported["distances"].items():
            observed = spatial["high_minus_low_distance"][target]
            fields = {
                "high": observed["exposed"]["median"],
                "low": observed["reference"]["median"],
                "mann_whitney_p": observed["mann_whitney_p"],
            }
            self.series(table, "distance." + target, expected, fields, tuple(fields))

    def models(self, models: Record) -> None:
        table = "Table 7"
        printed = self.expectations[table]
        for label, row in printed["pooled"].items():
            actual = models[label] if label == "graph_minus_fair" else models["pooled"][label]
            self.series(table, label, row, actual, ("auroc", "auprc", "brier"))
        for name, row in printed["attention"].items():
            self.series(table, name, row, models["attention"][name], ("high", "low", "all"))
        for bound, expected, observed in zip(
            ("min", "max"), printed["range"], models["held_auroc_range"], strict=True
        ):
            self.add(table, "held_auroc." + bound, expected, observed)

    def finish(self) -> Record:
        if self.items.keys() != self.expectations.keys():
            raise ValueError("Missing comparison section")
        counts = {}
        totals: Counter[str] = Counter()
        for label, group in self.items.items():
            statuses = Counter(record["status"] for record in group.values())
            counts[label] = dict(statuses)
            totals.update(statuses)
        return {
            "criterion": "Counts exact. Half of the last printed unit for decimal values. Strict upper bounds where printed. Tests measure numerical agreement only.",
            "interpretation": {
                "Table 4": "Pooled exposures versus normoxia for mouse. Welch tests for two groups.",
                "Table 5": "Includes stage statistics in lines 315–318.",
                "Table 6": "Includes paired differences and distance tests in lines 344–354.",
                "Table 7": "Average precision used for AUPRC. Differences computed before display rounding.",
            },
            "totals": dict(totals),
            "by_section": counts,
            "comparisons": self.items,
        }


def compare(directory: Path, reference: Path) -> Record:
    def read(name: str) -> Record:
        payload: Record = json.loads((directory / (name + ".json")).read_text())
        return payload

    tests = Comparisons(json.loads(reference.read_text()))
    bulk = read("bulk")
    spatial = read("spatial")
    tests.inputs(read("panel"), bulk)
    tests.bulk(bulk["studies"])
    tests.cell_states(spatial["profile"])
    tests.niches(spatial)
    tests.models(read("models"))
    return tests.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare aggregate analyses with printed values")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--reference", type=Path, default=Path("evidence/printed_values.json"))
    args = parser.parse_args()
    write_json(args.results / "agreement.json", compare(args.results, args.reference))


if __name__ == "__main__":
    main()
