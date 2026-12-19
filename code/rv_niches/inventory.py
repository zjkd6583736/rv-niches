import argparse
import ast
import hashlib
import io
import json
import tokenize
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .acquisition import download_plan
from .programmes import Record
from .storage import digest, write_json


@dataclass(frozen=True)
class SourceFile:
    name: str
    tree: ast.Module
    text: str

    @classmethod
    def read(cls, root: Path, path: Path) -> "SourceFile":
        relative = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        return cls(relative, ast.parse(text, filename=relative), text)

    def definitions(self) -> dict[str, tuple[int, int]]:
        entries = {}
        for node in self.tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                entries[node.name] = (node.lineno, node.end_lineno or node.lineno)
                if isinstance(node, ast.ClassDef):
                    for member in node.body:
                        if isinstance(member, ast.FunctionDef):
                            key = node.name + "." + member.name
                            entries[key] = (member.lineno, member.end_lineno or member.lineno)
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        entries[target.id] = (node.lineno, node.end_lineno or node.lineno)
        return entries

    def lines(self) -> Counter[str]:
        meaningful = set()
        imports: set[int] = set()
        statements = 0
        for item in ast.walk(self.tree):
            if isinstance(item, ast.stmt):
                statements += 1
            if isinstance(item, (ast.Import, ast.ImportFrom)):
                imports.update(range(item.lineno, 1 + (item.end_lineno or item.lineno)))
        tokens = tokenize.generate_tokens(io.StringIO(self.text).readline)
        for token in tokens:
            if token.type == tokenize.COMMENT:
                raise ValueError(f"Comment found in {self.name}")
            if token.type in (tokenize.NAME, tokenize.NUMBER, tokenize.STRING):
                meaningful.add(token.start[0])
        return Counter(
            physical=len(self.text.splitlines()),
            nonblank=sum(bool(line.strip()) for line in self.text.splitlines()),
            token_lines=len(meaningful),
            non_import_token_lines=len(meaningful - imports),
            statements=statements,
        )

    def dependencies(self) -> set[str]:
        imports: set[str] = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.level == 1 or node.module.startswith("rv_niches."):
                    imports.add(node.module.split(".")[-1])
        return imports

    def inspect_bodies(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = defaultdict(list)
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.Pass, ast.AsyncFunctionDef)):
                raise ValueError(f"Unexpected source body in {self.name}")
            if isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
                raise ValueError(f"Constant guard in {self.name}")
            if not isinstance(node, ast.FunctionDef):
                continue
            if len(node.body) == 1 and isinstance(node.body[0], ast.Expr):
                if isinstance(node.body[0].value, ast.Constant):
                    raise ValueError(f"Missing implementation for {node.name}")
            body = ast.Module(body=node.body, type_ignores=[])
            normalized = ast.dump(body, include_attributes=False)
            identifier = hashlib.sha256(normalized.encode()).hexdigest()
            groups[identifier].append(f"{self.name}:{node.lineno}")
        return groups


def python_inventory(root: Path) -> dict[str, SourceFile]:
    sources = {}
    for file in sorted(root.rglob("*.py")):
        if (root / "code") not in file.parents:
            raise ValueError("Python files outside code directory")
        source = SourceFile.read(root, file)
        sources[source.name] = source
    if not sources:
        raise ValueError("Missing sources")
    return sources


def dependency_check(sources: dict[str, SourceFile]) -> list[str]:
    modules = {
        Path(key).stem: item for key, item in sources.items() if key.startswith("code/rv_niches/")
    }
    direct = {
        key
        for key, item in modules.items()
        if any(
            isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'"
            for node in item.tree.body
        )
    }
    direct.add("__init__")
    for key, source in sources.items():
        if key.startswith("code/checks/"):
            direct.update(source.dependencies())
    stack = list(direct)
    seen = set()
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        if current not in modules:
            raise ValueError(f"Broken local import {current}")
        stack.extend(modules[current].dependencies() - seen)
    missing = sorted(set(modules) - seen)
    if missing:
        raise ValueError(f"Unreachable modules {missing}")
    return sorted(seen)


def check_mapping(root: Path, sources: dict[str, SourceFile]) -> Record:
    mapping = json.loads((root / "claim_to_code.json").read_text())
    claims = mapping["claims"]
    ids = set()
    definitions = {file: source.definitions() for file, source in sources.items()}
    covered = set()
    matched = []
    for claim in claims:
        if claim["id"] in ids or not claim["source"] or not claim["claim"]:
            raise ValueError("Missing provenance or duplicate claim")
        ids.add(claim["id"])
        if not claim["symbols"]:
            raise ValueError("Claim missing a symbol")
        entries = []
        for symbol in claim["symbols"]:
            module, label = symbol.split(":", 1)
            name = f"code/rv_niches/{module}.py"
            start, end = definitions[name][label]
            entries.append({"file": name, "symbol": label, "lines": [start, end]})
            covered.add(name)
        for test in claim["checks"]:
            file, function = test.split(":", 1)
            key = f"code/checks/{file}.py"
            if function not in definitions[key]:
                raise ValueError(f"Missing test {function}")
        for evidence in claim["evidence"]:
            if evidence.startswith(".") or not (root / evidence).is_file():
                raise ValueError("Missing claim evidence")
        matched.append({"id": claim["id"], "locations": entries})
    return {"claims": len(ids), "implementation_files": len(covered), "index": matched}


def verify_observations(root: Path) -> Record:
    observed = root / "evidence" / "observed"
    model = json.loads((observed / "models.json").read_text())
    audit = json.loads((observed / "independent.json").read_text())
    spatial = json.loads((observed / "spatial.json").read_text())
    agreement = json.loads((observed / "agreement.json").read_text())
    counts: Counter[str] = Counter()
    for group in agreement["comparisons"].values():
        counts.update(entry["status"] for entry in group.values())
    if counts != agreement["totals"]:
        raise ValueError("Comparison counts changed")
    cells = spatial["profile"]["cells"]
    if audit["model_metrics"]["once_held_out"] != cells or model["cells"] != cells:
        raise ValueError("Coverage mismatch")
    actual_folds = {fold["fold"]: fold["training"]["slin_gat"] for fold in model["folds"]}
    for record in audit["model_metrics"]["folds"]:
        fit = actual_folds[record["fold"]]
        if record["steps"] != [fit["updates"]] or record["samples"] != fit["held_n"]:
            raise ValueError("Fold evidence differs from saved model review")
    return {
        "cells": cells,
        "folds": len(actual_folds),
        "agreement": dict(counts),
        "checks": {name: item["status"] for name, item in audit.items()},
    }


def audit_code(sources: dict[str, SourceFile]) -> Record:
    totals: Counter[str] = Counter()
    individual = {}
    bodies: dict[str, list[str]] = defaultdict(list)
    for item in sources.values():
        measurement = item.lines()
        totals.update(measurement)
        individual[item.name] = dict(measurement)
        for signature, occurrences in item.inspect_bodies().items():
            bodies[signature].extend(occurrences)
    duplicates = [locations for locations in bodies.values() if len(locations) > 1]
    if duplicates:
        raise ValueError(f"Repeated function bodies {duplicates}")
    return {
        "counts": dict(totals),
        "files": individual,
        "functions": len(bodies),
        "duplicate_function_bodies": duplicates,
        "reachable_modules": dependency_check(sources),
        "line_measure": "Distinct physical lines containing a name, numeric token or string token. Import statement spans are removed in non_import_token_lines.",
    }


def file_records(root: Path) -> list[Record]:
    records = []
    for file in sorted(root.rglob("*")):
        if file.is_symlink():
            raise ValueError("Release files must be regular files")
        if not file.is_file() or file == root / "integrity_manifest.json":
            continue
        if file.stat().st_size == 0:
            raise ValueError(f"Empty file {file.name}")
        name = file.relative_to(root).as_posix()
        records.append({"path": name, "sha256": digest(file), "bytes": file.stat().st_size})
    return records


def manifest(root: Path) -> Record:
    plan = download_plan(root / "dataset_urls.txt", root / "evidence" / "geo_files.json")
    sources = python_inventory(root)
    return {
        "scope": "Every distributed file except this manifest. Paths relative to the project directory.",
        "files": file_records(root),
        "source_files_verified_in_catalogue": len(plan),
        "implementation": audit_code(sources),
        "mapping": check_mapping(root, sources),
        "observations": verify_observations(root),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the RV analysis archive")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = args.root / "integrity_manifest.json"
    checked = manifest(args.root)
    if args.write:
        write_json(path, checked)
    else:
        expected = json.loads(path.read_text())
        if expected != checked:
            raise ValueError("Release content differs from the manifest")


if __name__ == "__main__":
    main()
