from pathlib import Path

import numpy as np

from .bulk_sources import Bulk, studies
from .contrasts import distribution, mean_contrast, trend
from .programmes import BULK, KEY_GENES, Float, Record, coverage, standardize
from .storage import annotations


def transformed(study: Bulk) -> Float:
    study.validate()
    levels = study.expression
    if study.transform == "cpm":
        levels = levels * (1_000_000.0 / study.library)
    logged = np.log2(levels + 1)
    if study.transform == "fpkm":
        logged -= logged.mean(axis=1, keepdims=True)
    return np.asarray(logged, dtype=np.float64)


def study_contrasts(study: Bulk, data: Float) -> Record:
    if study.accession in ("GSE345645", "GSE120852"):
        return trend(data, study.order, study.groups)
    reference = data[study.order == 0]
    comparisons = {
        name: mean_contrast(data[study.order == group], reference)
        for group, name in enumerate(study.groups[1:], 1)
    }
    if study.accession == "GSE283567":
        comparisons["both_exposures"] = mean_contrast(data[study.order > 0], reference)
    return {"reference_label": study.groups[0], "contrasts": comparisons}


def analyse_study(study: Bulk, reference: list[Bulk]) -> Record:
    if any(other.genes != study.genes or other.accession != study.accession for other in reference):
        raise ValueError("Incompatible standardization reference")
    logged = transformed(study)
    combined = np.column_stack([logged, *(transformed(other) for other in reference)])
    eligible = combined.std(axis=1, ddof=1) > 1e-12
    scaled = standardize(combined, axis=1, ddof=1)[:, : logged.shape[1]]
    definitions = dict(BULK)
    if study.accession == "GSE120852":
        definitions["exploratory_uptake"] = ["CD36", "LPL", "LDLR", "LRP1"]
        definitions["exploratory_efflux"] = ["ABCA1", "ABCG1"]
    genes = coverage(study.genes, definitions)
    scores = {}
    for name, selection in genes.items():
        usable = selection.indices[eligible[selection.indices]]
        if not len(usable):
            raise ValueError(f"No variable genes for {name}")
        values = scaled[usable].mean(axis=0)
        scores[name] = {
            "coverage": selection.summary(),
            "constant_genes": [study.genes[i] for i in selection.indices if not eligible[i]],
            "scored_genes": len(usable),
            "overall": distribution(values),
            "statistics": study_contrasts(study, values),
        }
    gene_rows = dict(zip(study.genes, logged, strict=True))
    key = {gene: study_contrasts(study, gene_rows[gene]) for gene in KEY_GENES if gene in gene_rows}
    return {
        "metadata": study.provenance,
        "tissue": study.tissue,
        "scale": study.transform,
        "standardization_samples": combined.shape[1],
        "programmes": scores,
        "key_genes_log2": key,
        "missing_key_genes": [g for g in KEY_GENES if g not in key],
    }


def sample_flow(directory: Path, datasets: list[Bulk]) -> Record:
    flow = {}
    for accession in sorted({study.accession for study in datasets}):
        rows = annotations(directory, accession)
        if accession == "GSE120852":
            removed = {"left_ventricle": sum(r["tissue"] == "Left Ventricle" for r in rows)}
        elif accession == "GSE283567":
            removed = {"knockout": sum("Floxed WT" not in r["genotype"] for r in rows)}
        elif accession == "GSE186989":
            removed = {"chrysin": sum("(Chrysin)" in r["treatment"] for r in rows)}
        else:
            removed = {}
        included = {
            study.tissue: len(study.order) for study in datasets if study.accession == accession
        }
        if sum(included.values()) + sum(removed.values()) != len(rows):
            raise ValueError("Bulk selection does not account for every sample")
        flow[accession] = {
            "deposited": len(rows),
            "selected_by_tissue": included,
            "excluded": removed,
        }
    return flow


def bulk_analysis(directory: Path) -> Record:
    summary = {}
    datasets = list(studies(directory))
    for study in datasets:
        name = study.accession + "_" + study.tissue
        if name in summary:
            raise ValueError("Repeated assay and tissue")
        others = [s for s in datasets if s.accession == study.accession and s is not study]
        summary[name] = analyse_study(study, others)
    total = sum(s["metadata"]["selected"] for s in summary.values())
    if total != 198:
        raise ValueError("Selected sample count differs from Table 1")
    return {"n_samples": total, "sample_flow": sample_flow(directory, datasets), "studies": summary}
