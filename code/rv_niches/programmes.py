from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Float = NDArray[np.float64]
Index = NDArray[np.int64]
Mask = NDArray[np.bool_]
Str = NDArray[np.str_]
Array = NDArray[Any]
Record = dict[str, Any]

BULK = {
    "lipid": "CD36 FABP4 FABP5 LPL APOE PLIN2 SOAT1 NCEH1 LIPA ABCA1 ABCG1 PPARG SREBF1 SCD FASN HMGCR LDLR LRP1 CES1 DGAT1 NR1H3 NR1H2 SLC27A1 SLC27A4 APOC1 ACLY SREBF2".split(),
    "macrophage": "CD68 CD163 MARCO C1QA C1QB C1QC CSF1R PTPRC LYZ AIF1 MRC1 MSR1".split(),
    "foam": "TREM2 GPNMB SPP1 APOE FABP5 PLIN2 LGALS3 MMP12 CD9 CTSB CTSD LAMP1".split(),
    "matrix": "COL1A1 COL1A2 COL3A1 FN1 POSTN TGFB1 CCN2 ACTA2 LOX TIMP1 SERPINE1 THBS1 COMP SPARC FBLN2 COL5A1 COL5A2 COL6A1 COL6A2 COL6A3 MMP2 TIMP2".split(),
    "fibroblast": "PDGFRA PDPN FAP COL1A1 POSTN DCN LUM".split(),
    "hypoxia": "HIF1A VEGFA SLC2A1 LDHA PGK1 ENO1 BNIP3 NDRG1 ADM CA9 EGLN3 PDK1".split(),
}
PANEL = {
    "lipid": "LPL CD36 PPARG PLIN4 TREM2".split(),
    "macrophage": "CD68 CD163 MARCO PTPRC AIF1 MRC1".split(),
    "foam": ["TREM2"],
    "matrix": "FN1 ACTA2 SERPINE1 COL5A2".split(),
    "fibroblast": "PDGFRA PDPN DCN".split(),
    "hypoxia": ["HIF1A", "VEGFA"],
}
KEY_GENES = "LPL CD36 FABP4 FABP5 PLIN2 TREM2 GPNMB SPP1 APOE PPARG CD68 CD163 COL1A1 POSTN FN1 VEGFA".split()
STAGES = ("NF", "pRV", "RVF")


def standardize(x: Array, axis: int = 0, ddof: int = 0) -> Float:
    data = np.asarray(x, dtype=np.float64)
    if not np.isfinite(data).all() or data.shape[axis] <= ddof:
        raise ValueError("Invalid observations for scaling")
    centered = data - data.mean(axis=axis, keepdims=True)
    scale = data.std(axis=axis, keepdims=True, ddof=ddof)
    np.divide(centered, scale, out=centered, where=scale > 1e-12)
    return np.asarray(np.where(scale > 1e-12, centered, 0.0), dtype=np.float64)


@dataclass(frozen=True)
class Coverage:
    present: list[str]
    absent: list[str]
    indices: Index

    def summary(self) -> Record:
        return {"present": self.present, "absent": self.absent, "count": len(self.present)}


def coverage(genes: Sequence[str], definitions: Mapping[str, list[str]]) -> dict[str, Coverage]:
    positions = {gene.upper(): i for i, gene in enumerate(genes)}
    if len(positions) != len(genes):
        raise ValueError("Resolve duplicate gene symbols before scoring")
    result = {}
    for name, members in definitions.items():
        if len(set(members)) != len(members):
            raise ValueError(f"Repeated gene in {name}")
        found = [gene for gene in members if gene in positions]
        missing = [gene for gene in members if gene not in positions]
        if not found:
            raise ValueError(f"No genes available for {name}")
        indices = np.array([positions[gene] for gene in found], dtype=np.int64)
        result[name] = Coverage(found, missing, indices)
    return result


def protect_inputs(names: Sequence[str]) -> None:
    blocked = set(PANEL["lipid"]) | set(BULK["lipid"])
    for name in names:
        if name not in ("macrophage", "matrix", "hypoxia"):
            raise ValueError("Unapproved input programme")
        if blocked.intersection(PANEL[name]):
            raise ValueError(f"Target gene in model feature {name}")
