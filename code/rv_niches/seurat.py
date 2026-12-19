import gzip
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csc_matrix

from .programmes import Array, Record


@dataclass
class RValue:
    data: Any
    attributes: dict[str, "RValue"]

    def slot(self, name: str) -> "RValue":
        if name not in self.attributes:
            raise ValueError(f"Missing Seurat attribute {name}")
        return self.attributes[name]

    def strings(self) -> list[str]:
        if not isinstance(self.data, list) or not all(isinstance(x, str) for x in self.data):
            raise ValueError("Expected a complete R character vector")
        return self.data

    def fields(self) -> dict[str, "RValue"]:
        names = self.slot("names").strings()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate names in R list")
        return dict(zip(names, self.data, strict=True))

    def column(self) -> Array:
        if "levels" in self.attributes:
            labels = np.asarray(self.slot("levels").strings())
            codes = np.asarray(self.data, dtype=np.int64)
            if (codes < 1).any() or (codes > len(labels)).any():
                raise ValueError("Missing or invalid factor level")
            return labels[codes - 1]
        if isinstance(self.data, list):
            return np.asarray(self.strings())
        return np.asarray(self.data)


class SeuratStream:
    def __init__(self, content: bytes):
        self.content = content
        self.position = 0
        self.symbols: list[str] = []
        self.integer = struct.Struct(">i")

    def take(self, size: int) -> bytes:
        end = self.position + size
        if size < 0 or end > len(self.content):
            raise ValueError("Invalid RDS byte range")
        start = self.position
        self.position = end
        return self.content[start:end]

    def number(self) -> int:
        if self.position + 4 > len(self.content):
            raise ValueError("Incomplete RDS integer")
        value = self.integer.unpack_from(self.content, self.position)[0]
        self.position += 4
        return int(value)

    def size(self) -> int:
        length = self.number()
        if length < 0 or length > len(self.content) - self.position:
            raise ValueError("Unsupported R vector length")
        return length

    def text(self) -> str | None:
        if self.number() & 255 != 9:
            raise ValueError("Expected R string")
        length = self.number()
        if length == -1:
            return None
        return self.take(length).decode("utf-8")

    def symbol(self) -> str:
        token = self.number()
        if token == 1:
            label = self.text()
            if not label:
                raise ValueError("Invalid attribute name")
            self.symbols.append(label)
            return label
        offset = token >> 8
        if token & 255 != 255 or not 1 <= offset <= len(self.symbols):
            raise ValueError("Unknown R symbol reference")
        return self.symbols[offset - 1]

    def attributes(self, depth: int) -> dict[str, RValue]:
        items: dict[str, RValue] = {}
        while True:
            tag = self.number()
            if tag == 254:
                return items
            if tag != 1026:
                raise ValueError(f"Expected tagged attribute at byte {self.position - 4}")
            key = self.symbol()
            if key in items:
                raise ValueError(f"Duplicate R attribute {key}")
            items[key] = self.value(depth + 1)

    def vector(self, kind: int) -> Array:
        count = self.size()
        dtype = np.dtype(">f8" if kind == 14 else ">i4")
        end = self.position + count * dtype.itemsize
        if end > len(self.content):
            raise ValueError("Truncated R vector")
        result = np.frombuffer(self.content, dtype, count, self.position)
        self.position = end
        return result

    def value(self, depth: int) -> RValue:
        if depth > 45:
            raise ValueError("RDS nesting exceeds Seurat layout")
        flags = self.number()
        kind = flags & 255
        data: Any
        if kind in (10, 13, 14):
            data = self.vector(kind)
        elif kind == 16:
            data = [self.text() for _ in range(self.size())]
        elif kind == 19:
            data = [self.value(depth + 1) for _ in range(self.size())]
        elif kind in (25, 254):
            data = None
        else:
            raise ValueError(f"Unsupported R type {kind} at byte {self.position - 4}")
        attrs = self.attributes(depth) if flags & 512 else {}
        return RValue(data, attrs)

    def read(self) -> RValue:
        if self.take(2) != b"X\n" or self.number() != 3:
            raise ValueError("Expected version 3 XDR")
        self.take(8)
        if self.take(self.size()) != b"UTF-8":
            raise ValueError("Expected UTF-8 encoding")
        root = self.value(0)
        if self.position != len(self.content):
            raise ValueError("Trailing data after R object")
        if root.slot("class").strings() != ["Seurat"]:
            raise ValueError("Object is not a Seurat atlas")
        return root


def axis_names(assay: RValue, axis: str, length: int) -> list[str]:
    layout = assay.slot(axis)
    names: list[str] = layout.slot("dimnames").data[0].strings()
    if len(names) != length or len(set(names)) != length:
        raise ValueError(f"Invalid {axis} names")
    if not np.all(layout.data == 1):
        raise ValueError("Expected a single complete assay layer")
    return names


def sparse_counts(layer: RValue) -> csc_matrix:
    if layer.slot("class").strings() != ["dgCMatrix"]:
        raise ValueError("Expected column-compressed counts")
    shape = tuple(int(n) for n in layer.slot("Dim").data)
    values = layer.slot("x").data.astype(np.float64)
    indices = layer.slot("i").data.astype(np.int32)
    column_start = layer.slot("p").data.astype(np.int32)
    if len(shape) != 2 or len(column_start) != shape[1] + 1:
        raise ValueError("Inconsistent sparse dimensions")
    if column_start[0] != 0 or column_start[-1] != len(values):
        raise ValueError("Invalid column offsets")
    if len(indices) != len(values) or (np.diff(column_start) < 0).any():
        raise ValueError("Corrupt sparse arrays")
    if (indices < 0).any() or (indices >= shape[0]).any():
        raise ValueError("Feature outside matrix")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Invalid transcript counts")
    counts = csc_matrix((values, indices, column_start), shape=shape)
    if not counts.has_canonical_format:
        raise ValueError("Unexpected duplicate or unsorted counts")
    return counts


def read_xenium(path: Path) -> tuple[csc_matrix, list[str], Record]:
    with gzip.open(path, "rb") as stream:
        root = SeuratStream(stream.read(520_000_000)).read()
    assay = root.slot("assays").fields()["Xenium"]
    layer = assay.slot("layers").fields()["counts"]
    counts = sparse_counts(layer)
    genes = axis_names(assay, "features", counts.shape[0])
    cells = axis_names(assay, "cells", counts.shape[1])
    frame = root.slot("meta.data")
    if frame.slot("row.names").strings() != cells:
        raise ValueError("Metadata rows do not match count columns")
    fields = frame.fields()
    required = [
        "x_centroid",
        "y_centroid",
        "patient",
        "group",
        "cell_type_seurat",
        "cell_type_rctd_doublet",
    ]
    meta = {key: fields[key].column() for key in required}
    if any(col.shape != (len(cells),) for col in meta.values()):
        raise ValueError("Incomplete atlas metadata")
    library = np.asarray(counts.sum(axis=0)).ravel()
    detection = np.diff(counts.indptr)
    if not np.allclose(library, fields["nCount_Xenium"].column(), rtol=1e-12, atol=1e-12):
        raise ValueError("Cell totals differ from Xenium metadata")
    if not np.array_equal(detection, fields["nFeature_Xenium"].column()) or np.any(
        counts.data == 0
    ):
        raise ValueError("Detected features differ from Xenium metadata")
    meta["barcode"] = np.asarray(cells)
    return counts, genes, meta
