"""Blood endothelial calls from a cell × gene matrix and frozen RNA profiles.

Coordinates, cells from other sections, stain, outcomes and transferred target
labels are unnecessary here. All classes except the first are competitors only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from arborst import xenium
from arborst.common import digest, require

PANEL_SHA = "6fdc3cd41b047bbd2c770a86526fcc138a769eb4fd4cccf5f8dd0c70a7cd7b88"
MARKERS = (*xenium.ENDOTHELIAL, *xenium.BLOOD, *xenium.LYMPH)


@dataclass(frozen=True)
class Matrix:
    """Nonnegative integer counts. Keys are local to one acquisition region."""

    cells: pd.Index
    genes: pd.Index
    x: sparse.csr_matrix

    def check(self):
        require(
            self.x.shape == (len(self.cells), len(self.genes)) and self.x.format == "csr",
            "Expected sparse cell × gene counts",
        )
        for index in (self.cells, self.genes):
            require(index.is_unique and not index.hasnans, "Missing or duplicate matrix key")
        require(self.x.dtype.kind in "ui" and (self.x.data >= 0).all(), "Invalid count")
        return self

    def subset(self, cells):
        cells = pd.Index(cells)
        i = self.cells.get_indexer(cells)
        require((i >= 0).all(), "Missing cell barcode")
        return Matrix(cells, self.genes, self.x[i]).check()

    def counts(self, genes):
        cols = self.genes.get_indexer(genes)
        require((cols >= 0).all(), "Required genes are unmeasured")
        return self.x[:, cols]

    def markers(self):
        """The original hAtlas v1.1 rule. Two legacy marker slots are unmeasured."""
        absent = set(MARKERS) - set(self.genes)
        require(absent == {"CCL21", "LYVE1"}, "Unexpected marker panel")
        measured = [g for g in MARKERS if g not in absent]
        frame = pd.DataFrame(self.counts(measured).toarray(), columns=measured)
        # Both slots are disabled by the original panel-specific rule. They
        # are never features of the likelihood or part of its count threshold.
        return xenium.marker_calls(frame.assign(LYVE1=0, CCL21=0))


def native(path: Path) -> Matrix:
    """Read Xenium HDF5 feature × barcode CSC as cell × gene CSR without densifying."""
    with h5py.File(path, "r") as h:
        m = h["matrix"]
        ids = pd.Index(m["barcodes"].asstr()[:])
        mask = m["features/feature_type"].asstr()[:] == "Gene Expression"
        genes = pd.Index(m["features/name"].asstr()[:][mask])
        rows = sparse.csr_matrix(
            (m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:][::-1])
        )
    require(digest(sorted(genes)) == PANEL_SHA, "Require the verified hAtlas v1.1 panel")
    rows.check_format(full_check=True)
    rows = rows[:, mask]
    rows.sum_duplicates()
    rows.eliminate_zeros()
    return Matrix(ids, genes, rows).check()


def profiles(pooled, floor):
    """Equal donor mean of within-class compositions, with strictly positive support."""
    require(
        pooled.ndim == 3 and pooled.dtype.kind in "ui" and (pooled >= 0).all() and floor > 0,
        "Expected donor × class × gene counts and a positive floor",
    )
    total = pooled.sum(axis=2, keepdims=True, dtype=np.float64)
    have = (total > 0).sum(axis=0)
    require((have > 0).all(), "No source evidence for one or more profiles")
    p = (pooled / np.maximum(total, 1)).sum(axis=0) / have
    p += floor
    return p / p.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class Caller:
    """One blood decision per cell. Margin units are natural log likelihood."""

    genes: pd.Index
    prob: np.ndarray
    min_counts: int

    @classmethod
    def load(cls, path, *, marker_groups=False):
        with np.load(path, allow_pickle=False) as z:
            require(str(z["version"]) == "ArborST-I-RNA-v1", "Wrong profile format")
            name = "marker" if marker_groups else "atlas"
            require(z[name + "_types"][0] == "BEC", "Wrong likelihood reference")
            return cls(pd.Index(z["genes"]), z[name], int(z["min_counts"])).check()

    def check(self):
        require(
            self.genes.is_unique
            and not self.genes.hasnans
            and "CCL19" not in self.genes
            and not set(self.genes).intersection(xenium.EPITHELIAL),
            "Unsafe likelihood panel",
        )
        require(
            self.prob.ndim == 2
            and self.prob.shape[0] >= 2
            and self.prob.shape[1] == len(self.genes)
            and (self.prob > 0).all()
            and np.allclose(self.prob.sum(axis=1), 1, rtol=0, atol=1e-12)
            and self.min_counts >= 1,
            "Invalid RNA profiles",
        )
        return self

    def classify(self, matrix: Matrix, marker_calls):
        """The multinomial coefficient cancels. Ties, low yield and conflicting calls fail closed."""
        self.check()
        x = matrix.check().counts(self.genes)
        calls = np.asarray(marker_calls)
        require(
            calls.shape == (x.shape[0],) and set(calls) <= {"blood", "lymphatic", "uncertain", "other"},
            "Invalid marker decisions",
        )
        n = np.asarray(x.sum(axis=1)).ravel()
        scores = x @ np.log(self.prob).T
        margin = scores[:, 0] - scores[:, 1:].max(axis=1)
        require(np.isfinite(margin).all(), "Invalid likelihood")
        eligible = (n >= self.min_counts) & (margin > 0)
        veto = calls == "lymphatic"
        return pd.DataFrame(
            {
                "cell_id": matrix.cells,
                "n": n,
                "margin": margin,
                "veto": eligible & veto,
                "blood": eligible & ~veto,
            }
        )

    def __call__(self, matrix: Matrix):
        return self.classify(matrix, matrix.markers())
