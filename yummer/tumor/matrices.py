"""Align public dissociated tumors and the two internal cell tables to exact mouse symbols."""

import gzip
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from arborst.common import digest, readj, require, sha, writej

from ..core import CACHE, OUT, SAMPLES, private, raw, task
from .fetch import PUBLIC, REF

T = CACHE / "tumor"
O = OUT / "tumor"
M = T / "matrices"
MAIN = SAMPLES
SECOND = "GSM2945922"
META = ["cell_id", "x_um", "y_um", "transcript_counts", "area_um2", "nucleus_area_um2", "main"]


def panel():
    meta = readj(CACHE / MAIN[0] / "intake.json")
    path = raw(MAIN[0])[0] / "gene_panel.json"
    require(sha(path) == meta["sources"][path.name], "Panel changed")
    measured = sorted(
        t["type"]["data"]["name"]
        for t in readj(path)["payload"]["targets"]
        if t["type"]["descriptor"] == "gene"
    )
    require(
        len(measured) == len(set(measured)) == 5006 and meta["panel"] == digest(measured),
        "Unexpected symbols",
    )
    return pd.Index(measured)


def public(name, genes):
    record = readj(REF / ((PUBLIC[0] if name == SECOND else name) + ".json"))
    paths = {Path(url).name: REF / Path(url).name for url in record if name in url}
    for url, h in record.items():
        if name in url:
            require(sha(paths[Path(url).name]) == h, "Public file changed")
    if name == SECOND:
        ref = pd.read_csv(next(iter(paths.values())), sep="\t", index_col=0, dtype={0: "str"})
        require(ref.columns.is_unique, "Example cell keys duplicated")
        sym = ref.index
        x = sparse.csr_matrix(ref.to_numpy().T)
    else:

        def path(k):
            (f,) = (p for f, p in paths.items() if k in f)
            return f

        sym = pd.Index(pd.read_csv(path("features"), sep="\t", header=None)[1])
        cells = pd.Index(pd.read_csv(path("barcodes"), header=None)[0])
        with threadpool_limits(limits=2), gzip.open(path("matrix"), "rb") as f:
            x = mmread(f).T.tocsr()
        require(x.shape == (len(cells), len(sym)) and cells.is_unique, "Public keys")
    require(np.all(x.data >= 0) and (x.data == x.data.astype("i4")).all(), "Expected raw UMIs")
    total = np.asarray(x.sum(axis=1)).ravel()
    detected = x.getnnz(axis=1)
    mito = np.asarray(x[:, sym.str.lower().str.startswith("mt-")].sum(axis=1)).ravel()
    ix = genes.get_indexer(sym)
    good = (ix >= 0) & ~sym.duplicated(keep=False)
    # Keep one-to-one symbols. Drop public rows if the matching symbol is duplicated.
    aligned = (
        x[:, good]
        @ sparse.csr_matrix(
            (np.ones(good.sum(), np.int32), (np.arange(good.sum()), ix[good])),
            shape=(good.sum(), len(genes)),
        )
    ).tocsr()
    return (
        aligned,
        pd.DataFrame({"counts": total, "n": detected, "mt": mito}),
        genes[ix[good]].sort_values().tolist(),
        {p.name: sha(p) for p in paths.values()},
    )


def xenium(name, genes):
    root = raw(name)[0]
    path = root / "cell_feature_matrix.h5"
    before = readj(CACHE / name / "intake.json")
    cells = CACHE / name / "cells.parquet"
    require(
        sha(path) == before["sources"][path.name] and sha(cells) == before["files"]["cells.parquet"],
        "Input changed",
    )
    meta = pd.read_parquet(cells, columns=META)
    with h5py.File(path, "r") as f:
        h = f["matrix"]
        barcodes = pd.Index(h["barcodes"].asstr()[:])
        which = barcodes.get_indexer(meta.cell_id)
        feat = h["features"]
        rows = np.flatnonzero(feat["feature_type"].asstr()[:] == "Gene Expression")
        ix = pd.Index(feat["name"].asstr()[:][rows]).get_indexer(genes)
        require(
            len(barcodes) == len(meta) and min(which) >= 0 and min(ix) >= 0 and len(ix) == len(rows),
            "Cell/gene keys",
        )
        mat = sparse.csc_matrix((h["data"][:], h["indices"][:], h["indptr"][:]), shape=h["shape"][:])
        x = mat[rows[ix], :].T.tocsr()[which]
    require(np.array_equal(np.asarray(x.sum(axis=1)).ravel(), meta.transcript_counts), "Counts disagree")
    return x, meta, genes.tolist(), {path.name: sha(path), cells.name: sha(cells)}


def build(i):
    name = [*PUBLIC, SECOND, *MAIN][i]
    genes = panel()
    folder = private(M / name)
    x, meta, keep, source = (xenium if name in MAIN else public)(name, genes)
    x = x.astype(np.int32)
    x.sort_indices()
    sparse.save_npz(folder / "rna.npz", x)
    meta.to_parquet(folder / "obs.parquet", index=False)
    writej(
        folder / "receipt.json",
        {
            "name": name,
            "source": source,
            "code": sha(Path(__file__)),
            "shape": x.shape,
            "panel": genes.tolist(),
            "keep": keep,
            "files": {p: sha(folder / p) for p in ["rna.npz", "obs.parquet"]},
        },
    )
    print(name, len(keep), x.shape, x.sum(), flush=True)


def load(name):
    f = M / name
    q = readj(f / "receipt.json")
    require(all(sha(f / k) == v for k, v in q["files"].items()), "Matrix changed")
    return (
        sparse.load_npz(f / "rna.npz"),
        pd.read_parquet(f / "obs.parquet"),
        pd.Index(q["panel"]),
        set(q["keep"]),
    )


if __name__ == "__main__":
    build(task() if len(sys.argv) == 1 else int(sys.argv[1]))
