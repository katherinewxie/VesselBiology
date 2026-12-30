"""Read the supplied H5AD once. Preserve the input order and avoid barcode joins across libraries."""

import os
import shutil
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from arborst.common import readj, require, sha

from ..core import SAMPLES
from ..tumor.matrices import M
from .base import LOOKUP, PANEL, SAMPLES_SKIN, STUDIES, TARGETS, WORK, finish, native_path, tab


def read_column(h, k):
    s = h["obs/" + k]
    if isinstance(s, h5py.Group):
        require(s.attrs["encoding-type"] == "categorical" and min(s["codes"][:]) >= 0, "Missing level")
        return pd.Categorical.from_codes(s["codes"][:], categories=s["categories"].asstr()[:])
    return s[:]


def encoded(h, name):
    k = h[name]
    require(k.attrs["encoding-type"] == "csr_matrix", "Review matrix storage")
    return sparse.csr_matrix(
        tuple(k[s][:] for s in ("data", "indices", "indptr")), shape=k.attrs["shape"]
    )


def process(h, digest, nbytes):
    g = pd.Index(h["var/_index"].asstr()[:])
    obs = pd.DataFrame({k: read_column(h, k) for k in h["obs"] if k not in ["_index", "Cell cycle"]})
    obs["lineage"] = [LOOKUP[s.split("-")[0]] for s in obs.leiden_sub]
    obs["study"] = obs["sample"].map(dict(zip(SAMPLES_SKIN, STUDIES, strict=True))).astype(str)
    require(
        len(obs) == 107778
        and len(g) == 21485
        and g.is_unique
        and set(TARGETS) <= set(g)
        and list(obs["sample"].cat.categories) == SAMPLES_SKIN
        and obs.sub_sample.nunique() == 16
        and obs.batch.nunique() == 7
        and obs.groupby("sub_sample", observed=True)["sample"].nunique().max() == 1
        and obs.groupby("sample", observed=True)["batch"].nunique().max() == 1,
        "Review the atlas",
    )
    ids = pd.Index(h["obs/_index"].asstr()[:])
    ndup = len(ids) - ids.nunique()
    nduplib = len(obs) - pd.MultiIndex.from_arrays([obs.sub_sample, ids]).nunique()
    print("Repeated names, all / within libraries", ndup, nduplib)
    require(nduplib == 0, "Repeated barcodes within library")
    retained = np.array([np.isfinite(h["var/n_cells-" + str(i)][:]) for i in range(7)])
    common = retained.all(0)
    require(common[g.get_indexer(TARGETS)].all(), "Primary targets missing")
    source = M / SAMPLES[0] / "receipt.json"
    panel = pd.Index(readj(source)["panel"])
    overlap = common & g.isin(panel)
    print("Shared genes", common.sum(), "shared with Xenium", overlap.sum())
    counts = encoded(h, "layers/counts")
    require(
        counts.shape == (len(obs), len(g))
        and np.min(counts.data) > 0
        and np.max(counts.data) < 2**30
        and np.array_equal(np.floor(counts.data), counts.data),
        "Expected counts",
    )
    counts = counts.astype("i4")
    counts.sort_indices()
    require(counts.has_canonical_format, "Repeated gene index in a row")
    raw = np.asarray(counts.sum(axis=1)).ravel()
    ngenes = counts.getnnz(1)
    print(
        "Disagreements with stored totals, gene counts",
        sum(raw != obs.n_counts),
        sum(ngenes != obs.n_genes),
    )
    # Upstream QC metadata precede within-batch gene filtering at three cells.
    obs["lost_counts"] = obs.n_counts.astype(int) - raw
    obs["lost_genes"] = obs.n_genes.astype(int) - ngenes
    print(obs[["lost_counts", "lost_genes"]].describe())
    require(
        (obs.lost_counts >= obs.lost_genes).all() and (obs.lost_genes >= 0).all(),
        "Stored QC does not bound the retained count matrix",
    )
    obs["retained_genes"] = ngenes
    obs["total"] = raw
    obs["common"] = counts @ common.astype("i4")
    obs["shared"] = counts @ overlap.astype("i4")
    obs["nonrp"] = counts @ (~g.str.startswith("Rp")).astype("i4")
    obs["qc"] = (
        ~obs.predicted_doublet
        & (obs.retained_genes >= 600)
        & (obs.pct_counts_mt < 5)
        & (
            obs.doublet_score
            <= obs.groupby("sub_sample", observed=True).doublet_score.transform(
                lambda s: s.quantile(0.95)
            )
        )
    )
    require((obs.common > 0).all(), "Empty common counts")
    selected = pd.Index([s for s in PANEL if s in g])
    vals = counts[:, g.get_indexer(selected)].toarray()
    print("QC ok", int(obs.qc.sum()), "counts", raw.sum())
    # Modeled log-expression is never used. Verify normalization on distributed rows.
    k = h["X"]
    require(np.array_equal(k["indptr"][:], counts.indptr), "Inconsistent matrix row support")
    rows = np.linspace(0, len(obs) - 1, 201, dtype=int)
    scales = []
    for i in rows:
        start, end = counts.indptr[i : i + 2]
        data = k["data"][start:end]
        indices = k["indices"][start:end]
        a = np.expm1(data[np.argsort(indices)].astype(float))
        b = counts.data[start:end]
        require(
            np.array_equal(np.sort(indices), counts.indices[start:end])
            and np.allclose(a / a.sum(), b / b.sum(), atol=1e-8),
            "Log normalization changed",
        )
        scales.append(a.sum())
    # Reconcile per-library gene totals and detect any nonzero outside retained features.
    presence = []
    for k in range(7):
        idx = obs.batch.eq(str(k)).to_numpy()
        x = counts[idx]
        seen = np.asarray(x.sum(0)).ravel() > 0
        require((~seen | retained[k]).all(), "Count in filtered feature")
        presence.append(
            {
                "batch": k,
                "retained": int(retained[k].sum()),
                "observed": seen.sum(),
                "rp": (retained[k] & g.str.startswith("Rp")).sum(),
                "cells": idx.sum(),
            }
        )
    print("Retention", presence)
    print("Subgroups", obs.lineage.value_counts().to_dict())
    groups = ["sample", "sub_sample", "batch", "lineage", "leiden_sub"]
    ix = obs.groupby(groups, sort=False, observed=True, dropna=False).ngroup().to_numpy()
    first = np.unique(ix, return_index=True)[1]
    keys = obs.iloc[first][groups].reset_index(drop=True).astype(str)
    reduce = sparse.csr_matrix((np.ones(len(obs), np.int32), (ix, np.arange(len(obs)))))
    for s in ["total", "common", "shared", "nonrp"]:
        keys[s] = reduce @ obs[s].to_numpy()
    keys["n"] = np.bincount(ix)
    y = (reduce @ counts).toarray()
    d = (reduce @ (counts > 0)).toarray()
    require(
        np.array_equal(y.sum(1), keys.total)
        and np.array_equal(y[:, common].sum(1), keys.common)
        and np.all(d <= y)
        and np.array_equal(reduce @ vals, y[:, g.get_indexer(selected)]),
        "Pseudobulk sum mismatch",
    )
    print("Counts by group", len(keys))
    obsfile = WORK / "skin_obs.parquet"
    obs.to_parquet(obsfile, index=False, compression="zstd")
    cache = WORK / "skin_counts.npz"
    np.savez_compressed(
        cache,
        genes=selected.to_numpy(dtype="U"),
        counts=vals,
        common=common[g.get_indexer(selected)],
        shared=overlap[g.get_indexer(selected)],
    )
    allgenes = WORK / "skin_bulk.npz"
    np.savez_compressed(
        allgenes,
        genes=g.to_numpy(dtype="U"),
        retained=retained,
        common=common,
        shared=overlap,
        counts=y,
        detected=d,
        group=ix,
    )
    qc = (
        obs.groupby(["sample", "sub_sample", "batch", "study"], observed=True)
        .agg(
            cells=("lineage", "size"),
            UMI=("total", "sum"),
            common=("common", "sum"),
            shared=("shared", "sum"),
            median_UMI=("total", "median"),
            median_genes=("retained_genes", "median"),
            lost_counts=("lost_counts", "sum"),
            cells_with_loss=("lost_counts", np.count_nonzero),
            median_mt_pct=("pct_counts_mt", "median"),
            QC=("qc", "sum"),
            doublets=("predicted_doublet", "sum"),
        )
        .reset_index()
    )
    print(qc.to_string(index=False))
    files = [
        tab("skin_qc", qc),
        tab("skin_batches", presence),
        tab("skin_groups", keys),
        tab(
            "skin_features",
            pd.DataFrame(
                {
                    "gene": g,
                    "common": common,
                    "on_xenium": g.isin(panel),
                    **{"batch_" + str(i): r for i, r in enumerate(retained)},
                }
            ),
        ),
    ]
    finish(
        "skin_intake",
        files,
        [Path(__file__), source],
        [obsfile, cache, allgenes],
        input_sha256=digest,
        bytes=nbytes,
        n_cells=len(obs),
        n_features=len(g),
        common=common.sum(),
        shared=overlap.sum(),
        molecules=raw.sum(),
        repeated_names=ndup,
        repeated_within=nduplib,
        rows_log1p=len(scales),
        min_log_scale=min(scales),
        max_log_scale=max(scales),
        subtypes=obs.leiden_sub.nunique(),
    )


def main():
    path = native_path()
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="skin-") as folder:
        tmp = Path(folder) / "data.h5ad"
        shutil.copyfile(path, tmp)
        h5 = sha(tmp)
        print("Source hash", h5)
        with h5py.File(tmp, "r") as h:
            process(h, h5, tmp.stat().st_size)


if __name__ == "__main__":
    main()
