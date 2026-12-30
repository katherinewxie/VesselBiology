"""Compact, memory-mapped view of the Steele Xenium atlas plus an explicit sample manifest.

`python -B -m vascular.atlas` writes runs/cache/vascular/{data,indices,indptr}.npy, cells.parquet
and the version-controlled results/vascular/samples.tsv. Counts are raw. Nothing is imputed.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs/cache/vascular"
OUT = ROOT / "results/vascular"
ATLAS = Path(os.environ.get("STEELE_ATLAS", "/srv/disk00/xhx/cdc42_data/steele_counts.h5ad"))
OBS = Path(os.environ.get("STEELE_OBS", "/srv/disk00/xhx/cdc42_data/steele_obs.parquet"))
XENIUM = Path(os.environ.get("STEELE_XENIUM", "/srv/disk00/xhx/lasot_external/steele_xenium_morph"))

BEC = ["VE1_Art", "VE2", "VE3_Ven", "VE3_Ven_APLN+", "VE4_Cap"]
PERI = ["Pericyte1", "Pericyte2_VSMC"]
TCELL = ["T", "Th", "Treg", "TRM_IL13+", "Tnaive", "Tc1", "T_Prolif", "Tc0", "Treg_LRRC32+", "TRM_IL17+",
         "T_γδ", "Tc2", "Tc3_IFNGhi", "Treg/Tnaive_prolif", "Th/TRM prolif", "Tc_Prolif"]
MAC = ["Mac2", "Mac1", "Mac2_CCL14hi", "Mac_TREM2+LPL+", "Mac_CX3CR1+", "Monocyte"]
DC = ["cDC2", "cDC1", "cDC", "cDC2: MMP12hi", "MigDC (cDC2)", "cDC2: EREG+CCR7+", "cDC2_cycling", "pDC",
      "MoDC", "MigDC (cDC1)", "TransitionalDC"]
BROAD = ({k: "BEC" for k in BEC} | {k: "Pericyte" for k in PERI} | {k: "T" for k in TCELL}
         | {k: "Mac" for k in MAC} | {k: "DC" for k in DC}
         | {"LE": "LEC", "Mast cell": "Mast", "LC": "LC", "Smooth muscle": "SMC", "Plasma cell": "Plasma",
            "Bcell": "B", "NK": "NK", "F3: FRC-like": "F3", "F2/3: Perivascular": "F2/3",
            "F2: Universal": "F2", "F1: Superficial": "F1", "nmSchwann": "Schwann", "mSchwann": "Schwann",
            "Adipocyte": "Adipocyte", "Melanocyte": "Melanocyte", "Merkel cell": "Other",
            "Neutrophil": "Other"})


def broad(a):
    if a in BROAD:
        return BROAD[a]
    if a.startswith("F4") or a.startswith("F5") or a.startswith("F6"):
        return "Fib_other"
    if a.startswith("ILC"):
        return "ILC"
    if a.startswith("KC"):
        return "KC_adnexal" if ("HF" in a or "Seb" in a) else "KC"
    if a.startswith("Sweat"):
        return "Sweat"
    return "Other"


def manifest(o):
    """One row per sample and raw region. Every exclusion is recorded with a reason."""
    g = o.groupby(["sample_id", "bundle"], observed=True).size().rename("n_cells").reset_index()
    g = g[g.n_cells >= 100].copy()
    rows = []
    for r in g.itertuples(index=False):
        s, b = r.sample_id, r.bundle
        import re

        d = re.search(r"(BK|CE)\d+", s).group(0)
        dis = "PSO" if d.startswith("CE") else "AD"
        cohort, state, why = "primary", None, ""
        if s.startswith("3D_"):
            cohort, state = "serial", "L" if "BK22" in s else "W12"
        elif re.match(r"^(BK|CE)\d+-SKI", s):
            cohort = "validation"
            state = {"BK21": "L", "BK22": "NL", "BK23-SKI-27-FO-1": "L", "BK23-SKI-27-FO-5": "W12",
                     "BK27-SKI-27-FO-1": "L", "BK27-SKI-27-FO-5": "W12", "BK30": "D14", "BK39": "L",
                     "BK51": "Relapse", "CE": "NL_res"}
            state = next(v for k, v in state.items() if s.startswith(k))
        elif "replicate" in s:
            cohort = "replicate"
        if state is None:
            for k, v in [("wk8 relaspe", "PastL_w8"), ("wk8 Relapse", "Relapse"), ("Never Lesional", "Never"),
                         ("Past Lesional", "PastL"), ("Non-lesional Baseline", "NL"),
                         ("Lesional Baseline", "L"), ("Week 12", "W12"), ("Day 14", "D14"),
                         ("Baseline_never", "Never"), ("Week 8 (resolved)", "W8"),
                         ("Lesional_", "L"), ("Baseline_resolved", "NL_res")]:
                if s.startswith("Lesional_"):
                    state = "L"
                    break
                if k in s:
                    state = v
                    break
        if s == "3D_BK25_week12-D2":
            why = "atlas sample mixes two donors"
        elif d == "BK30" and state in ("L", "NL"):
            why = "contradictory lesional/non-lesional labels"
        rows.append((s, b, d, dis, cohort, state, r.n_cells, "SKI-20" in s, why))
    m = pd.DataFrame(rows, columns=["sample", "bundle", "donor", "disease", "cohort", "state", "n_cells", "alt",
                                    "exclude"]).drop(columns="alt")
    m["panel"] = np.where(m.bundle.str.contains("0027131|0027175"), "hSkin_v1", "hAtlas_v1.1")
    m["run"] = m.bundle.str.extract(r"__(\d{8}__\d{6})$")[0]
    drug = o.dropna(subset=["Drug"]).groupby("Sanger patient ID", observed=True).Drug.first()
    m["drug"] = m.donor.map(drug.to_dict()).fillna("")
    m.insert(0, "sid", np.arange(len(m)))
    return m


def build():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with h5py.File(ATLAS, "r") as f:
        genes = f["var/_index"][:].astype(str)
        ip = f["X/indptr"][:]
        n = len(f["X/data"])
        d = np.lib.format.open_memmap(CACHE / "data.npy", "w+", np.uint16, (n,))
        i = np.lib.format.open_memmap(CACHE / "indices.npy", "w+", np.uint16, (n,))
        for a in range(0, n, 40_000_000):
            sl = slice(a, min(n, a + 40_000_000))
            v = f["X/data"][sl]
            if not (v == np.rint(v)).all() or v.max() > 65535:
                raise ValueError("Counts are not integers")
            d[sl], i[sl] = v, f["X/indices"][sl]
        np.save(CACHE / "indptr.npy", ip)
    np.save(CACHE / "genes.npy", genes)
    cols = ["sample_id", "x_centroid", "y_centroid", "lvl5_annotation", "niche19", "Drug", "Sanger patient ID"]
    o = pd.read_parquet(OBS, columns=cols)
    ix = pd.Series(o.index.astype(str))
    o = o.reset_index(drop=True)
    o["barcode"] = ix.str.extract(r"^([a-p]+-\d+)")[0].to_numpy()
    o["bundle"] = ix.str.replace(r"^[a-p]+-\d+[_-]?", "", regex=True).to_numpy()
    for c in ("sample_id", "lvl5_annotation"):
        o[c] = o[c].astype(str)
    m = manifest(o)
    m.to_csv(OUT / "samples.tsv", sep="\t", index=False)
    key = {(s, b): k for s, b, k in zip(m["sample"], m.bundle, m.sid)}
    c = pd.DataFrame({
        "sid": np.array([key.get(k, -1) for k in zip(o.sample_id, o.bundle)], np.int16),
        "barcode": o.barcode, "x": o.x_centroid.astype(np.float32), "y": o.y_centroid.astype(np.float32),
        "ann": o.lvl5_annotation.astype("category"),
        "type": o.lvl5_annotation.map({a: broad(a) for a in o.lvl5_annotation.unique()}).astype("category"),
        "niche": o.niche19.astype(str).astype("category")})
    with ThreadPoolExecutor(16) as ex:
        ip = np.load(CACHE / "indptr.npy")
        d = np.load(CACHE / "data.npy", mmap_mode="r")
        ed = np.linspace(0, len(c), 65).astype(int)

        def tot(k):
            a, b = ed[k], ed[k + 1]
            cs = np.concatenate([[0], np.cumsum(d[ip[a]:ip[b]], dtype=np.int64)])
            return cs[ip[a + 1:b + 1] - ip[a]] - cs[ip[a:b] - ip[a]]

        c["n_counts"] = np.concatenate(list(ex.map(tot, range(64)))).astype(np.int32)
    c.to_parquet(CACHE / "cells.parquet")
    return m, c


def genes():
    return np.load(CACHE / "genes.npy")


def cells():
    return pd.read_parquet(CACHE / "cells.parquet")


def samples():
    return pd.read_csv(OUT / "samples.tsv", sep="\t", keep_default_na=False)


def matrix(rows=None):
    """CSR counts for the requested rows (sorted integer index) without loading the entire atlas."""
    ip = np.load(CACHE / "indptr.npy")
    d = np.load(CACHE / "data.npy", mmap_mode="r")
    i = np.load(CACHE / "indices.npy", mmap_mode="r")
    m = sp.csr_matrix((0, len(genes())))
    if rows is None:
        return sp.csr_matrix((np.asarray(d), np.asarray(i).astype(np.int32), ip), shape=(len(ip) - 1, m.shape[1]))
    rows = np.asarray(rows)
    ln = ip[rows + 1] - ip[rows]
    np_ = np.concatenate([[0], np.cumsum(ln)])
    take = np.repeat(ip[rows] - np_[:-1], ln) + np.arange(np_[-1])
    return sp.csr_matrix((d[take], i[take].astype(np.int32), np_), shape=(len(rows), m.shape[1]))


def pseudobulk():
    """Counts per sample x fine annotation for every gene."""
    from multiprocessing import get_context

    c = cells()
    g = c.groupby(["sid", "ann"], observed=True).indices
    keys = [k for k in g if k[0] >= 0]
    with get_context("fork").Pool(16) as p:
        out = p.map(_sum, [np.sort(g[k]) for k in keys], chunksize=8)
    np.savez_compressed(CACHE / "pseudobulk.npz", counts=np.array(out, np.int64),
                        sid=np.array([k[0] for k in keys]), ann=np.array([k[1] for k in keys]),
                        n=np.array([len(g[k]) for k in keys]))


def _sum(rows):
    return np.asarray(matrix(rows).sum(0)).ravel()


if __name__ == "__main__":
    m, c = build()
    pseudobulk()
    print(m.groupby(["cohort", "disease", "state"]).size().to_string())
    print((c.sid < 0).sum(), "cells outside a mapped sample")
    print(c.groupby("type", observed=True).size().sort_values().to_string())
