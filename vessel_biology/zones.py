"""Genes that change with distance from the vessel wall inside one cell type. Exploratory, added after the first atlas results, see AMENDMENT3.md.

python -m vessel_biology.zones atlas|ssc [label column]     writes outputs/vessel_biology/<cohort>/zones_<type>[_rna].tsv

Cells: 0 to 60 um outside a wall, at least 30 transcripts, over 30 um from any epithelial cell.
Slope: change of the log rate per transcript for every 10 um, one donor at a time, within region and band of distance to epithelium. One Newton step from zero.
The same slope around outlines moved to vessel-free dermis shows what distance to an arbitrary outline does.
clean: no cell type of another lineage has a higher rate, so that neighbors' transcripts cannot make the gradient alone.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

from . import analyze as AN
from .controls import REPEATS, read
from .data import OUT
from .followup import EPITHELIUM

PLAN = AN.PLAN
TYPES = ["T", "Mac", "DC", "Mast", "F1", "F2", "F3", "Pericyte"]
LINEAGE = [{"T", "NK", "ILC"}, {"Mac", "DC", "LC"}, {"F1", "F2", "F2/3", "F3", "Fib_other"}, {"Pericyte", "SMC"}]
BANDS = [30, 60, 100, 200, 400, 1e9]
MIN_COUNT = 20


def epithelium(C, col):
    e = np.full(len(C), 1e6)
    for _, g in C.groupby("region"):
        q = g[g[col].isin(EPITHELIUM)]
        if len(q):
            e[g.index] = cKDTree(q[["x", "y"]]).query(g[["x", "y"]])[0]
    return e


def gradient(x, n, dist, stratum):
    """Slope of the log rate of each column of x on dist / 10."""
    z, s = dist / 10, pd.factorize(stratum)[0]
    w = np.bincount(s, n)
    m = np.bincount(s, n * z) / w
    v = np.bincount(s, n * z * z) / w - m**2
    u, i, y = x.T @ (z - m[s]), x.T @ v[s], np.asarray(x.sum(0)).ravel()
    with np.errstate(all="ignore"):
        return np.where((y >= MIN_COUNT) & (i > 0), u / i, np.nan)


def slopes(C, kind, col):
    keep = (C[col] == kind) & (C.n >= PLAN["min_n"]) & (C.dist > 0) & (C.dist <= PLAN["far_um"]) & (C.epi > 30)
    names, x = AN.expression(C, keep)
    c = C[keep]
    s = (c.region + "|" + pd.cut(c.epi, BANDS).astype(str)).to_numpy()
    n = np.asarray(x.sum(1)).ravel().astype(float)
    out = {d: gradient(x[i], n[i], c.dist.to_numpy()[i], s[i]) for d, i in c.groupby("donor").indices.items() if len(i) >= 100}
    return pd.DataFrame(out, index=names), {d: len(i) for d, i in c.groupby("donor").indices.items()}


def rates(C, col):
    r, rng = {}, np.random.default_rng(PLAN["seed"])
    for k, g in C[(C.n >= PLAN["min_n"])].groupby(col, observed=True):
        if len(g) < 200 or k in ("low", "Other"):
            continue
        i = C.index.isin(rng.choice(g.index, min(len(g), 15000), replace=False))
        names, x = AN.expression(C, i)
        r[k] = pd.Series(1e4 * np.asarray(x.sum(0)).ravel() / x.sum(), index=names)
    return pd.DataFrame(r)


def one(kind):
    m, cells = slopes(WALL, kind, COL)
    r = AN.screen(m, max(6, int(np.ceil(.7 * m.shape[1])))).set_index("gene")
    q, _ = slopes(MOVED, kind, COL)
    r["moved_mean"] = q.mean(axis=1).reindex(r.index)
    d = (m - q.reindex(columns=m.columns)).reindex(r.index)
    r["over_moved"] = d.mean(axis=1)
    r["over_moved_p"] = [AN.sign_flip(v) if v.notna().sum() >= 6 else np.nan for _, v in d.iterrows()]
    same = next((g for g in LINEAGE if kind in g), {kind})
    other = RATE.drop(columns=[k for k in RATE if k in same])
    r["rate"], r["rate_other"], r["other"] = RATE[kind].reindex(r.index), other.max(axis=1).reindex(r.index), other.idxmax(axis=1).reindex(r.index)
    r["clean"] = r.rate >= r.rate_other
    return kind, r.reset_index(), m, cells


if __name__ == "__main__":
    cohort, COL = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "type"
    if cohort == "ssc" and not (OUT / "frozen_discovery.json").exists():
        raise SystemExit("The replication cohort opens only after the discovery results are frozen")
    WALL = read(cohort)[0]
    WALL["epi"] = epithelium(WALL, COL)
    parts = []
    for n in range(REPEATS):
        c = read(cohort, f"moved{n}")[0]
        c["epi"] = WALL.epi.to_numpy()  # same cells in the same order
        assert (c.cell_id.to_numpy() == WALL.cell_id.to_numpy()).all()
        parts.append(c[(c.dist > 0) & (c.dist <= PLAN["far_um"])])
    MOVED = pd.concat(parts, ignore_index=True)
    RATE = rates(WALL, COL)
    end = "_rna" if COL == "rna_type" else ""
    if not end:
        RATE.to_csv(OUT / cohort / "rates.tsv.gz", sep="\t", float_format="%.4g")
    with ProcessPoolExecutor(4) as ex:
        for kind, r, m, cells in ex.map(one, TYPES):
            r.to_csv(OUT / cohort / f"zones_{kind}{end}.tsv", sep="\t", index=False, float_format="%.5g")
            m.to_csv(OUT / cohort / f"zones_{kind}{end}_donors.tsv.gz", sep="\t", float_format="%.4g")
            h = r[(r.q < .05) & r.clean & (r.over_moved_p < .05)]
            print("==", kind, "cells", sum(cells.values()), "donors", m.shape[1], "genes", len(r), "q<0.05:", int((r.q < .05).sum()), "clean and over moved:", len(h), flush=True)
            print(h.head(25)[["gene", "donors", "mean", "positive", "p", "q", "moved_mean", "over_moved_p", "rate", "rate_other", "other"]].round(4).to_string(index=False), flush=True)
