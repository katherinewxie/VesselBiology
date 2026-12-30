"""The three claims as fixed tests.   python -m vessel_ensembles.claims atlas|ssc|scle [variant] [workers]

A  Two scales. Endothelial cells on different outlines, 20 to 60 um apart: interferon similarity exceeds a quarter of that on the same outline,
   and similarity of artery and vein genes stays below a quarter. p is the larger of the two one-sided tests.
B  Muscular veins. A program of 13 genes, CDH23 not among them, is higher in the endothelium of muscle-wrapped veins than in other veins of the same section and depth band,
   beyond the median of 200 random sets matched for rate.
C  CDH23 alone is higher in the endothelium of the same muscular veins.
T cells beside those veins are described only: their apparent scarcity vanished once counted as a share of cells that are not vascular.
All tests are one-sided exact sign flips over donors. Holm over three.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from vessel_biology.donor_stats import holm

from .av import CUT, ratio, reference
from .field import one as field_one
from .load import matrix, regions, table, table_size
from .muscular import BANDS
from .pairs import excess
from .private import CACHE, OUT, PROGRAMS, rates
from .summary import describe

SHARE = .25
PROGRAM = ["CYP1B1", "EPB41L3", "IL1R1", "LMO2", "GATA2", "CPXM2", "VEGFC", "ANXA3", "CELSR1", "EDN1", "ADGRG6", "CRTAC1", "KCNN4"]
DROP = ["BEC", "Pericyte", "SMC", "low", "LEC"]
VARIANTS = {"main": {}, "yield100": dict(least=100), "rna": dict(col="rna_type"), "wide": dict(wide=30), "deep": dict(depth=400), "outer": dict(inner=20)}
LEAST_OUTLINES, LEAST_DONORS = 1, 5


def one_sided(x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    s = np.array(list(product((1, -1), repeat=len(x)))) @ x
    return float((s >= x.sum() - 1e-9).mean())


def veins(job):
    """Endothelial counts and neighbors of matched muscular and bare veins of one region."""
    cohort, b, k, w, own, d, v = job
    c, o = table(cohort, b, k), table(cohort, b, k, "vessels")
    if c is None:
        return None
    col = v.get("col", "type")
    c = c[(c.unit != "") & (c.n >= 30) & c.donor.notna()].reset_index(drop=True)
    c["type"] = c[col].astype(str)
    e = c[(c.type == "BEC") & (c.dist <= 3) & (c.n >= v.get("least", 30))].reset_index(drop=True)
    if not len(e):
        return None
    x = matrix(b, e.row.to_numpy())
    y = x[:, own]
    llr = pd.Series(y @ w[own] - np.asarray(y.sum(1)).ravel() * np.log((d.art[own].sum() + 1e-9) / (d.ven[own].sum() + 1e-9))).groupby(e.unit).agg(["sum", "size"])
    u = o.drop_duplicates("unit").set_index("unit").join(llr, how="inner")
    m = c[c.type == "SMC"]
    wrap, near = (m[m.dist <= r].groupby("unit").size().reindex(u.index).fillna(0) for r in (10, 30))
    u["side"] = np.where(wrap >= 3, 1, np.where(near == 0, -1, 0))
    u = u[(u["size"] >= 3) & (u["sum"] <= -CUT) & (u.side != 0) & (u.width >= v.get("wide", 0)) & ~(u.depth < v.get("depth", 0))]
    u["s"] = f"{b}.{k}|" + u.sid.astype(str) + "|" + pd.cut(u.depth.fillna(1e6), BANDS, labels=False).astype(str)
    f = c[~c.type.isin(DROP) & (c.dist > v.get("inner", 0)) & (c.dist <= 60)]
    u["all"], u["T"] = f.groupby("unit").size().reindex(u.index).fillna(0), f[f.type == "T"].groupby("unit").size().reindex(u.index).fillna(0)
    i = e.unit.isin(u.index).to_numpy()
    return e.loc[i, ["unit", "donor", "n"]].join(u[["side", "s"]], on="unit"), x[i], u[["donor", "side", "s", "all", "T"]]


def sets_like(d):
    """200 random sets matched for endothelial rate, from genes that pass the same purity rule."""
    clean = d.BEC >= 2 * d[["SMC", "Pericyte"]].max(axis=1)
    free = d.BEC[clean & ~d.index.isin([*PROGRAM, "CDH23"])]
    rng = np.random.default_rng(23917)
    pool = [np.abs(np.log(free) - np.log(d.BEC[g])).nsmallest(30).index.to_numpy() for g in PROGRAM]
    return [[rng.choice(p) for p in pool] for _ in range(200)]


def score(U, I, idx):
    """Mean log rate ratio of the genes of a set, each weighted by the root of its information."""
    r = np.sqrt(np.maximum(I[idx], 0))
    return float((U[idx] / np.sqrt(np.maximum(I[idx], 1e-9)) * (I[idx] > 0)).sum() / r.sum()) if r.sum() > 0 else np.nan


def claim_b_c(ex, cohort, v):
    d, w, own = reference(ex)
    r = [z for z in ex.map(veins, [(cohort, *j, w, own, d, v) for j in sorted(regions(cohort), key=lambda j: -table_size(cohort, *j))]) if z is not None]
    from scipy import sparse
    q, x, u = pd.concat([z[0] for z in r], ignore_index=True), sparse.vstack([z[1] for z in r]).tocsr(), pd.concat([z[2] for z in r])
    sets, B, raw, CD, C, M = [d.index.get_indexer(s) for s in sets_like(d)], {}, {}, {}, {}, {}
    me = d.index.get_indexer(PROGRAM)
    for o, i in q.groupby("donor").indices.items():
        both = u[u.donor == o].groupby("s").side.agg(lambda z: (z > 0).sum() if (z < 0).any() else 0)
        M[o] = int(both.sum())
        if M[o] < LEAST_OUTLINES:
            continue
        U, I = ratio(x[i], q.n.to_numpy(float)[i], q.side.to_numpy()[i], pd.factorize(q.s.to_numpy()[i])[0])
        raw[o] = score(U, I, me)
        B[o] = raw[o] - float(np.nanmedian([score(U, I, s) for s in sets]))
        g = d.index.get_loc("CDH23")
        CD[o] = U[g] / I[g] if I[g] > 0 else np.nan
        h = u[u.donor == o]
        a, n = ((h[k] * (h.side > 0)).groupby(h.s).sum() for k in ("T", "all"))
        a0, n0 = ((h[k] * (h.side < 0)).groupby(h.s).sum() for k in ("T", "all"))
        N = (n + n0).clip(lower=1)
        C[o] = float(np.log2(((a * (n0 - a0) / N).sum() + .5) / ((a0 * (n - a) / N).sum() + .5)))  # Mantel-Haenszel odds ratio
    return B, raw, CD, C, M


def claim_a(ex, cohort, v):
    M, rate = {}, rates("atlas", ex).BEC
    for r in ex.map(field_one, [(cohort, *j, rate, {k: v[k] for k in ("least", "col", "depth") if k in v}) for j in sorted(regions(cohort), key=lambda j: -table_size(cohort, *j))]):
        for d, m in r.items():
            M[d] = M.get(d, 0) + m
    n, out = list(PROGRAMS), {}
    for d, m in M.items():
        same, diff = (1e4 * q for q in excess(m[:2]))  # 20 to 40 and 40 to 60 um
        i = lambda q, p: q[n.index(p)]
        identity = lambda q: (i(q, "arterial") + i(q, "venous")) / 2
        out[d] = dict(ifn=i(diff, "interferon") - SHARE * i(same, "interferon"), identity=SHARE * identity(same) - identity(diff), ifn_same=i(same, "interferon"), ifn_diff=i(diff, "interferon"), id_same=identity(same), id_diff=identity(diff))
    return pd.DataFrame(out).T


def main(cohort, variant, workers):
    v = VARIANTS[variant]
    with ProcessPoolExecutor(workers) as ex:
        A = claim_a(ex, cohort, v) if variant in ("main", "yield100", "rna", "deep") else None
        B, raw, CD, C, M = claim_b_c(ex, cohort, v)
    S, p = dict(cohort=cohort, variant=variant, matched_outlines=M), {}
    enough = lambda q: sum(np.isfinite(list(q))) >= LEAST_DONORS
    if A is not None:
        S["A"] = {k: describe(A[k]) for k in A}
        t = A.mean()
        S["A"]["between_share"] = dict(interferon=t.ifn_diff / t.ifn_same, identity=t.id_diff / t.id_same)
        p["A"] = max(one_sided(A.ifn), one_sided(A.identity)) if enough(A.ifn) else np.nan
    S["B"], S["B_raw"], S["C"], S["t_cell_share"] = (describe(q) for q in (B, raw, CD, C))
    p["B"] = one_sided(B.values()) if enough(B.values()) else np.nan
    p["C"] = one_sided(CD.values()) if enough(CD.values()) else np.nan
    k = list(p)
    adj = holm([1 if np.isnan(p[z]) else p[z] for z in k])
    S["p"], S["holm"] = p, dict(zip(k, map(float, adj)))
    (OUT / cohort).mkdir(parents=True, exist_ok=True)
    (OUT / cohort / f"claims_{variant}.json").write_text(json.dumps(S, indent=1))
    f = lambda q: f"{q['mean']:+.2f} ({q['lo']:+.2f},{q['hi']:+.2f}) {q['positive']}/{q['donors']}" if "mean" in q else str(q)
    print(cohort, variant, "| p", {a: f"{b:.2g}" for a, b in p.items()}, "| Holm", {a: f"{b:.2g}" for a, b in S["holm"].items()})
    if A is not None:
        print("  A interferon", f(S["A"]["ifn"]), "identity", f(S["A"]["identity"]), "shares", {a: round(b, 2) for a, b in S["A"]["between_share"].items()})
    print("  B", f(S["B"]), "raw", f(S["B_raw"]), "| C CDH23", f(S["C"]), "| T share", f(S["t_cell_share"]), "| outlines", sum(M.values()), flush=True)
    return S


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "main", int(sys.argv[3]) if len(sys.argv) > 3 else 6)
