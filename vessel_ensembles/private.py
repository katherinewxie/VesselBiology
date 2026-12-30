"""Private similarity of vessels, gene by gene and for programs (E1, E2), and of a vessel with its surroundings (E3).

python -m vessel_ensembles.private atlas|ssc|scle [variant] [workers]

Per region and donor: runs/cache/vessel_ensembles/<cohort>/<variant>/<region>.npz with bin x (same, different) x (sum, expected) x column sums.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .load import genes, matrix, regions, table, table_size
from .pairs import EDGES, pairs, residual, strata, sums
from vessel_biology.inputs import ROOT

CACHE, OUT = ROOT / "runs/cache/vessel_ensembles", ROOT / "outputs/vessel_ensembles"
PROGRAMS = {
    "adhesion": ["SELE", "SELP", "VCAM1", "ICAM1"],
    "interferon": ["CXCL9", "CXCL10", "CXCL11", "GBP1", "GBP5", "STAT1", "IRF1", "IDO1", "MX1", "IFIT1", "IFIT3", "IFI44L", "OAS1"],
    "arterial": ["GJA5", "HEY1", "SOX17", "EFNB2", "DLL4", "NOTCH4", "CXCL12"],
    "venous": ["SELP", "CCL14", "PLVAP", "EPHB4"],
    "stromal_immune": ["CCL19", "CXCL9", "CXCL10", "CXCL11", "VCAM1", "IL33", "STAT1", "GBP1"]}
PROGRAMS["activation"] = PROGRAMS["adhesion"] + PROGRAMS["interferon"]
FIB, SEED, DRAWS = ["F1", "F2", "F2/3", "F3", "Fib_other"], 23917, 200
NEIGHBORS = {"Fib": FIB, "Pericyte": ["Pericyte"], "Mac": ["Mac"], "T": ["T"]}
#            minimum transcripts, minimum epidermis distance, minimum pair distance, label column, outlines, subtype in stratum
VARIANTS = {"main": {}, "any_subtype": dict(subtype=False), "apart30": dict(near=30), "yield100": dict(least=100), "deep": dict(depth=150),
            "centers": dict(outlines="centers"), "rna": dict(col="rna_type")}


def cells(cohort, b, k, v):
    """Endothelial cells on an outline, and neighbors within 60 um outside one, of one region."""
    c = table(cohort, b, k, outlines=v.get("outlines"))
    if c is None:
        return None
    col = v.get("col", "type")
    c = c[(c.unit != "") & (c.n >= v.get("least", 30)) & c.donor.notna()]
    if v.get("depth"):
        c = c[~(c.epidermis < v["depth"])]
    c = c.assign(kind=c[col].astype(str), ann=c.ann.fillna("").astype(str) if col == "type" else "")
    c["kind"] = c.kind.where(~c.kind.isin(FIB), "Fib")
    on = (c.kind == "BEC") & (c.dist <= 3)
    return c[on | (c.kind.isin(NEIGHBORS) & (c.dist > 0) & (c.dist <= 60))].reset_index(drop=True)


def tally(job):
    cohort, b, k = job
    c = cells(cohort, b, k, {})
    x = matrix(b, c.row.to_numpy())
    return {q: np.asarray(x[(c.kind == q).to_numpy()].sum(0), np.float64).ravel() for q in ["BEC", *NEIGHBORS]}


def rates(cohort, ex):
    """Rate per transcript of every gene in each cell type, pooled. Used to scale programs and to match random sets."""
    p = CACHE / cohort / "rates.parquet"
    if not p.exists():
        r = list(ex.map(tally, [(cohort, *j) for j in regions(cohort)]))
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({q: (s := sum(t[q] for t in r)) / s.sum() for q in r[0]}, index=genes()).to_parquet(p)
    return pd.read_parquet(p)


def random_sets(rate, genes):
    """200 sets with one gene per program gene, drawn from the 50 closest in rate that are in no program."""
    used = {g for q in PROGRAMS.values() for g in q}
    free = rate[~rate.index.isin(used) & (rate > 0)]
    rng = np.random.default_rng(SEED)
    pool = [np.abs(np.log(free) - np.log(max(rate[g], 1e-9))).nsmallest(50).index.to_numpy() for g in genes]
    return [[rng.choice(q) for q in pool] for _ in range(DRAWS)]


def mix(rate, sets):
    """Gene by set matrix that turns residuals into program scores."""
    m = np.zeros((len(rate), len(sets)))
    for k, s in enumerate(sets):
        i = rate.index.get_indexer(s)
        np.add.at(m[:, k], i, 1 / np.sqrt(np.maximum(rate.to_numpy()[i], 1e-6)) / len(s))
    return m


def one(job):
    cohort, b, k, v, R, sets, dst = job
    c = cells(cohort, b, k, v)
    if c is None or not len(c):
        return None
    x = matrix(b, np.arange(int(c.row.max()) + 1)).tocsr()
    out, near = {}, v.get("near", 20)
    edges = EDGES[EDGES >= near]
    M = {k: mix(R[k], q) for k, q in sets.items()}
    for d, g in c.groupby("donor"):
        q = {}
        for k in ("BEC", *NEIGHBORS):
            h = g[g.kind == k]
            if len(h) < 50:
                continue
            extra = ["ann"] if k == "BEC" and v.get("subtype", True) else ["shell"] if k != "BEC" else []
            s = strata(h.assign(shell=pd.cut(h.dist, [-1e9, 0, 15, 30, 60], labels=False)), extra)
            n = h.n.to_numpy(float)
            a, e, ok = residual(x[h.row.to_numpy()].astype(np.float32), n, s)
            q[k] = dict(h=h, s=s, a=a, e=e, p=a @ M[k], n=np.repeat((n * ok)[:, None], M[k].shape[1], 1), xy=h[["x", "y"]].to_numpy(), u=pd.factorize(h.unit)[0])
        if "BEC" not in q:
            continue
        b = q["BEC"]
        W = pairs(b["xy"], b["u"], b["s"], edges=edges)
        full = v in (VARIANTS["main"], VARIANTS["any_subtype"])  # the other variants need programs only
        out[f"{d}|BEC|sets"] = sums(W, b["p"], b["n"])
        if full:
            out[f"{d}|BEC|genes"] = sums(W, b["a"], b["e"])
        act = len(PROGRAMS)
        for k in NEIGHBORS:
            if k not in q:
                continue
            t = q[k]
            base = strata(pd.concat([b["h"], t["h"]]))
            unit = pd.factorize(pd.concat([b["h"].unit, t["h"].unit]))[0]
            m = len(b["h"])
            W = pairs(b["xy"], unit[:m], base[:m], t["xy"], unit[m:], base[m:], edges=edges)
            i = list(PROGRAMS).index("activation")
            z, nz = b["p"][:, i:i + 1], b["n"][:, i:i + 1]
            out[f"{d}|BEC-{k}|sets"] = sums(W, z, nz, t["p"], t["n"])
            if full:
                out[f"{d}|BEC-{k}|genes"] = sums(W, z, nz, t["a"], t["e"])
            out[f"{d}|BEC-{k}|own"] = sums(W, b["p"][:, :act], b["n"][:, :act], t["p"][:, :act], t["n"][:, :act])
    np.savez_compressed(dst, **{k: q.astype(np.float32) for k, q in out.items()})
    return c.kind.value_counts().to_dict()


def run(cohort, variant, workers):
    v, dst = VARIANTS[variant], CACHE / cohort / variant
    dst.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        R = rates(cohort, ex)
        sets = {k: [*PROGRAMS.values(), *(s for n in ("adhesion", "interferon", "stromal_immune") for s in random_sets(R[k], PROGRAMS[n]))] for k in R}
        size = lambda j: -table_size(cohort, *j)
        todo = [(cohort, b, k, v, R, sets, dst / f"{b}.{k}.npz") for b, k in sorted(regions(cohort), key=size) if not (dst / f"{b}.{k}.npz").exists()]
        n = [r for r in ex.map(one, todo) if r]
    print(cohort, variant, len(n), "regions", pd.DataFrame(n).sum().astype(int).to_dict(), flush=True)
    names = dict(sets=[*PROGRAMS, *(f"{n}~{k}" for n in ("adhesion", "interferon", "stromal_immune") for k in range(DRAWS))], genes=list(R.index))
    (CACHE / cohort / "names.json").write_text(json.dumps(names))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "main", int(sys.argv[3]) if len(sys.argv) > 3 else 12)
