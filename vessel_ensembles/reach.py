"""Is the endothelium of a vessel active when the immune cells sit farther away?   python -m vessel_ensembles.reach atlas|ssc|scle [workers]

Only endothelial cells with NO source cell within R um. Exposed: three or more source cells in the ring R to R + 30 um. Unexposed: none in that ring.
Rate ratio of a program (every gene divided by its square root rate) inside section, depth band and endothelial subtype. R = 0 allows contact, R >= 30 excludes shared RNA."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .load import matrix, regions, table, table_size
from .pairs import strata
from .private import CACHE, OUT, PROGRAMS, mix, random_sets, rates
from .summary import describe

RINGS, SOURCES, SHOW = [0, 30, 60, 90, 120, 150], ["Immune", "T", "Mac", "DC"], ["adhesion", "interferon", "arterial", "venous"]


def one(job):
    cohort, b, k, rate, sets = job
    c = table(cohort, b, k)
    if c is None:
        return {}
    c = c[(c.n >= 30) & c.donor.notna()].reset_index(drop=True)
    e = c[(c.type == "BEC") & (c.unit != "") & (c.dist <= 3)].copy()
    e["ann"] = e.ann.fillna("").astype(str)
    x, M, out = matrix(b, e.row.to_numpy()), mix(rate, sets), {}
    y, n, s, xy = np.asarray(x @ M), e.n.to_numpy(float), strata(e, ["ann"]), e[["x", "y"]].to_numpy()
    for src in SOURCES:
        t = c[c.type.isin(["T", "Mac", "DC", "Mast", "Plasma", "ILC", "B", "NK"]) if src == "Immune" else c.type == src][["x", "y"]].to_numpy()
        if not len(t):
            continue
        tree = cKDTree(t)
        near = np.stack([tree.query_ball_point(xy, r, return_length=True) for r in (*RINGS[1:], RINGS[-1] + 30)], 1)
        for j, r in enumerate(RINGS):
            within = near[:, j - 1] if j else np.zeros(len(e), int)
            ring = near[:, j] - within
            use = (within == 0) & ((ring >= 3) | (ring == 0))
            on = ring >= 3
            for d, i in e.reset_index(drop=True).groupby("donor").indices.items():
                i = i[use[i]]
                if not len(i):
                    continue
                k_, g = s[i].max() + 1, on[i]
                f = lambda v: np.bincount(s[i], v, k_)
                n1, n0 = f(n[i] * g), f(n[i] * ~g)
                w = n1 * n0 / np.maximum(n1 + n0, 1)  # Mantel-Haenszel weight on transcripts
                S1 = np.stack([f(y[i, q] * g) for q in range(y.shape[1])], 1)
                S0 = np.stack([f(y[i, q] * ~g) for q in range(y.shape[1])], 1)
                with np.errstate(all="ignore"):
                    a = np.nansum(S1 * (n0 / (n1 + n0))[:, None], 0)
                    z = np.nansum(S0 * (n1 / (n1 + n0))[:, None], 0)
                ok = w > 0
                out[(d, src, r)] = np.array([a, z, np.r_[g[ok[s[i]]].sum(), (~g[ok[s[i]]]).sum(), np.zeros(len(a) - 2)]])
    return out


def main(cohort, workers):
    P = {}
    with ProcessPoolExecutor(workers) as ex:
        rate = rates("atlas", ex).BEC
        rnd = {n: random_sets(rate, PROGRAMS[n])[:40] for n in ("adhesion", "interferon")}
        sets = [PROGRAMS[n] for n in SHOW] + rnd["adhesion"] + rnd["interferon"]
        for r in ex.map(one, [(cohort, *j, rate, sets) for j in sorted(regions(cohort), key=lambda j: -table_size(cohort, *j))]):
            for k, v in r.items():
                P[k] = P.get(k, 0) + v
    S = {}
    for src in SOURCES:
        for r in RINGS:
            h = {d: v for (d, q, z), v in P.items() if q == src and z == r and v[2, 0] >= 20 and v[2, 1] >= 20}
            lr = {d: np.log2(np.maximum(v[0], 1e-9) / np.maximum(v[1], 1e-9)) for d, v in h.items()}
            row = {n: describe({d: v[j] for d, v in lr.items()}) for j, n in enumerate(SHOW)}
            for j, n in enumerate(("adhesion", "interferon")):
                a = len(SHOW) + 40 * j
                row[n + "_random"] = describe({d: float(np.median(v[a:a + 40])) for d, v in lr.items()})
                row[n + "_over"] = describe({d: float(v[SHOW.index(n)] - np.median(v[a:a + 40])) for d, v in lr.items()})
            S[f"{src} {r}"] = row | dict(exposed=int(sum(v[2, 0] for v in h.values())), unexposed=int(sum(v[2, 1] for v in h.values())))
            f = lambda q: f"{q['mean']:+.2f} ({q['lo']:+.2f},{q['hi']:+.2f}) {q['positive']}/{q['donors']} p={q['p']:.1g}" if "mean" in q else "-"
            print(f"{src:6s} none within {r:3d}, >=3 in next 30 | cells {S[f'{src} {r}']['exposed']:6d}/{S[f'{src} {r}']['unexposed']:6d} |", " | ".join(f"{n} {f(row[n])}" for n in ("adhesion_over", "interferon_over", "venous")), flush=True)
    (OUT / cohort / "reach.json").write_text(json.dumps(S, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
