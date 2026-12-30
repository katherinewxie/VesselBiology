"""How far does each endothelial program reach, along and between vessels?   python -m vessel_ensembles.field atlas|ssc|scle [workers] [variant]

Similarity of endothelial cells on different outlines by distance (20 to 320 um), and on the same outline where possible. Subtype is not in the stratum, so that identity is visible.
between share = similarity of cells on different outlines 20 to 60 um apart, relative to cells on the same outline at the same distance."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .load import genes, matrix, regions, table_size
from .pairs import pairs, residual, strata, sums
from .private import CACHE, OUT, PROGRAMS, VARIANTS, cells, mix, rates
from .summary import describe

STEPS = np.array([20, 40, 60, 80, 120, 160, 240, 320])


def one(job):
    cohort, b, k, rate, v = job
    c = cells(cohort, b, k, v)
    if c is None:
        return {}
    c = c[c.kind == "BEC"].reset_index(drop=True)
    x, out, M = matrix(b, c.row.to_numpy()), {}, mix(rate, list(PROGRAMS.values()))
    use = np.flatnonzero(M.any(1))
    for d, i in c.groupby("donor").indices.items():
        if len(i) < 50:
            continue
        g = c.iloc[i]
        s, n = strata(g), g.n.to_numpy(float)
        a, _, ok = residual(x[i][:, use], n, s)
        p, e = a @ M[use], np.repeat((n * ok)[:, None], M.shape[1], 1)
        W = pairs(g[["x", "y"]].to_numpy(), pd.factorize(g.unit)[0], s, edges=STEPS)
        out[d] = sums(W, p, e)
    return out


def main(cohort, workers, variant="main"):
    M = {}
    with ProcessPoolExecutor(workers) as ex:
        rate = rates("atlas", ex).BEC
        for r in ex.map(one, [(cohort, *j, rate, VARIANTS[variant]) for j in sorted(regions(cohort), key=lambda j: -table_size(cohort, *j))]):
            for d, m in r.items():
                M[d] = M.get(d, 0) + m
    with np.errstate(all="ignore"):
        v = {d: 1e4 * m[:, :, 0] / m[:, :, 1] for d, m in M.items()}
    S = {}
    print(cohort, variant)
    for j, n in enumerate(PROGRAMS):
        S[n] = {c: [describe({d: q[b, k, j] for d, q in v.items() if np.isfinite(q[b, k, j])}) for b in range(len(STEPS) - 1)] for k, c in enumerate(("same", "different"))}
        print(f"{n:15s}", *(c + " " + " ".join(f"{h.get('mean', np.nan):6.2f}[{h.get('positive', 0)}]" for h in S[n][c]) for c in ("same", "different")), sep=" | ", flush=True)
    (OUT / cohort / ("field.json" if variant == "main" else f"field_{variant}.json")).write_text(json.dumps(dict(steps=STEPS.tolist(), programs=S), indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6, *sys.argv[3:4])
