"""Tests of H1 (CCL26) and H3 (contractile/matrix pericyte state) named in PLAN.md."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

from .atlas import OUT, genes, samples
from .strata import load

G = {g: i for i, g in enumerate(genes())}
SETS = {"contractile": ["ADRA2B", "ADRA2A", "RRAD", "NOTCH3", "KCNJ8", "ABCC9", "RGS5"], "matrix": ["COL4A1", "COL4A2", "EGFL6", "ECEL1", "LOXL2", "TDO2"]}
CONTRAST = {"L-NL": (["L"], ["NL", "NL_res"]), "Post-L": (["W12", "W8"], ["L"]), "Post-NL": (["W12", "W8"], ["NL", "NL_res"]),
            "PastL-Never": (["PastL", "NL_res"], ["Never"])}


def table(names, mask, meta=None, P=None, by="sid"):
    """Raw counts, total counts and cells per group for genes in `names`."""
    d = meta.loc[mask, [by, "cells", "counts"]].reset_index(drop=True)
    X = P[np.flatnonzero(mask)][:, [G[n] for n in names]].toarray()
    return pd.concat([d, pd.DataFrame(X, columns=names)], axis=1).groupby(by).sum()


def rate(t, n):
    """log2 CP10K with a half-count floor scaled to the depth of the group."""
    return np.log2(1e4 * (t[n] + .5) / (t.counts + 1))


def flip(z):
    """Exact two-sided sign-flip test on the mean."""
    z = np.asarray(z, float)
    s = np.array(list(product([1, -1], repeat=len(z))))
    return float((abs((s * z).mean(1)) >= abs(z.mean()) - 1e-12).mean())


def boot(z, n=10_000, seed=5306):
    z = np.asarray(z, float)
    return np.percentile(np.random.default_rng(seed).choice(z, (n, len(z))).mean(1), [2.5, 97.5])


def paired(v, s, con):
    a, b = CONTRAST[con]
    d = pd.DataFrame({"v": v, "donor": s.donor.reindex(v.index), "state": s.state.reindex(v.index)})
    x, y = (d[d.state.isin(q)].groupby("donor").v.mean() for q in (a, b))
    return (x - y).dropna()


def describe(z, **k):
    lo, hi = boot(z)
    loo = [np.delete(z.to_numpy(), i).mean() for i in range(len(z))]
    return k | dict(n=len(z), mean=z.mean(), lo=lo, hi=hi, pos=int((z > 0).sum()), p_flip=flip(z), loo_min=min(loo), loo_max=max(loo))


def main():
    m, P = load()
    S = samples()
    S = S[S.exclude == ""].set_index("sid")
    names = sorted({"CCL26"} | {g for v in SETS.values() for g in v})
    peri = (m.type == "Pericyte") & m.band.between(0, 3)
    rows, vals = [], []
    for coh, s in S.groupby("cohort"):
        t = table(names, (peri & m.sid.isin(s.index)).to_numpy(), m, P)
        t = t[t.cells >= 50]
        R = pd.DataFrame({n: rate(t, n) for n in names})
        for k, v in SETS.items():
            R[k] = R[v].sub(R[v].mean()).mean(axis=1)
        vals.append(R.join(t[["cells", "counts"]]).join(s[["donor", "disease", "state", "drug", "cohort"]]))
        for con in CONTRAST:
            for n in R:
                z = paired(R[n], s, con)
                dis = s.drop_duplicates("donor").set_index("donor").disease.reindex(z.index)
                subs = {"all": z, "AD": z[dis == "AD"], "PSO": z[dis == "PSO"], "no holds, no BK27": z.drop(["BK21", "BK22", "BK25", "BK27"], errors="ignore"),
                        "AD dupilumab": z[dis == "AD"].drop("BK27", errors="ignore")}
                for u, q in subs.items():
                    if len(q) >= 3:
                        rows.append(describe(q, cohort=coh, contrast=con, feature=n, subset=u))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "claims_pericyte.tsv", sep="\t", index=False, float_format="%.5g")
    pd.concat(vals).to_csv(OUT / "claims_pericyte_samples.tsv", sep="\t", float_format="%.5g")
    show = r[r.feature.isin(["CCL26", "ADRA2B", "ADRA2A", "contractile", "matrix", "COL4A1", "EGFL6"]) & r.subset.isin(["all", "AD dupilumab", "PSO", "no holds, no BK27"])]
    for f, g in show.groupby("feature"):
        print("\n==", f)
        print(g.drop(columns="feature").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
