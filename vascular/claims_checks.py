"""Remaining PLAN.md checks for H1 and H3: depth matching, T cell spill, CCL26 source and relation to IL13."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .atlas import OUT, samples
from .claims import CONTRAST, SETS, G, describe
from .strata import load

NAMES = sorted({"CCL26", "IL13", "IL4R"} | {g for v in SETS.values() for g in v})


def matched(t, a, b, n):
    """Log2 rate ratio of sample groups a and b, Mantel-Haenszel over depth bands present in both."""
    x, y = (t[t.sid.isin(q)].groupby("band")[["counts", n]].sum() for q in (a, b))
    k = x.index.intersection(y.index)
    k = [i for i in k if x.counts[i] > 0 and y.counts[i] > 0]
    if not k:
        return np.nan
    x, y = x.loc[k], y.loc[k]
    T = x.counts + y.counts
    w1, w0, e = y.counts / T, x.counts / T, .5 * (x.counts * y.counts / T).sum() / T.sum()
    return np.log2(((x[n] * w1).sum() + e) / ((y[n] * w0).sum() + e))


def main():
    m, P = load()
    s = samples()
    s = s[(s.cohort == "primary") & (s.exclude == "")].set_index("sid")
    k = m.sid.isin(s.index).to_numpy()
    d = m[k].reset_index(drop=True)
    d[NAMES] = P[np.flatnonzero(k)][:, [G[n] for n in NAMES]].toarray()
    p = d[(d.type == "Pericyte") & d.band.between(0, 3)]
    dis = s.drop_duplicates("donor").set_index("donor").disease
    rows = []
    for cells, q in (("all pericytes", p), ("pericytes >15 um from any T", p[p.away])):
        q = q[q.groupby("sid").cells.transform("sum") >= 50]
        have = s.loc[s.index.isin(q.sid)]
        for con, (a, b) in CONTRAST.items():
            z = {n: {} for n in NAMES}
            for dn, g in have.groupby("donor"):
                i, j = g.index[g.state.isin(a)], g.index[g.state.isin(b)]
                if len(i) and len(j):
                    for n in NAMES:
                        z[n][dn] = matched(q, i, j, n)
            z = pd.DataFrame(z)
            for f, v in SETS.items():
                z[f] = z[v].mean(axis=1)
            z["contractile without ADRA2B"] = z[[g for g in SETS["contractile"] if g != "ADRA2B"]].mean(axis=1)
            for n in z:
                v = z[n].dropna()
                for sub, u in (("all", v), ("AD dupilumab", v[(dis[v.index] == "AD") & (v.index != "BK27")]), ("PSO", v[dis[v.index] == "PSO"])):
                    if len(u) >= 3:
                        rows.append(describe(u, cells=cells, contrast=con, feature=n, subset=sub))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "claims_pericyte_matched.tsv", sep="\t", index=False, float_format="%.5g")
    print(r[r.feature.isin(["CCL26", "ADRA2B", "ADRA2A", "contractile", "contractile without ADRA2B", "matrix"]) & (r.contrast != "PastL-Never")].round(3).to_string(index=False))
    # Source of dermal CCL26 by annotated type: share of transcripts, and rate relative to abundance.
    src = d.groupby("type")[["counts", "CCL26", "ADRA2B"]].sum()
    src["CCL26_share"], src["ADRA2B_share"] = src.CCL26 / src.CCL26.sum(), src.ADRA2B / src.ADRA2B.sum()
    src["CCL26_cp10k"] = 1e4 * src.CCL26 / src.counts
    src.sort_values("CCL26", ascending=False).to_csv(OUT / "claims_sources.tsv", sep="\t", float_format="%.5g")
    print(src.sort_values("CCL26", ascending=False).head(6).round(3).to_string())
    # IL13 in dermal T cells against pericyte CCL26, one value per donor and state.
    t = d[(d.type == "T") & d.band.between(0, 3)].groupby("sid")[["cells", "counts", "IL13"]].sum()
    c = p.groupby("sid")[["cells", "counts", "CCL26"]].sum()
    ok = t.index[t.cells >= 50].intersection(c.index[c.cells >= 50])
    v = pd.DataFrame({"IL13 in T": np.log2(1e4 * (t.IL13[ok] + .5) / t.counts[ok]), "CCL26 in pericytes": np.log2(1e4 * (c.CCL26[ok] + .5) / c.counts[ok])}).join(s[["donor", "disease", "state"]])
    v.to_csv(OUT / "claims_il13.tsv", sep="\t", float_format="%.5g")
    for lab, u in (("all", v), ("untreated AD L/NL", v[(v.disease == "AD") & v.state.isin(["L", "NL"])]), ("dupilumab W12", v[(v.state == "W12") & (v.donor != "BK27")]), ("PSO", v[v.disease == "PSO"])):
        u = u.groupby(["donor", "state"]).mean(numeric_only=True)
        rho = stats.spearmanr(u.iloc[:, 0], u.iloc[:, 1])
        print(f"IL13~CCL26 {lab}: samples {len(u)}, donors {u.index.get_level_values(0).nunique()}, rho {rho.statistic:.2f}, median IL13 {u.iloc[:,0].median():.2f}, median CCL26 {u.iloc[:,1].median():.2f}")


if __name__ == "__main__":
    main()
