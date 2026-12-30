"""Donor-paired pseudobulk for vascular cells: disease contrasts and cuffed versus uncuffed vessels.

Spill guard: a gene is called for a target type only if its atlas mean in that type is at least
OWN times the abundance-weighted mean of the cells found within 15 um of it (own vs. ambient source).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .atlas import CACHE, OUT, genes, matrix, samples
from .markers import table
from .screen import CON
from .vessels import OUTDIR

TARGET = {"BEC": ["BEC"], "Venule": ["VE3_Ven", "VE3_Ven_APLN+"], "Capillary": ["VE4_Cap"], "Arteriole": ["VE1_Art"],
          "Pericyte1": ["Pericyte1"], "Pericyte": ["Pericyte"], "F3": ["F3"], "F2": ["F2"], "F1": ["F1"], "Mac": ["Mac"], "T": ["T"],
          "DC": ["DC"]}


def assign():
    """Cells in the 0-400 um dermis with the T cell load of their vessel unit."""
    o = pd.read_parquet(OUTDIR / "cells.parquet")
    v = pd.read_parquet(OUTDIR / "units.parquet", columns=["sid", "vessel", "n", "T_10", "T_25", "coverage", "Mac_25", "DC_25"])
    return o.merge(v, on=["sid", "vessel"], how="left")


def bulk(idx, group):
    """Sum counts of cells idx by integer group."""
    k = np.argsort(idx)
    m = matrix(np.asarray(idx)[k])
    g = np.asarray(group)[k]
    import scipy.sparse as sp

    n = g.max() + 1
    return np.asarray((sp.csr_matrix((np.ones(len(g)), (g, np.arange(len(g)))), shape=(n, len(g))) @ m).todense())


def lcpm(x):
    return np.log2(1e4 * (x + .5) / (x.sum(1, keepdims=True) + 1))


def moderated(z):
    """Paired donor differences with variance shrunk toward the median across genes (prior df 4)."""
    n = z.shape[0]
    m, s2 = z.mean(0), z.var(0, ddof=1)
    s = (4 * np.median(s2[s2 > 0]) + (n - 1) * s2) / (4 + n - 1)
    t = m / np.sqrt(s / n)
    return m, t, 2 * stats.t.sf(abs(t), n - 1 + 4)


def expressed(x, cut=.3):
    return (1e4 * x.sum(0) / x.sum()) > cut


def ambient(target):
    g, cp = table()
    own = cp[target].median(0).to_numpy()
    oth = np.max([cp[k].median(0).to_numpy() for k in cp if k != target], 0)
    return own / oth


def disease(a, name, lo=0, hi=400, cohort="primary", min_cells=30):
    s = samples()
    s = s[(s.cohort == cohort) & (s.exclude == "")].set_index("sid")
    c = a[a.sid.isin(s.index) & (a.depth > lo) & (a.depth <= hi) & ~a.epi & ~a.adn & (a.type.isin(TARGET[name]) | a.ann.isin(TARGET[name]))]
    n = c.groupby("sid").size()
    c = c[c.sid.isin(n.index[n >= min_cells])]
    code, sid = pd.factorize(c.sid, sort=True)
    X = lcpm(x := bulk(c.row.to_numpy(), code))
    ok = expressed(x)
    d, st = s.donor.loc[sid].to_numpy(), s.state.loc[sid].to_numpy()
    out = []
    for k, (p, q) in CON.items():
        z, ds = [], []
        for u in np.unique(d):
            i, j = (d == u) & np.isin(st, p), (d == u) & np.isin(st, q)
            if i.any() and j.any():
                z.append(X[i].mean(0) - X[j].mean(0))
                ds.append(u)
        if len(z) < 5:
            continue
        z = np.array(z)
        m, t, pv = moderated(z)
        r = pd.DataFrame({"target": name, "contrast": k, "gene": genes(), "n": len(z), "lfc": m, "t": t, "p": pv,
                          "pos": (z > 0).sum(0), "cp10k": (1e4 * x.sum(0) / x.sum())})[ok]
        r["q"] = stats.false_discovery_control(r.p)
        out.append(r)
    if not out:
        print("insufficient donors:", name, cohort, flush=True)
        return pd.DataFrame(columns=["target", "contrast", "gene"])
    return pd.concat(out)


def cuff(a, name, states=None, lo=0, hi=400, cohort="primary", hot=lambda c: c.T_10 / c.n >= 1, cold=lambda c: c.T_10 == 0, min_cells=20):
    """Within-section contrast of cells on heavily cuffed units against uncuffed units (>=2 EC)."""
    s = samples()
    s = s[(s.cohort == cohort) & (s.exclude == "")].set_index("sid")
    if states:
        s = s[s.state.isin(states)]
    c = a[a.sid.isin(s.index) & (a.depth > lo) & (a.depth <= hi) & ~a.epi & ~a.adn & (a.n >= 2) & (a.dwall <= 15)
          & (a.type.isin(TARGET[name]) | a.ann.isin(TARGET[name]))]
    h = np.where(hot(c), 1, np.where(cold(c), 0, -1))
    c, h = c[h >= 0], h[h >= 0]
    k = pd.DataFrame({"sid": c.sid.to_numpy(), "h": h}).groupby(["sid", "h"]).size().unstack(fill_value=0)
    keep = k.index[(k.reindex(columns=[0, 1], fill_value=0) >= min_cells).all(axis=1)]
    m = c.sid.isin(keep).to_numpy()
    c, h = c[m], h[m]
    code, sid = pd.factorize(c.sid, sort=True)
    x = bulk(c.row.to_numpy(), code * 2 + h)
    X = lcpm(x)
    z = pd.DataFrame(X[1::2] - X[::2], columns=genes()).groupby(s.donor.loc[sid].to_numpy()).mean()
    q = z.to_numpy()
    m, t, pv = moderated(q)
    r = pd.DataFrame({"target": name, "contrast": "cuffed-uncuffed " + ("|".join(states) if states else "all"), "gene": genes(),
                      "n": len(q), "lfc": m, "t": t, "p": pv, "pos": (q > 0).sum(0), "cp10k": 1e4 * x.sum(0) / x.sum()})[expressed(x)]
    r["q"] = stats.false_discovery_control(r.p)
    return r


def run(j):
    a = assign()
    if j[0] == "d":
        return disease(a, j[1])
    return cuff(a, j[1], j[2])


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    jobs = [("d", k) for k in TARGET] + [("c", k, st) for k in ("Venule", "Pericyte1", "F1") for st in (
        None, ["L"], ["NL", "NL_res", "Never", "PastL"], ["W12", "W8"])]
    with ProcessPoolExecutor(10) as ex:
        r = pd.concat(list(ex.map(run, jobs)))
    amb = {}
    for t in r.target.unique():
        base = {"Venule": "BEC", "Capillary": "BEC", "Arteriole": "BEC", "Pericyte1": "Pericyte"}.get(t, t)
        amb[t] = dict(zip(genes(), ambient(base)))
    r["own_vs_max_other"] = [amb[t][g] for t, g in zip(r.target, r.gene)]
    r.to_csv(OUT / "expression.tsv.gz", sep="\t", index=False, float_format="%.4g")
    for (t, k), g in r.groupby(["target", "contrast"], sort=False):
        g = g[g.own_vs_max_other >= .4]
        u, w = g[g.lfc > 0].nsmallest(28, "p"), g[g.lfc < 0].nsmallest(28, "p")
        f = lambda h: " ".join(f"{a}{'*' if q < .05 else ''}({b:.1f},{c}/{n})" for a, b, c, n, q in zip(h.gene, h.lfc, h.pos, h.n, h.q))
        print(f"\n## {t} | {k} | n={g.n.iloc[0]} q<.05: {(g.q < .05).sum()}\n UP {f(u)}\n DN {f(w)}")
