"""Donor-level results of private.py.   python -m vessel_ensembles.summary atlas|ssc|scle variant [variant ...]

private_<variant>.json   E1, E2, E3, positive control, program by program
genes_<variant>_<class>.tsv   screen: every gene in endothelial cells (BEC) and in each neighbor against vessel activation
"""
import json
import sys

import numpy as np
import pandas as pd

from vessel_biology.donor_stats import interval, sign_flip

from .pairs import excess
from .private import CACHE, DRAWS, NEIGHBORS, OUT, PROGRAMS


def collect(cohort, variant):
    """{class: {donor: summed array}}, regions of a donor pooled."""
    out = {}
    for p in sorted((CACHE / cohort / variant).glob("*.npz")):
        with np.load(p) as z:
            for k in z.files:
                d, cls = k.split("|", 1)
                q = out.setdefault(cls, {})
                q[d] = q.get(d, 0) + z[k].astype(np.float64)
    return out


def flips(m):
    """Exact two-sided sign-flip p of every row. A missing donor counts as zero, which leaves p unchanged."""
    m = np.nan_to_num(np.asarray(m, np.float32))
    n = m.shape[1]
    half = ((np.arange(2 ** (n - 1))[:, None] >> np.arange(n)) & 1).astype(np.float32) * 2 - 1  # the other half mirrors it
    out = []
    for a in np.array_split(m, max(1, len(m) // 400)):
        z = np.abs(half @ a.T)
        t = np.abs(a.sum(1))
        out.append((z >= t - 1e-5 * np.maximum(np.abs(a).sum(1), 1e-30)).mean(0))
    return np.concatenate(out)


def describe(x):
    x = pd.Series(x, dtype=float).dropna()
    if len(x) < 3:
        return dict(donors=len(x))
    m, lo, hi = interval(x)
    drop = [x.drop(i).mean() for i in x.index]
    return dict(donors=len(x), mean=m, lo=lo, hi=hi, positive=int((x > 0).sum()), p=sign_flip(x), omit_one=[min(drop), max(drop)], by_donor={k: float(v) for k, v in x.items()})


def programs(q, names):
    """Per donor: same, different and private similarity of every set, and private minus the median of its random sets."""
    r = {}
    for d, s in q.items():
        same, diff = (1e4 * k for k in excess(s))
        r[d] = pd.DataFrame(dict(same=same, diff=diff, private=same - diff), index=names)
    return r


def screen(q, genes, least):
    """Private similarity of each gene. Donors need `least` expected pair counts, so that rare genes do not enter with noise."""
    v = {}
    for d, s in q.items():
        same, diff = excess(s)
        enough = np.minimum(s[:, 0, 1], s[:, 1, 1]).sum(0) >= least
        v[d] = np.where(enough, same - diff, np.nan)
    m = pd.DataFrame(v, index=genes)
    m = m[m.notna().sum(1) >= max(5, int(np.ceil(.6 * m.shape[1])))]
    t = pd.DataFrame(dict(donors=m.notna().sum(1), median=m.median(1), mean=m.mean(1), positive=(m > 0).sum(1), p=flips(m)))
    o = t.p.rank(method="first").to_numpy()
    q_ = (t.p * len(t) / o).to_numpy()
    r = np.argsort(o)[::-1]
    t.loc[t.index[r], "q"] = np.minimum(np.minimum.accumulate(q_[r]), 1)
    return t.sort_values(["p", "median"], ascending=[True, False]), m


def main(cohort, variant):
    names = json.loads((CACHE / cohort / "names.json").read_text())
    Q, s = collect(cohort, variant), {}
    dst = OUT / cohort
    dst.mkdir(parents=True, exist_ok=True)
    P = programs(Q["BEC|sets"], names["sets"])
    get = lambda T, n, col="private": pd.Series({d: t.at[n, col] for d, t in T.items()})
    rand = lambda T, n: pd.Series({d: t.private[[f"{n}~{k}" for k in range(DRAWS)]].median() for d, t in T.items()})
    for n in PROGRAMS:
        s[n] = {c: describe(get(P, n, c)) for c in ("same", "diff", "private")}
        if f"{n}~0" in names["sets"]:
            s[n]["random"], s[n]["over_random"] = describe(rand(P, n)), describe(get(P, n) - rand(P, n))
    for k in NEIGHBORS:
        T = programs(Q[f"BEC-{k}|sets"], names["sets"])
        for n in ("stromal_immune", "adhesion", "interferon"):
            s[f"activation x {k} {n}"] = dict(same=describe(get(T, n, "same")), diff=describe(get(T, n, "diff")), private=describe(get(T, n)), over_random=describe(get(T, n) - rand(T, n)))
    (dst / f"private_{variant}.json").write_text(json.dumps(s, indent=1))
    show = pd.DataFrame({k: {c: (f"{q['mean']:+.3f} ({q['lo']:+.3f},{q['hi']:+.3f}) {q['positive']}/{q['donors']} p={q['p']:.2g}" if "mean" in q else "-") for c, q in v.items()} for k, v in s.items()}).T
    print("==", cohort, variant); print(show.to_string(), flush=True)
    for cls in ("BEC|genes", *(f"BEC-{k}|genes" for k in NEIGHBORS)):
        if cls not in Q:
            continue
        t, m = screen(Q[cls], names["genes"], 5 if cls == "BEC|genes" else 20)
        f = cls.split("|")[0]
        t.to_csv(dst / f"genes_{variant}_{f}.tsv", sep="\t", index_label="gene", float_format="%.5g")
        m.to_csv(CACHE / cohort / f"genes_{variant}_{f}_donors.tsv.gz", sep="\t", index_label="gene", float_format="%.5g")
        print(f, "genes", len(t), "q<0.05 up", int(((t.q < .05) & (t["mean"] > 0)).sum()), "down", int(((t.q < .05) & (t["mean"] < 0)).sum()), "| top:", ", ".join(f"{g} {r['median']:.2f}" for g, r in t[(t["mean"] > 0)].head(45).iterrows()))


if __name__ == "__main__":
    for v in sys.argv[2:]:
        main(sys.argv[1], v)
