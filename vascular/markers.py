"""RNA-only gene weights. Specificity is computed within sample, then taken as the donor median."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .atlas import CACHE, OUT, broad, genes, samples


def table():
    z = np.load(CACHE / "pseudobulk.npz", allow_pickle=True)
    s = samples().set_index("sid")
    t = np.array([broad(a) for a in z["ann"]])
    keep = np.isin(z["sid"], s.index[(s.cohort == "primary") & (s.exclude == "")])
    d = pd.DataFrame({"sid": z["sid"], "t": t})
    types = ["BEC", "LEC", "Pericyte", "SMC", "F1", "F2", "F2/3", "F3", "Fib_other", "T", "Mac", "DC", "Mast", "KC",
             "Sweat", "Schwann", "Melanocyte", "KC_adnexal"]
    donors = s.donor
    cp = {}
    for k in types:
        m = keep & (t == k)
        x = pd.DataFrame(z["counts"][m]).groupby(donors.loc[z["sid"][m]].to_numpy()).sum()
        x = x[x.sum(1) > 2e4]
        cp[k] = (1e4 * (x.T + .5) / x.sum(1)).T
    return genes(), cp


def specific(g, cp, target, exclude=(), n=40, floor=1.0):
    """Donor-median log2 ratio of the target against the highest competing type."""
    a = np.log2(cp[target].median(0).to_numpy())
    others = [k for k in cp if k != target and k not in exclude]
    b = np.max([np.log2(cp[k].median(0).to_numpy()) for k in others], 0)
    r = pd.DataFrame({"gene": g, "cp10k": 2**a, "log2_vs_next": a - b,
                      "next": np.array(others)[np.argmax([np.log2(cp[k].median(0).to_numpy()) for k in others], 0)]})
    return r[r.cp10k > floor].sort_values("log2_vs_next", ascending=False).head(n).reset_index(drop=True)


if __name__ == "__main__":
    g, cp = table()
    out = []
    for t, ex in [("BEC", ()), ("LEC", ()), ("Pericyte", ("SMC",)), ("SMC", ()), ("F3", ("F2/3",)), ("T", ()), ("Mac", ())]:
        r = specific(g, cp, t, ex)
        r.insert(0, "target", t)
        out.append(r)
        print(t, " ".join(f"{a}:{b:.1f}({c:.0f})" for a, b, c in zip(r.gene, r.log2_vs_next, r.cp10k)))
    pd.concat(out).to_csv(OUT / "markers.tsv", sep="\t", index=False, float_format="%.4g")
