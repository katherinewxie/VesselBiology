"""H4 of PLAN.md: does the papillary plexus lose capillary identity without losing endothelium?

The published VE4_Cap label is replaced by a label-free score: genes learned on never-lesional and non-lesional
skin that separate VE4_Cap from VE3_Ven, applied to every blood endothelial cell at matched depth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .atlas import OUT, genes, matrix, samples
from .claims import CONTRAST, boot, flip, paired
from .expression import assign

BAND = (0, 200)
NG = 40


def signature(c, s):
    """Top genes by paired log ratio between VE4_Cap and VE3_Ven within uninflamed donors only."""
    tr = c[c.sid.isin(s.index[s.state.isin(["Never", "NL", "NL_res"])])]
    out = {}
    for k, ann in (("cap", ["VE4_Cap"]), ("ven", ["VE3_Ven", "VE3_Ven_APLN+"])):
        q = tr[tr.ann.isin(ann)]
        M = matrix(q.row.to_numpy()).sum(0).A1
        out[k] = np.log2(1e4 * (M + .5) / (M.sum() + 1))
    d = pd.Series(out["cap"] - out["ven"], index=genes())
    keep = pd.Series(np.asarray(matrix(tr.row.to_numpy()).sum(0)).ravel(), index=genes()) >= 200
    d = d[keep]
    return d.nlargest(NG), d.nsmallest(NG)


def main():
    s = samples()
    s = s[(s.cohort == "primary") & (s.exclude == "")].set_index("sid")
    a = assign()
    c = a[a.sid.isin(s.index) & (a.type == "BEC") & ~a.epi & ~a.adn & (a.depth > BAND[0]) & (a.depth <= BAND[1])].sort_values("row")
    up, dn = signature(c, s)
    print("capillary-high:", ", ".join(up.index[:18]), "\ncapillary-low :", ", ".join(dn.index[:18]))
    ix = {g: i for i, g in enumerate(genes())}
    M = matrix(c.row.to_numpy()).tocsc()
    tot = np.asarray(M.sum(1)).ravel()
    u = np.asarray(M[:, [ix[g] for g in up.index]].sum(1)).ravel()
    d = np.asarray(M[:, [ix[g] for g in dn.index]].sum(1)).ravel()
    q = pd.DataFrame({"sid": c.sid.to_numpy(), "ann": c.ann.to_numpy(), "cap": u, "ven": d, "tot": tot,
                      "is_cap": (c.ann == "VE4_Cap").to_numpy(), "unit": c.n.to_numpy()})
    g = q.groupby("sid")
    f = pd.DataFrame({"capillary score": np.log2((g.cap.sum() + .5) / (g.ven.sum() + .5)),
                      "VE4_Cap share (published label)": g.is_cap.mean(),
                      "EC per unit": g.unit.mean(), "cells": g.size(), "counts": g.tot.sum()})
    f = f[f.cells >= 40]
    # Cell-level: share of EC whose own score exceeds the uninflamed median.
    thr = np.median((np.log2((q.cap + .5) / (q.ven + .5)))[q.sid.isin(s.index[s.state.isin(["Never", "NL", "NL_res"])])])
    f["share of EC above uninflamed median"] = (np.log2((q.cap + .5) / (q.ven + .5)) > thr).groupby(q.sid).mean()
    rows = []
    for con in CONTRAST:
        for n in f.columns.drop(["cells", "counts"]):
            z = paired(f[n], s, con)
            if len(z) >= 4:
                lo, hi = boot(z)
                rows.append(dict(contrast=con, feature=n, n=len(z), mean=z.mean(), lo=lo, hi=hi, pos=int((z > 0).sum()), p_flip=flip(z)))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "claims_capillary.tsv", sep="\t", index=False, float_format="%.5g")
    f.join(s[["donor", "disease", "state"]]).to_csv(OUT / "claims_capillary_samples.tsv", sep="\t", float_format="%.5g")
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
