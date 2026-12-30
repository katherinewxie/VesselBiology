"""Stricter H4 test: signature donors are disjoint from tested donors and inflammatory genes are barred.

Signature: VE4_Cap versus venule in Never/PastL skin of the AD remission donors only (BK43, 46, 49, 50, 51).
Tested: L, NL and post-treatment donors, none of whom contributed to the signature.
"""
import numpy as np
import pandas as pd

from .atlas import OUT, genes, matrix, samples
from .claims import CONTRAST, boot, flip, paired
from .expression import ambient, assign

LEARN = ["BK43", "BK46", "BK49", "BK50", "BK51"]
BAR = {"SELE", "SELP", "ICAM1", "VCAM1", "CCL19", "CXCL9", "CXCL10", "CXCL11", "NFKB2", "RELB", "TNC", "COL4A1", "COL4A2"}
NG = 25


def main():
    s = samples()
    s = s[(s.cohort == "primary") & (s.exclude == "")].set_index("sid")
    a = assign()
    a = a[a.sid.isin(s.index) & (a.type == "BEC") & ~a.epi & ~a.adn & (a.depth > 0)].sort_values("row")
    g = np.array(genes())
    own = ambient("BEC") >= 1  # endothelial-enriched, so neighbours cannot drive the score
    tr = a[a.sid.isin(s.index[s.donor.isin(LEARN)])]
    d = []
    for dn in LEARN:
        t = tr[tr.sid.isin(s.index[s.donor == dn])]
        k, v = t[t.ann == "VE4_Cap"], t[t.ann.isin(["VE3_Ven", "VE3_Ven_APLN+"])]
        if min(len(k), len(v)) < 30:
            continue
        x, y = (np.asarray(matrix(q.row.to_numpy()).sum(0)).ravel() for q in (k, v))
        d.append(np.log2((x + 2) / x.sum()) - np.log2((y + 2) / y.sum()))
    d = np.array(d)
    print("signature donors used:", len(d))
    m = pd.Series(d.mean(0), index=g)
    same = (np.sign(d) == np.sign(d.mean(0))).mean(0) >= .8
    ok = own & same & ~np.isin(g, list(BAR))
    cap, ven = m[ok].nlargest(NG).index, m[ok].nsmallest(NG).index
    print("cap:", *cap, "\nven:", *ven)
    ix = {q: i for i, q in enumerate(g)}
    rows = []
    for band, (lo, hi) in {"0-200": (0, 200), "200-800": (200, 800)}.items():
        c = a[(a.depth > lo) & (a.depth <= hi) & ~a.sid.isin(s.index[s.donor.isin(LEARN)])]
        M = matrix(c.row.to_numpy()).tocsc()
        q = pd.DataFrame({"sid": c.sid.to_numpy(), "tot": np.asarray(M.sum(1)).ravel(), "one": 1} | {
            k: np.asarray(M[:, [ix[i] for i in v]].sum(1)).ravel() for k, v in (("cap", cap), ("ven", ven))}).groupby("sid").sum()
        q = q[q.one >= 40]
        f = {"capillary genes / all counts": np.log2((q.cap + .5) / q.tot), "venous genes / all counts": np.log2((q.ven + .5) / q.tot),
             "capillary : venous": np.log2((q.cap + .5) / (q.ven + .5))}
        for con in ("L-NL", "Post-L", "Post-NL"):
            for n, v in f.items():
                z = paired(v, s, con)
                l, h = boot(z)
                rows.append(dict(band=band, contrast=con, feature=n, n=len(z), mean=z.mean(), lo=l, hi=h, pos=int((z > 0).sum()), p_flip=flip(z)))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "claims_capillary_strict.tsv", sep="\t", index=False, float_format="%.5g")
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
