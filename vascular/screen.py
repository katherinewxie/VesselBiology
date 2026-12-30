"""Donor-paired, depth-matched screen of vascular structure and perivascular composition (exploratory)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import stats

from .atlas import OUT, samples
from .vessels import DEPTH, OUTDIR

BANDS = {"0-200": (0, 200), "200-800": (200, 800)}
TY = ["T", "Mac", "DC", "Mast", "F1", "F2", "F2/3", "F3", "Pericyte", "SMC", "LEC", "Schwann"]
MIN_AREA, MIN_BEC = 0.10e6, 60


def load():
    o, v, a = (pd.read_parquet(OUTDIR / f"{k}.parquet") for k in ("cells", "units", "area"))
    return o, v, a


def features(o, v, a):
    rows = []
    a = a.assign(lo=np.array(DEPTH + [1e9])[a.depth_bin.clip(0, 5)])
    O, V, A = (dict(list(x.groupby("sid"))) for x in (o, v, a))
    for sid in O:
        for bn, (lo, hi) in BANDS.items():
            c = O[sid]
            c = c[(c.depth > lo) & (c.depth <= hi) & ~c.epi & ~c.adn]
            u = V[sid]
            u = u[(u.depth > lo) & (u.depth <= hi)]
            q = A[sid]
            q = q[(q.lo >= lo) & (q.lo < hi) & (q.depth_bin < 5)]
            ar = q.area_um2.sum()
            b = c[c.type == "BEC"]
            if ar < MIN_AREA or len(b) < MIN_BEC:
                continue
            r = dict(sid=sid, band=bn, area_mm2=ar / 1e6, n_bec=len(b))
            mm = ar / 1e6
            r["S.BEC per mm2"] = len(b) / mm
            r["S.units per mm2"] = len(u) / mm
            r["S.wall area fraction"] = b.area.sum() / ar
            r["S.BEC per unit"] = u.n.mean()
            big = u[u.n >= 3]
            r["S.units >=3 EC, share"] = (u.n >= 3).mean()
            r["S.minor axis um"] = big.minor.median()
            r["S.major axis um"] = big.major.median()
            r["S.elongation"] = (big.major / big.minor).median()
            r["S.EC polygon area"] = b.area.median()
            r["S.mural coverage"] = np.average(u.coverage, weights=u.n)
            r["S.uncovered units share"] = (big.coverage < .1).mean()
            r["S.pericytes per BEC"] = (c.type == "Pericyte").sum() / len(b)
            r["S.mean BEC depth"] = b.depth.mean()
            for k in ("VE1_Art", "VE3_Ven", "VE3_Ven_APLN+", "VE4_Cap"):
                r[f"E.{k} share"] = (b.ann == k).mean()
            near, far = c[c.dwall <= 20], c[(c.dwall > 40) & (c.dwall <= 80)]
            an, af = q[q.shell.isin([0, 1, 2])].area_um2.sum() / 1e6, q[q.shell == 4].area_um2.sum() / 1e6
            for t in TY:
                n1, n2 = (near.type == t).sum(), (far.type == t).sum()
                r[f"N.{t} per mm2 <=20um"] = n1 / an
                r[f"N.{t} per BEC <=20um"] = n1 / len(b)
                r[f"P.{t} log2 near/far"] = np.log2((n1 + .5) / an / ((n2 + .5) / af)) if af > .02 else np.nan
            im = near[near.type.isin(["T", "Mac", "DC", "Mast"])]
            r["N.T share of near immune"] = (im.type == "T").mean() if len(im) >= 20 else np.nan
            r["N.T:Mac log2"] = np.log2(((near.type == "T").sum() + .5) / ((near.type == "Mac").sum() + .5))
            tu = big["T_10"]
            r["H.share of units with >=1 T <=10um"] = (tu > 0).mean()
            r["H.share of units with >=5 T <=10um"] = (tu >= 5).mean()
            r["H.T per cuffed unit"] = tu[tu > 0].mean() if (tu > 0).sum() >= 5 else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


CON = {  # name: (numerator states, denominator states)
    "L-NL": (["L"], ["NL", "NL_res"]), "Post-L": (["W12", "W8"], ["L"]), "Post-NL": (["W12", "W8"], ["NL", "NL_res"]),
    "PastL-Never": (["PastL", "NL_res"], ["Never"])}


def donor_values(f, cohort="primary"):
    s = samples()
    s = s[(s.cohort == cohort) & (s.exclude == "")]
    d = f.merge(s[["sid", "donor", "disease", "state"]], on="sid")
    m = [c for c in f if c[1:2] == "."]
    return d.groupby(["band", "donor", "disease", "state"])[m].mean().reset_index(), m


def contrasts(d, m, logs=True):
    out = []
    for bn, g in d.groupby("band"):
        for c, (a, b) in CON.items():
            x = g[g.state.isin(a)].groupby(["donor", "disease"])[m].mean()
            y = g[g.state.isin(b)].groupby(["donor", "disease"])[m].mean()
            ix = x.index.intersection(y.index)
            for k in m:
                p, q = x.loc[ix, k], y.loc[ix, k]
                rel = k[0] in "SEN" and "log2" not in k and logs
                e = .02 * pd.concat([p, q]).median()
                z = (np.log2((p + e) / (q + e)) if rel else p - q).dropna()
                if len(z) < 4:
                    continue
                t = stats.ttest_1samp(z, 0)
                ci = t.confidence_interval()
                w = stats.wilcoxon(z).pvalue if (z != 0).any() else 1
                z2 = z.droplevel(0)
                out.append(dict(band=bn, contrast=c, metric=k, scale="log2FC" if rel else "diff", n=len(z), mean=z.mean(),
                                lo=ci.low, hi=ci.high, pos=int((z > 0).sum()), p_t=t.pvalue, p_w=w,
                                AD=z2[z2.index == "AD"].mean(), PSO=z2[z2.index == "PSO"].mean(), num=p.mean(), den=q.mean()))
    r = pd.DataFrame(out)
    r["q"] = r.groupby(["contrast"]).p_t.transform(lambda p: stats.false_discovery_control(p.fillna(1)))
    return r


if __name__ == "__main__":
    f = features(*load())
    f.to_csv(OUT / "screen_samples.tsv", sep="\t", index=False, float_format="%.5g")
    d, m = donor_values(f)
    r = contrasts(d, m)
    r.to_csv(OUT / "screen_contrasts.tsv", sep="\t", index=False, float_format="%.4g")
    pd.set_option("display.width", 220)
    s = samples()
    print(f.merge(s, on="sid").query("cohort=='primary'").groupby(["band", "disease", "state"]).donor.nunique().unstack().to_string())
    for c in CON:
        x = r[(r.contrast == c)].sort_values("p_t").head(int(sys.argv[1]) if len(sys.argv) > 1 else 24)
        print("\n==", c)
        print(x[["band", "metric", "scale", "n", "mean", "lo", "hi", "pos", "p_t", "p_w", "q", "AD", "PSO", "num", "den"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
