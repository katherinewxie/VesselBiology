"""Donor-level answers to Q1 to Q4.   python -m vessel_biology.analyze atlas|ssc

Writes outputs/vessel_biology/<cohort>/{q1,q2,q3,q4}.tsv (one row per donor) and summary.json.
"""
import json
import sys

import numpy as np
import pandas as pd
import yaml
from scipy import sparse

from .data import CACHE, OUT, ROOT, counts, jobs, samples
from .donor_stats import co_position, holm, interval, sign_flip
from vessel_biology.inputs import folds

PLAN = yaml.safe_load((ROOT / "vessel_biology/plan.yaml").read_text())


def load(cohort):
    """Cells, vessels and arcs of a cohort. Every region is read from the map whose networks never saw the donor."""
    s, test = samples().set_index("sid"), {f["test"]: f["fold"] for f in folds()}
    C, V, A = [], [], []
    for b, k in jobs():
        if b.startswith("SSc") != (cohort == "ssc"):
            continue
        c, v, a = (pd.read_parquet(CACHE / "tables" / f"{b}.{k}.{n}.parquet") for n in ("cells", "vessels", "arcs"))
        if cohort == "ssc":
            for q in (c, v):
                q["donor"], q["state"], q["disease"], q["cohort"] = b, "SSc", "SSc", "primary"
        else:
            for q in (c, v):
                for col in ("donor", "state", "disease", "cohort", "exclude"):
                    q[col] = q.sid.map(s[col])
            c, v = (q[q.donor.map(lambda d: test.get(d, 9)) == k] for q in (c, v))  # a region with two study donors has two maps
        key = f"{b}.{k}:"
        for q in (c, v, a):
            q["unit"] = np.where(q.vessel.fillna(0) > 0, key + q.vessel.fillna(0).astype(int).astype(str), "")
            q["region"] = f"{b}.{k}"
        C.append(c), V.append(v), A.append(a[a.unit.isin(v.unit)])
    return tuple(pd.concat(q, ignore_index=True) for q in (C, V, A))


def on_arcs(C, V, A, partner, target="T", types="type"):
    """One row per arc of long enough vessels: um, T, partner, other."""
    p = PLAN
    ok = V.unit[V.arcs >= p["min_arcs"]]
    a = A[A.unit.isin(ok) & A.tissue].copy()
    c = C[(C.unit != "") & (C.dist > 0) & (C.dist <= p["near_um"])]
    c = c[~c[types].isin(["BEC", "low"])]
    k = np.where(c[types] == target, "T", np.where(c[types] == partner, "partner", "other"))
    k = np.where((k != "other") & (c.n < p["min_n"]), "skip", k)
    n = c.assign(k=k).groupby(["unit", "arc", "k"]).size().unstack(fill_value=0).reindex(columns=["T", "partner", "other"], fill_value=0)
    a = a.merge(n, left_on=["unit", "arc"], right_index=True, how="left").fillna({"T": 0, "partner": 0, "other": 0})
    return a.merge(V[["unit", "donor", "state", "disease"]], on="unit")


def q1(C, V, A, types="type"):
    out = []
    for m in PLAN["partners"]:
        a = on_arcs(C, V, A, m, types=types)
        for d, g in a.groupby("donor"):
            out.append(dict(partner=m, donor=d, disease=g.disease.iloc[0], **co_position(g)))
    return pd.DataFrame(out)


def rate_slope(g):
    """Poisson slope of T cells per um on log2 width, with region and depth as strata. Newton steps on one parameter, strata profiled out."""
    x, y, L = g.lw.to_numpy(), g["T"].to_numpy(float), g.contour.to_numpy()
    s = pd.factorize(g.stratum)[0]
    n = np.bincount(s, y)
    b = 0.0
    for _ in range(60):
        e = L * np.exp(b * x)
        q0, q1_, q2 = (np.bincount(s, e * x**k) for k in range(3))
        m = q1_ / q0
        u, i = (y * x).sum() - (n * m).sum(), (n * (q2 / q0 - m**2)).sum()
        if i <= 0:
            return np.nan
        d = np.clip(u / i, -1, 1)
        b += d
        if abs(d) < 1e-9:
            break
    return b / np.log(2)  # log2 rate per doubling of width


def with_t(C, V):
    p = PLAN
    t = C[(C.unit != "") & (C.dist > 0) & (C.dist <= p["near_um"]) & (C.type == "T") & (C.n >= p["min_n"])]
    v = V.copy()
    v["T"] = v.unit.map(t.groupby("unit").size()).fillna(0)
    v["lw"] = np.log2(v.width)
    v["stratum"] = v.region + "|" + pd.cut(v.depth.fillna(-1), [-2, 0, 100, 200, 400, 800, 1e9]).astype(str)
    return v


def q2(C, V, cohort):
    v = with_t(C, V)
    if cohort == "atlas":  # venular: most of the endothelial cells inside the outline carry a venular label
        e = C[(C.type == "BEC") & (C.dist <= 0) & (C.unit != "")]
        share = e.ann.isin(PLAN["venular"]).groupby(e.unit).mean()
        v = v[v.unit.map(share) > .5]
    return pd.DataFrame([dict(donor=d, disease=g.disease.iloc[0], vessels=len(g), t_cells=int(g["T"].sum()), slope=rate_slope(g) if g["T"].sum() >= PLAN["min_t_cells"] else np.nan) for d, g in v.groupby("donor")])


def q3(C, V):
    """T cells per mm of wall and vessel form by donor and state. Regions of one state are averaged."""
    v = with_t(C, V)
    v = v[v.exclude == ""]
    near = C[(C.type == "T") & (C.n >= PLAN["min_n"])]
    derm = C[C.type.isin(["KC", "KC_adnexal", "Sweat"]).eq(False)]
    r = v.groupby(["donor", "disease", "state", "cohort", "region", "sid"]).agg(T=("T", "sum"), um=("contour", "sum"), vessels=("vessel", "size"), width=("width", "median"), lumen_share=("lumen", lambda x: (x > 0).mean())).reset_index()
    r["t_per_mm"] = 1000 * r["T"] / r.um
    far = near[(near.dist > 30) | near.dist.isna()].groupby("sid").size() / derm[(derm.dist > 30) | derm.dist.isna()].groupby("sid").size()
    r["t_share_far"] = r.sid.map(far).fillna(0)  # T cells among dermal cells more than 30 um from any vessel: local inflammation
    r["wall_mm_per_1000_cells"] = r.um / r.sid.map(derm.groupby("sid").size())
    r = r[r.um >= PLAN["min_wall_um"]]
    return r


def pairs(r, a, b, value, log=True):
    """Within-donor difference between two groups of states. Cohorts first averaged within donor and state."""
    m = r.groupby(["donor", "disease", "state"])[value].mean().reset_index()
    g = lambda st: m[m.state.isin(st)].groupby(["donor", "disease"])[value].mean()
    x, y = g(PLAN["states"][a]), g(PLAN["states"][b])
    d = pd.concat([x, y], axis=1, keys=["a", "b"]).dropna().reset_index()
    d["difference"] = np.log2((d.a + .1) / (d.b + .1)) if log else d.a - d.b
    return d


def expression(C, keep, genes=None):
    """Counts of the kept cells, in the order of C[keep]."""
    out, at = [], np.flatnonzero(keep)
    part = C.iloc[at]
    for region, g in part.groupby("region", sort=False):
        _, names, x = counts(region.rsplit(".", 1)[0])
        x = x[g.row.to_numpy()]
        out.append((g.index.to_numpy(), x if genes is None else x[:, names.get_indexer(genes)]))
    order = np.concatenate([i for i, _ in out])
    m = sparse.vstack([x for _, x in out]).tocsr()
    return names, m[np.argsort(order)]


def spill(C):
    """Rates per 10,000 transcripts in T, endothelial and mural cells. Position plays no part."""
    genes = PLAN["genes"]["resident"] + PLAN["genes"]["recirculating"]
    rate = {}
    for k in ("T", "BEC", "Pericyte"):
        i = (C.type == k) & (C.n >= PLAN["min_n"])
        _, x = expression(C, i, genes)
        rate[k] = 1e4 * np.asarray(x.sum(0)).ravel() / C.n[i].sum()
    d = pd.DataFrame(rate, index=genes)
    d["kept"] = d[["BEC", "Pericyte"]].max(axis=1) <= PLAN["genes"]["spill_limit"] * d["T"]
    return d


def logit_slope(x, k, n, s):
    """Slope of logit(k / n) on x with one intercept per stratum."""
    ok = n > 0
    x, k, n, s = x[ok], k[ok], n[ok], pd.factorize(s[ok])[0]
    tot = [np.bincount(s, k), np.bincount(s, n)]
    ok = ((tot[0] > 0) & (tot[0] < tot[1]))[s]
    x, k, n, s = x[ok], k[ok], n[ok], pd.factorize(s[ok])[0]
    if n.sum() < 50:
        return np.nan, int(n.sum())
    a, b = np.zeros(s.max() + 1), 0.0
    for _ in range(100):
        p = 1 / (1 + np.exp(-(a[s] + b * x)))
        w = n * p * (1 - p)
        S, X = np.bincount(s, w), np.bincount(s, w * x)
        ra, rb = np.bincount(s, k - n * p), ((k - n * p) * x).sum()
        i = (w * x * x).sum() - (X * X / S).sum()
        db = (rb - (X * ra / S).sum()) / i
        a, b = a + np.clip((ra - X * db) / S, -2, 2), b + db
        if abs(db) < 1e-9:
            break
    return b, int(n.sum())


def q4(C, kept):
    """Resident share of the resident and recirculating transcripts of T cells against distance outside the wall, per 10 um."""
    keep = (C.type == "T") & (C.n >= PLAN["min_n"]) & (C.dist > 0) & (C.dist <= PLAN["far_um"])
    g = [k for k in PLAN["genes"]["resident"] if kept[k]]
    h = [k for k in PLAN["genes"]["recirculating"] if kept[k]]
    _, x = expression(C, keep, g + h)
    c = C[keep].assign(res=np.asarray(x[:, :len(g)].sum(1)).ravel(), rec=np.asarray(x[:, len(g):].sum(1)).ravel())
    c["lineage"] = np.select([c.ann.str.startswith(("Tc", "T_CD8")), c.ann.str.startswith(("Th", "Treg", "TRM_IL13"))], ["CD8", "CD4"], "other")
    out = []
    for d, q in c.groupby("donor"):
        r = dict(donor=d, disease=q.disease.iloc[0], cells=len(q))
        for name, z in (("slope", q), ("slope_cd4", q[q.lineage == "CD4"]), ("slope_cd8", q[q.lineage == "CD8"]), ("slope_high_yield", q[q.n >= 100])):
            r[name], r[name.replace("slope", "transcripts")] = logit_slope(z.dist.to_numpy() / 10, z.res.to_numpy(float), (z.res + z.rec).to_numpy(float), z.region.to_numpy())
        out.append(r)
    return pd.DataFrame(out)


def within_vessel(C, keep, near):
    """Genes in cells on arcs flagged by `near` against the same kind of cell elsewhere on the same vessel.

    Mantel-Haenszel log2 rate ratio per transcript, vessels as strata, for every gene and donor."""
    c = C[keep].assign(near=near[keep])
    g = c.groupby("unit").near.transform("mean")
    keep = keep & C.index.isin(c.index[(g > 0) & (g < 1)])
    names, x = expression(C, keep)
    c = C[keep].assign(near=near[keep])
    out, cells = {}, {}
    for d, q in c.groupby("donor"):
        i = c.index.get_indexer(q.index)
        u = pd.factorize(q.unit)[0]
        on = q.near.to_numpy()
        S = lambda m: sparse.csr_matrix((np.ones(m.sum()), (u[m], i[m])), shape=(u.max() + 1, x.shape[0])) @ x
        y1, y0 = S(on), S(~on)
        n1, n0 = (np.asarray(y.sum(1)).ravel() for y in (y1, y0))
        w = np.maximum(n1 + n0, 1)
        a, b = y1.T @ (n0 / w), y0.T @ (n1 / w)
        out[d] = np.where(a + b >= 5, np.log2((a + .5) / (b + .5)), np.nan)
        cells[d] = (int(on.sum()), int((~on).sum()), int(u.max() + 1))
    return pd.DataFrame(out, index=names), cells


def screen(m, min_donors):
    """Donor sign-flip test of every gene measured in enough donors."""
    m = m[m.notna().sum(axis=1) >= min_donors]
    r = pd.DataFrame([dict(gene=g, donors=int(v.notna().sum()), mean=v.mean(), positive=int((v > 0).sum()), p=sign_flip(v)) for g, v in m.iterrows()])
    o = r.p.rank(method="max")
    q = (r.p * len(r) / o)
    r["q"] = [min(q[r.p >= p].min(), 1) for p in r.p]
    return r.sort_values(["p", "mean"], ascending=[True, False])


def summarize(x):
    x = pd.Series(x).dropna()
    if len(x) < 2:
        return dict(donors=len(x))
    m, lo, hi = interval(x)
    loo = [x.drop(i).mean() for i in x.index]
    return dict(donors=len(x), mean=m, lo=lo, hi=hi, positive=int((x > 0).sum()), p=sign_flip(x), omit_one=[float(min(loo)), float(max(loo))])


def main(cohort):
    dst = OUT / cohort
    dst.mkdir(parents=True, exist_ok=True)
    C, V, A = load(cohort)
    C["dist"] = C.dist.astype(float)
    save = lambda d, n: d.to_csv(dst / f"{n}.tsv", sep="\t", index=False, float_format="%.6g")
    s = dict(cohort=cohort, donors=int(V.donor.nunique()), regions=int(V.region.nunique()), vessels=len(V), cells=len(C))
    a = q1(C, V, A)
    save(a, "q1")
    s["Q1"] = {f"{m}_{k}": summarize(g[g.t_cells >= PLAN["min_t_cells"]][k]) for m, g in a.groupby("partner") for k in ("log2_cells", "log2_length", "log2_contrast")}
    b = q2(C, V, cohort)
    save(b, "q2")
    s["Q2"] = summarize(b.slope)
    kept = spill(C) if cohort == "atlas" else pd.read_csv(OUT / "atlas/spill.tsv", sep="\t", index_col=0)
    if cohort == "atlas":
        kept.to_csv(dst / "spill.tsv", sep="\t", float_format="%.4g")
    d = q4(C, kept.kept)
    save(d, "q4")
    s["Q4"] = {k: summarize(d[k]) for k in ("slope", "slope_cd4", "slope_cd8", "slope_high_yield")}
    if cohort == "atlas":
        r = q3(C, V)
        save(r, "q3_regions")
        p = pairs(r, "clear", "never", "t_per_mm")
        f = pairs(r, "clear", "never", "t_share_far")
        save(p.merge(f, on=["donor", "disease"], suffixes=("", "_far")), "q3")
        s["Q3"] = {"wall": summarize(p.difference), "away_from_vessels": summarize(f.difference), **{k: summarize(p.difference[p.disease == k]) for k in ("AD", "PSO")}}
        for x, y in (("inflamed", "nonlesional"), ("treated", "inflamed"), ("inflamed", "never")):
            for v, l in (("t_per_mm", True), ("width", False), ("wall_mm_per_1000_cells", True)):
                s["Q3"][f"{x}-{y}:{v}"] = summarize(pairs(r, x, y, v, l).difference)
        test = {"Q1": s["Q1"]["Mac_log2_cells"], "Q2": s["Q2"], "Q3": s["Q3"]["wall"], "Q4": s["Q4"]["slope"]}
        for k, h in zip(test, holm([v.get("p", 1) for v in test.values()])):
            s.setdefault("holm", {})[k] = float(h)
    (dst / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "ssc" and not (OUT / "frozen_discovery.json").exists():
        raise SystemExit("The replication cohort opens only after the discovery results are frozen")
    main(sys.argv[1])
