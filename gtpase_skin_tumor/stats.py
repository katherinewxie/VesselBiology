"""Quality tiers, lineage rates, calibrated between-section contrasts, depth and spatial analyses."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import chi2, spearmanr

if __package__:
    from .common import BIN, BLOCK, CACHE, CODEWORDS, GENES, MIN_TX, OUT, SAMPLES, SEED
else:
    from common import BIN, BLOCK, CACHE, CODEWORDS, GENES, MIN_TX, OUT, SAMPLES, SEED

R = 1000
PAIRS = [("b16_21225_5e_3", "b16_10724_tumor", "B16 control A / control B", "same condition"),
         ("b16_21225_5e_3", "b16_3e_arn22089", "B16 ARN22089 / control B", "treatment"),
         ("b16_10724_tumor", "b16_3e_arn22089", "B16 ARN22089 / control A", "treatment"),
         ("yum17_a39_4e_6623", "yumm17_arn22089_6e_10223", "Yumm1.7 ARN22089 / control", "treatment"),
         ("yummer_tumor", "yummer_resistance", "Yummer1.7 resistant / sensitive", "phenotype"),
         ("w_v_skin", "w_arn22089", "Skin ARN22089 / control", "treatment"),
         ("ll37_v", "ll37_arn22089", "Rosacea ARN22089 / control", "treatment"),
         ("w_v_skin", "ll37_v", "Rosacea control / skin control", "phenotype")]
DEPTH = [MIN_TX, 100, 200, 400, 800, 1e9]
DIST = [0, 20, 50, 100, 200, 1e9]


@lru_cache(maxsize=1)
def typed(group):
    """Load on demand so shared definitions and helpers need no data at import."""
    return pd.read_parquet(CACHE / f"typed_{group}.parquet")


def quality_tier(min_count, cells50):
    """The smaller of the two assigned target counts sets the limiting tier."""
    if min_count >= 500 and cells50 >= 10000:
        return "A"
    return "B" if min_count >= 25 else "C"


def abundance_neighbors(mean, target, count=300):
    """Exclude the test gene explicitly and break abundance ties by panel order."""
    mean = np.asarray(mean, dtype=float)
    if mean.ndim != 1 or not np.isfinite(mean).all() or not 0 <= target < len(mean):
        raise ValueError("Expected finite panel values and a valid target index")
    if count < 1 or count >= len(mean):
        raise ValueError("Not enough non-target panel genes")
    eligible = np.flatnonzero(np.arange(len(mean)) != target)
    order = np.argsort(np.abs(mean[eligible] - mean[target]), kind="stable")
    return eligible[order[:count]]


def nuclear_rate(n, exposure):
    """Missing nuclear exposure is not evidence for a zero rate."""
    return n / exposure * 1e6 if exposure > 0 else np.nan


def pois(k, e, a=0.05):
    lo = chi2.ppf(a / 2, 2 * k) / 2 if k > 0 else 0
    return lo / e * 1e6, chi2.ppf(1 - a / 2, 2 * k + 2) / 2 / e * 1e6


def boot(t, cols, rng):
    """Block bootstrap totals: (R, ncol)."""
    key = [np.floor(t[c].to_numpy() / BLOCK).astype(np.int64) for c in ("x", "y")]
    B = t[cols].groupby(key).sum().values.astype(float)
    if not len(B):
        raise ValueError("A spatial bootstrap needs at least one occupied block")
    return rng.multinomial(len(B), np.ones(len(B)) / len(B), R) @ B, len(B)


def rare(t, g, n0=50):
    """Mean detection probability after drawing n0 molecules per cell without replacement."""
    n, k = t.total.values.astype(float), t[g].values.astype(float)
    if (
        not isinstance(n0, (int, np.integer))
        or n0 < 1
        or not n.size
        or any(not np.isfinite(x).all() or (x != np.floor(x)).any() for x in (n, k))
        or (n < n0).any()
        or (k < 0).any()
        or (k > n).any()
    ):
        raise ValueError("Invalid target or depth for fixed-depth detection")
    # A draw is certain to hit if there are fewer than n0 non-target molecules.
    # For the other positive cells, accumulate the conditional miss probabilities.
    # Cells with no target have exactly zero chance and remain in the denominator.
    certain = n - k < n0
    possible = (k > 0) & ~certain
    depth, count = n[possible], k[possible]
    log_miss = np.zeros_like(count)
    for j in range(n0):
        log_miss += np.log1p(-count / (depth - j))
    return float((certain.sum() - np.expm1(log_miss).sum()) / len(n))


def section(r):
    rng = np.random.default_rng(SEED)
    lab, grp, cond = SAMPLES[r]
    t = pd.read_parquet(CACHE / f"{r}.cells.parquet")
    e = pd.read_csv(OUT / "extraction.tsv", sep="\t").set_index("region").loc[r]
    ty = typed(grp); ty = ty[ty.region == r].copy()
    q = {"region": r, "label": lab, "group": grp, "condition": cond, "cells": len(t), "median_tx": t.total.median(), "cells50": len(ty), "frac50": len(ty) / len(t),
             "genomic_ppm": t.genomic.sum() / t.total.sum() * 1e6, "artifact_frac": (ty.type == "Artifact").mean(), "assigned": t.total.sum() / e.tx_total}
    Bt, nb = boot(t, ["total", *GENES], rng)
    q["blocks"] = nb
    for i, g in enumerate(GENES):
        k = int(t[g].sum())
        ci = np.nanpercentile(Bt[:, i + 1] / np.maximum(Bt[:, 0], 1) * 1e6, [2.5, 97.5]); pc = pois(k, t.total.sum())
        q |= {f"{g}_n": k, f"{g}_cpm": k / t.total.sum() * 1e6, f"{g}_lo": min(ci[0], pc[0]), f"{g}_hi": max(ci[1], pc[1]),
              f"{g}_net": (k - CODEWORDS[g] * e.bg_genomic_mean) / t.total.sum() * 1e6, f"{g}_sb": k / CODEWORDS[g] / max(e.bg_genomic_mean, 1e-9),
              f"{g}_allcpm": e[f"tx_{g}"] / e.tx_total * 1e6, f"{g}_det": (t[g] > 0).mean(), f"{g}_det50": rare(ty, g) if len(ty) else np.nan,
              f"{g}_naive_mean": t[g].mean()}
    m = min(q["Cdc42_n"], q["Rhoj_n"])
    q["tier"] = quality_tier(m, len(ty))
    q["qc_only"] = q["tier"] == "C"
    flags = {"tier": q["tier"], "qc_only": q["qc_only"]}
    L, D, V = [], [], []
    ty["db"] = pd.cut(ty.total, DEPTH, right=False, labels=False)
    for k, s in ty.groupby("type"):
        Bl, _ = boot(s, ["total", *GENES], rng)
        for i, g in enumerate(GENES):
            n, E = int(s[g].sum()), int(s.total.sum())
            ci = np.nanpercentile(Bl[:, i + 1] / np.maximum(Bl[:, 0], 1) * 1e6, [2.5, 97.5]); pc = pois(n, E)
            L.append(dict(region=r, type=k, gene=g, cells=len(s), exposure=E, median_tx=s.total.median(), n=n, cpm=n / E * 1e6, lo=min(ci[0], pc[0]), hi=max(ci[1], pc[1]),
                          det50=rare(s, g), nuc_n=int(s["nuc_" + g].sum()),
                          nuc_cpm=nuclear_rate(s["nuc_" + g].sum(), s.nuc_total.sum()),
                          net=(n / E - CODEWORDS[g] * e.bg_genomic_mean / t.genomic.sum() * s.genomic.sum() / E) * 1e6 if t.genomic.sum() else np.nan,
                          nuc_exposure=int(s.nuc_total.sum()), **flags))
            for b, z in s.groupby("db"):
                if z.total.sum() > 2e5:
                    lo, hi = pois(z[g].sum(), z.total.sum())
                    D.append(dict(region=r, type=k, gene=g, bin=int(b), cells=len(z), n=int(z[g].sum()), cpm=z[g].sum() / z.total.sum() * 1e6, lo=lo, hi=hi,
                                  exposure=int(z.total.sum()), **flags))
        # Independent Poisson detection baseline under homogeneous within-type rates.
        lam = np.outer(s.total, [s[g].sum() / s.total.sum() for g in GENES]); p = 1 - np.exp(-lam)
        V.append(dict(region=r, type=k, both=int(((s.Cdc42 > 0) & (s.Rhoj > 0)).sum()), expected=float(p.prod(1).sum()), **flags))
    # distance of tumor cells to nearest endothelial centroid
    S = []
    if q["tier"] == "A":
        en, tu = ty[ty.type == "Endothelial"], ty[ty.type == "Tumor"].copy()
        d = cKDTree(en[["x", "y"]]).query(tu[["x", "y"]])[0]
        tu["d"] = pd.cut(d, DIST, right=False, labels=False)
        for b, z in tu.groupby("d"):
            Bd, _ = boot(z, ["total", *GENES, "nuc_total", "nuc_Cdc42", "nuc_Rhoj"], rng)
            for i, g in enumerate(GENES):
                n, exposure = int(z[g].sum()), int(z.total.sum())
                ci = np.percentile(Bd[:, i + 1] / Bd[:, 0] * 1e6, [2.5, 97.5])
                pc = pois(n, exposure)
                S.append(dict(region=r, gene=g, band=int(b), cells=len(z), median_tx=z.total.median(), n=n,
                              cpm=n / exposure * 1e6, lo=min(ci[0], pc[0]), hi=max(ci[1], pc[1]),
                              nuc_cpm=nuclear_rate(z["nuc_" + g].sum(), z.nuc_total.sum()),
                              exposure=exposure, nuc_n=int(z["nuc_" + g].sum()), nuc_exposure=int(z.nuc_total.sum()), **flags))
    # spatial variation of 100 um bins beyond Poisson
    b = pd.read_parquet(CACHE / f"{r}.bins.parquet"); b = b[b.total >= (2000 if q["tier"] == "A" else 500)]
    comp = ty.assign(k=np.floor(ty.x / BIN).astype(int) * 100000 + np.floor(ty.y / BIN).astype(int)).pivot_table(index="k", columns="type", values="total", aggfunc="sum", fill_value=0)
    comp = comp.div(comp.sum(1), axis=0)
    for g in GENES:
        mu = b.total * b[g].sum() / b.total.sum()
        v = ((b[g] - mu) ** 2 - b[g]).sum() / (mu ** 2).sum()
        q |= {f"{g}_bins": len(b), f"{g}_cv": float(np.sqrt(max(v, 0)))}
        if q["tier"] == "A":
            j = comp.index.intersection(b.index); rate = b.loc[j, g] / b.loc[j].total
            for k in ("Endothelial", "Tumor", "Myeloid", "Fibroblast", "Artifact"):
                if k in comp: q[f"{g}_rho_{k}"] = spearmanr(rate, comp.loc[j, k])[0]
    if q["tier"] == "A":
        rr = b[["Cdc42", "Rhoj"]].div(b.total, axis=0); q["bin_rho_genes"] = spearmanr(rr.Cdc42, rr.Rhoj)[0]
    return q, L, D, V, S


def contrast(args):
    a, b, name, kind = args
    grp = SAMPLES[a][1]; genes = np.load(CACHE / "genes.npy"); T = typed(grp); rng = np.random.default_rng(SEED)
    if grp != SAMPLES[b][1]:
        raise ValueError("A contrast must stay within one model")
    extraction = pd.read_csv(OUT / "extraction.tsv", sep="\t").set_index("region")
    for r in (a, b):
        if quality_tier(min(extraction.loc[r, "cell_" + g] for g in GENES), (T.region == r).sum()) == "C":
            raise ValueError(f"QC-only section in a contrast: {r}")
    Xs = {r: sp.load_npz(CACHE / f"{r}.npz") for r in (a, b)}
    out = []
    for k in sorted(set(T.type) - {"Ambiguous", "Artifact", "Erythroid"}):
        s = {r: T[(T.region == r) & (T.type == k)] for r in (a, b)}
        if min(x.total.sum() for x in s.values()) < 5e4 or (min(len(x) for x in s.values()) < 50 and grp != "Skin"):
            continue
        P = {r: np.asarray(Xs[r][s[r].row.values].sum(0, dtype=np.float64)).ravel() for r in (a, b)}
        N = {r: P[r].sum() for r in P}
        if any(N[r] != int(s[r].total.sum()) for r in (a, b)):
            raise ValueError("Typed RNA totals do not match the selected matrix rows")
        # Both sections use common weights proportional to minimum shared bin exposure.
        W = {}
        for r in (a, b):
            db = pd.cut(s[r].total, DEPTH, right=False, labels=False).values
            W[r] = {d: (np.asarray(Xs[r][s[r].row.values[db == d]].sum(0, dtype=np.float64)).ravel(), (db == d).sum()) for d in np.unique(db)}
        com = [d for d in W[a] if d in W[b] and min(W[a][d][0].sum(), W[b][d][0].sum()) > 2e4]
        lf = np.log2((P[b] + .5) / N[b]) - np.log2((P[a] + .5) / N[a])
        if com:
            w = np.array([min(W[a][d][0].sum(), W[b][d][0].sum()) for d in com], float); w /= w.sum()
            ra, rb = (sum(wi * (W[r][d][0] + .2) / W[r][d][0].sum() for wi, d in zip(w, com)) for r in (a, b))
            lfd = np.log2(rb / ra)
        else:
            lfd = np.full(len(genes), np.nan)
        mean = np.log2((P[a] + .5) / N[a] * 1e6) / 2 + np.log2((P[b] + .5) / N[b] * 1e6) / 2
        bo = {r: boot(s[r], ["total", *GENES], rng)[0] for r in (a, b)}
        for i, g in enumerate(GENES):
            j = np.flatnonzero(genes == g)[0]
            # expression-matched genes: nearest 300 by mean abundance
            nn = abundance_neighbors(mean, j)
            med = np.median(lf[nn]); mad = 1.4826 * np.median(np.abs(lf[nn] - med))
            dm = np.median(lfd[nn]) if com else np.nan
            bb = np.log2((bo[b][:, i + 1] + .5) / bo[b][:, 0]) - np.log2((bo[a][:, i + 1] + .5) / bo[a][:, 0])
            na, nb_ = int(P[a][j]), int(P[b][j]); se = np.sqrt(1 / (na + .5) + 1 / (nb_ + .5)) / np.log(2)
            lo, hi = np.percentile(bb, [2.5, 97.5]); lo, hi = min(lo, lf[j] - 1.96 * se), max(hi, lf[j] + 1.96 * se)
            out.append({"contrast": name, "kind": kind, "type": k, "gene": g, "n_ref": na, "n_test": nb_, "cpm_ref": na / N[a] * 1e6, "cpm_test": nb_ / N[b] * 1e6, "log2fc": lf[j], "lo": lo, "hi": hi,
                            "log2fc_depth": lfd[j], "null_median": med, "null_mad": mad, "null_lo": np.percentile(lf[nn], 2.5), "null_hi": np.percentile(lf[nn], 97.5),
                            "calibrated": lf[j] - med, "calibrated_depth": lfd[j] - dm, "more_extreme": float((np.abs(lf[nn] - med) >= abs(lf[j] - med)).mean()), "depth_bins": len(com)})
    # composition vs within-lineage split of the whole-section change (cells >= MIN_TX)
    X = {r: T[(T.region == r)].groupby("type")[["total", *GENES]].sum() for r in (a, b)}
    ks = X[a].index.union(X[b].index); dec = []
    for g in GENES:
        A, B = (X[r].reindex(ks).fillna(0) for r in (a, b)); sa, sb = A.total / A.total.sum(), B.total / B.total.sum()
        ra, rb = (z[g] / z.total.where(z.total > 0) for z in (A, B)); ra, rb = ra.fillna(rb), rb.fillna(ra)
        dec.append({"contrast": name, "gene": g, "ref": (sa * ra).sum() * 1e6, "test": (sb * rb).sum() * 1e6, "composition": ((sb - sa) * (ra + rb) / 2).sum() * 1e6, "within": ((rb - ra) * (sa + sb) / 2).sum() * 1e6})
    return out, dec


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        A = ex.map(section, SAMPLES); B = ex.map(contrast, PAIRS); A, B = list(A), list(B)
    save = lambda n, x: pd.DataFrame(x).to_csv(OUT / f"{n}.tsv", sep="\t", index=False, float_format="%.6g")
    save("sections", [a[0] for a in A]); flat = lambda i, Z: [y for z in Z for y in z[i]]
    save("lineages", flat(1, A)); save("depth", flat(2, A)); save("codetection", flat(3, A)); save("vessel_distance", flat(4, A))
    save("contrasts", flat(0, B)); save("decomposition", flat(1, B))
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 400)
    q = pd.DataFrame([a[0] for a in A]).set_index("label"); print(q.drop(columns=["region"]).T.to_string(float_format=lambda v: f"{v:.4g}"))
    print(pd.DataFrame(flat(0, B)).drop(columns=["kind"]).round(2).to_string()); print(pd.DataFrame(flat(1, B)).round(0).to_string())
    S = pd.DataFrame(flat(4, A))
    ratios = S.cpm.round(0).astype(str) + "/" + S.nuc_cpm.round(0).astype(str)
    print(S.assign(v=ratios).pivot_table(index=["region", "gene"], columns="band", values="v", aggfunc="first").to_string())
    V = pd.DataFrame(flat(3, A)); V["ratio"] = V.both / V.expected; print(V[V.expected > 20].round(2).to_string())
    D = pd.DataFrame(flat(2, A)); print(D[D.type.isin(["Tumor", "Endothelial"])].pivot_table(index=["gene", "type", "region"], columns="bin", values="cpm").round(0).to_string())
