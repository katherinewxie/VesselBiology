"""Challenges to a 500-gene score, selected in tumor-like cells and applied to bulk RNA."""

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require

from ..core import ROOT
from ..response.base import MODULES
from ..tumor.matrices import PUBLIC, M, load
from .base import HERE, SEED, WORK, before, div, finish, loadtab, tab
from .comparators import read_culture
from .transfer_test import CELLS, PRIMARY, STRATA, difference

DRAWS = 5000


def reference():
    """Use the same array of reference labels as for the public GTPase comparisons."""
    parts = []
    for i, sample in enumerate(PUBLIC):
        x, obs, g, valid = load(sample)
        keep = (obs.n.between(500, 7500) & (obs.mt <= 0.15 * obs.counts)).to_numpy()
        # proxy_labels also requires 200 molecules assigned to panel genes.
        keep &= x.sum(axis=1).A1 >= 200
        with np.load(WORK / f"melanoma_{i}.npz") as z:
            label = z["label"]
            require(
                np.array_equal(obs.counts[keep], z["lib"]) and len(label) == keep.sum(),
                "Reference alignment",
            )
        x = x[keep]
        lib = obs.counts[keep].to_numpy()
        r = pd.DataFrame(index=g)
        for name in ["tumor", "endothelial", "myeloid", "matrix", "T", "mixed", "other_cells"]:
            which = label == name if name != "other_cells" else label != "tumor"
            src = x[which].sum(0).A1
            r[name] = div(src, lib[which].sum(), 1e6)
            r.loc[~r.index.isin(valid), name] = np.nan
        r["sample"] = sample
        parts.append(r.rename_axis("gene").reset_index())
    full = pd.concat(parts, ignore_index=True)
    mean = full.groupby("gene").mean(numeric_only=True)
    require(len(PUBLIC) == 6 and mean.tumor.notna().sum() > 3400, "Dissociated tumor panel")
    return full, mean


def learn():
    panel = loadtab("comparators").set_index("gene")
    t = read_culture()
    if isinstance(t, tuple):
        t = t[0]
    p = panel[panel.screen & panel.clean & panel.index.isin(t.index[t.mean(axis=1) > 0])].copy()
    files = [
        before("comparators"),
        before("culture_test"),
        before("transfer_test"),
        before("response_source", True),
    ]
    files.extend(before("melanoma_" + str(i), True) for i in range(6))
    ref, mean = reference()
    name = ROOT / "results/yummer/response/screen.tsv"
    screen = (
        pd.read_csv(name, sep="\t", keep_default_na=False, na_values=[""])
        .query("group=='all'")
        .set_index("gene")
        .loc[p.index]
    )
    p["abundance"] = p.tumor_s + p.tumor_r
    p["preference"] = p.abundance / (screen.s_count + screen.r_count)
    p["culture"] = t.loc[p.index].mean(1)
    p["bias"] = np.log2((1 + mean.tumor) / (1 + mean.other_cells))
    p["ref_tumor"] = mean.tumor
    p["ref_other"] = mean.other_cells
    p["myeloid"] = mean.myeloid
    p["endo"] = mean.endothelial
    require(p.preference.between(0, 1).all(), "Tumor RNA share")
    selected = loadtab("culture_projection")
    p["arm"] = selected.set_index("gene").arm.reindex(p.index).fillna("unused")
    n = len(p) // 10
    rank = p.sort_values("tumor", kind="stable")
    require(
        n == 250
        and rank.arm.iloc[:n].eq("low").all()
        and rank.arm.iloc[-n:].eq("high").all()
        and p.arm.ne("unused").sum() == 500,
        "Score membership",
    )
    links = [M / q / "receipt.json" for q in PUBLIC] + [HERE.parent / "response/refcheck/fit.py"]
    return p, ref, files + [name, *links]


def variants(p):
    yield "main", p
    for f in [0.05, 0.2]:
        rank = p.sort_values("tumor", kind="stable")
        n = int(f * len(rank))
        yield (
            str(int(100 * f)) + "pct",
            pd.concat([rank.iloc[:n].assign(arm="low"), rank.iloc[-n:].assign(arm="high")]),
        )
    for col in ["tumor_nuclear", "tumor_interior"]:
        yield col, p[(p[col] * p.tumor > 0)]
    yield "both_native", p[(p.tumor_nuclear * p.tumor > 0) & (p.tumor_interior * p.tumor > 0)]
    yield "tumor_rna", p[p.preference >= 0.70]
    yield "culture", p[p.culture >= p.culture.median()]
    yield "tumor_bias", p[p.bias > 0]
    yield "other_bias", p[p.bias <= 0]
    yield "shared", p[p.M4.notna() & p["Study#2"].notna()]
    yield "same_AR", p[(p.AR_vehicle * p.tumor > 0) & (p.AR_drug * p.tumor > 0)]
    yield "different_AR", p[~((p.AR_vehicle * p.tumor > 0) & (p.AR_drug * p.tumor > 0))]
    for chromosome in p.chrom.unique():
        yield "omit_" + chromosome, p[p.chrom != chromosome]


def arm(v, g):
    return v.index[v.arm == g]


def eval_block(y, case, p, block):
    rows = []
    for name, v in variants(p):
        available = y.columns.intersection(v.index)
        hi = available.intersection(arm(v, "high"))
        lo = available.intersection(arm(v, "low"))
        if min(len(hi), len(lo)) < 10:
            continue
        a = y.loc[:, hi].mean(axis=1).to_numpy()
        b = y.loc[:, lo].mean(axis=1).to_numpy()
        delta = difference(a - b, case)
        rows.append(
            {
                "block": block,
                "design": name,
                "n_high": len(hi),
                "n_low": len(lo),
                "high": difference(a, case),
                "low": difference(b, case),
                "delta": delta,
                "z": delta / np.std(a - b, ddof=1),
            }
        )
    return pd.DataFrame(rows)


def adjust(y, case, p, block):
    h = y.columns.intersection(arm(p, "high"))
    l = y.columns.intersection(arm(p, "low"))
    score = (y[h].mean(axis=1) - y[l].mean(axis=1)).to_numpy()
    cov = {}
    mods = CELLS | {k: MODULES[k] for k in ("IFN", "division", "glycolysis_hypoxia")}
    results = []
    for key, genes in mods.items():
        valid = y.columns.intersection(genes).difference(h.union(l))
        require(len(valid) >= 2, "Too few independent covariates")
        cov[key] = y[valid].mean(axis=1).to_numpy()
    for name in [
        "none",
        *cov,
        "pigment myeloid endothelial",
        "IFN division glycolysis_hypoxia",
        " ".join(cov),
    ]:
        keys = [] if name == "none" else name.split()
        x = np.column_stack([np.ones(len(y)), case, *[cov[k] for k in keys]])
        require(np.linalg.matrix_rank(x) == x.shape[1], "Collinear control")

        def fit(keep, x=x):
            return np.linalg.lstsq(x[keep], score[keep], rcond=None)[0][1]

        coef = fit(np.ones(len(y), bool))
        leave = [fit(np.arange(len(y)) != i) for i in range(len(y))]
        results.append(
            {
                "block": block,
                "terms": name,
                "n": len(x),
                "df": len(x) - x.shape[1],
                "delta": coef,
                "leave_min": min(leave),
                "leave_max": max(leave),
            }
        )
    return pd.DataFrame(results)


def matched(p):
    """Shuffle high, low and unused membership within fixed expression strata."""
    rng = np.random.default_rng(SEED + 2)
    rows = []
    values = p[STRATA].to_numpy()
    present = np.isfinite(values).astype(float)
    expression = np.nan_to_num(values)
    arms = (p.arm == "high").astype(int).values - (p.arm == "low").astype(int).values
    for keys in [
        "none",
        "abundance",
        "abundance preference",
        "abundance preference culture",
        "abundance preference culture bias",
    ]:
        bins = [np.zeros(len(p), int)]
        if keys != "none":
            for k in keys.split():
                bins.append(
                    pd.qcut(p[k], 4 if len(keys.split()) < 4 else 3, labels=False, duplicates="drop")
                    .fillna(-1)
                    .astype(int)
                    .to_numpy()
                )
        idx = np.unique(np.column_stack(bins), axis=0, return_inverse=True)[1].ravel()
        perm = np.broadcast_to(arms, (DRAWS + 1, len(p))).astype(np.int8)
        for j in np.unique(idx):
            sel = idx == j
            perm[1:, sel] = rng.permuted(perm[1:, sel], axis=1)
        require(np.all((perm == 1).sum(1) == 250) and np.all((perm == -1).sum(1) == 250), "Arm size")
        num = (perm == 1).astype(float)
        den = (perm == -1).astype(float)
        d = (num @ expression) / (num @ present) - (den @ expression) / (den @ present)
        for key, s in zip(STRATA, d.T, strict=True):
            lo, med, hi = np.quantile(s[1:], [0.025, 0.5, 0.975])
            rows.append(
                {
                    "block": key,
                    "terms": keys,
                    "bins": len(set(idx)),
                    "observed": s[0],
                    "lo": lo,
                    "median": med,
                    "hi": hi,
                    "draws": DRAWS,
                    "at_least": (s[1:] >= s[0]).sum(),
                }
            )
    return pd.DataFrame(rows)


def main():
    p, ref, paths = learn()
    meta = loadtab("response_origin").set_index("gsm")
    assets = {}
    for k in STRATA:
        m = meta[(meta.block == k) & meta.response.isin(PRIMARY)]
        case = m.response.eq("nonresponder").to_numpy()
        with np.load(WORK / ("bulk_M4.npz" if k == "M4" else "bulk_HGF.npz")) as z:
            y = pd.DataFrame(z["matrix"], index=z["gsm"], columns=z["genes"]).loc[m.index]
        p[k] = y[case].mean() - y[~case].mean()
        assets[k] = (y, case)
    results = pd.concat([eval_block(y, case, p, k) for k, (y, case) in assets.items()])
    controls = pd.concat([adjust(y, case, p, k) for k, (y, case) in assets.items()])
    trials = matched(p)
    primary = loadtab("transfer_bulk").query("gene=='local'").set_index("analysis").loc[STRATA]
    for subset in [
        results[results.design == "main"],
        controls[controls.terms == "none"],
        trials[trials.terms == "none"],
    ]:
        actual = subset.set_index("block").loc[STRATA]
        require(
            np.allclose(actual["delta" if "delta" in actual else "observed"], primary.raw),
            "Score replay",
        )
    ref = ref.merge(p[["arm"]], left_on="gene", right_index=True)
    summaries = ref.groupby(["sample", "arm"], as_index=False).mean(numeric_only=True)
    print(results[~results.design.str.startswith("omit")].round(3).to_string(index=False))
    print(trials.round(4).to_string(index=False))
    print(controls.round(3).to_string(index=False))
    cols = [
        "arm",
        "chrom",
        "tumor",
        "tumor_nuclear",
        "tumor_interior",
        "AR_vehicle",
        "AR_drug",
        "culture",
        "abundance",
        "preference",
        "ref_tumor",
        "ref_other",
        "bias",
        "myeloid",
        "endo",
        *STRATA,
    ]
    out = [
        tab("projection_tests", results),
        tab("projection_controls", controls),
        tab("projection_matched", trials),
        tab("projection_labels", summaries),
        tab("projection_attribution", p[cols].rename_axis("gene").reset_index()),
    ]
    finish(
        "projection",
        out,
        [
            Path(__file__),
            HERE / "projection_plan.json",
            HERE / "transfer_test.py",
            HERE / "comparators.py",
            *paths,
        ],
        n=len(p),
        arms=250,
        matched=DRAWS,
        reference=PUBLIC,
        note="Post hoc. Matched gene sets provide specificity checks, not additional biological samples.",
    )


if __name__ == "__main__":
    main()
