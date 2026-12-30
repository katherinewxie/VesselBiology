"""Compare signed changes between mouse melanoma systems without pooling assays."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from arborst.common import require, sha

from ..response import external, stimulation
from ..response.base import BASE as RESPONSE
from ..response.base import GATES, MODULES
from .base import HERE, PANEL, TARGETS, before, div, finish, loadtab, tab
from .references import BASE, CULTURE, PIN

ARMS = ["P.DMSO", "P.D.T", "AR.DMSO", "AR.D.T"]
CULTURE_PAIRS = {"AR_vehicle": (0, 2), "AR_drug": (1, 3), "drug_parent": (0, 1), "drug_AR": (2, 3)}
FEATURES = [
    "Rhoj",
    "Cdc42",
    "Rhoq",
    "Cdc42ep4",
    "Foxc2",
    "Efnb2",
    "Notch4",
    "Igf2bp1",
    "Pak1",
    "Axl",
    "Met",
    "Bad",
    "Mki67",
    "Ccl2",
]


def spatial():
    path = RESPONSE / "screen.tsv"
    gpath = RESPONSE / "pathways/genome.tsv"
    a = pd.read_csv(path, sep="\t").query("group=='tumor'").set_index("gene")
    ref = pd.read_csv(gpath, sep="\t")
    ref = ref.loc[~ref.gene.duplicated(keep=False)].set_index("gene")
    x = pd.DataFrame(index=a.index)
    x["screen"] = a.screen
    x["chrom"] = ref.chrom.reindex(a.index).fillna("other")
    x["mid"] = ref.mid.reindex(a.index)
    d = {}
    for side in "SR":
        frame = loadtab("native_" + side).set_index("gene").reindex(a.index)
        require(np.array_equal(frame.tumor, a[side.lower() + "_count"]), "Tumor count disagreement")
        d[side] = frame
    for name in ["tumor", "tumor_nuclear", "tumor_interior"]:
        s, r = [d[k][name] for k in "SR"]
        x[name + "_s"] = s
        x[name + "_r"] = r
        rate = div(r / r.sum(), s / s.sum())
        x[name] = np.log2(np.where(rate > 0, rate, np.nan))
    require(
        len(a) == 5006
        and np.allclose(x.tumor[a.screen], np.log2(a.fold[a.screen]))
        and np.array_equal(
            a.screen,
            (x[["tumor_s", "tumor_r"]].min(axis=1) >= 20)
            & (x[["tumor_s", "tumor_r"]].max(axis=1) >= 500),
        ),
        "Panel changed",
    )
    x["rank_low"] = x.tumor.where(x.screen).rank(method="min")
    x["rank_high"] = x.tumor.where(x.screen).rank(method="min", ascending=False)
    gate = {g for entry in GATES.values() for g in entry["genes"].split()}
    cycles = set().union(
        *(MODULES[k] for k in ("division", "synthesis", "IFN", "processing", "chemo_T"))
    )
    x["clean"] = ~x.index.isin(gate | cycles | set(PANEL))
    return x, [path, gpath]


def read_culture():
    f = BASE / CULTURE
    require(sha(f) == PIN[CULTURE], "Culture file changed")
    t = pd.read_csv(f).set_index("SYMBOL")
    t = t[t.index.notna() & ~t.index.duplicated(keep=False)].iloc[:, -12:].astype(float)
    require(
        t.columns.tolist() == [a + "." + str(i) for a in ARMS for i in [1, 2, 3]]
        and np.isfinite(t.values).all(),
        "Invalid culture expression groups",
    )
    return t


def delta(a, b):
    # All pairwise replicate contrasts, and leaving one library out at a time.
    a, b = np.asarray(a), np.asarray(b)
    pairs = b[:, :, None] - a[:, None, :]
    omit = np.column_stack(
        [
            b.mean(1, keepdims=True) - (a.sum(1, keepdims=True) - a) / (a.shape[1] - 1),
            (b.sum(1, keepdims=True) - b) / (b.shape[1] - 1) - a.mean(1, keepdims=True),
        ]
    )
    d = pairs.mean(axis=(1, 2))
    require(np.allclose(d, omit.mean(1)), "Omission identity")
    return pd.DataFrame(
        {
            "left": a.mean(1),
            "right": b.mean(1),
            "delta": d,
            "higher": (pairs > 0).sum((1, 2)),
            "ties": (pairs == 0).sum((1, 2)),
            "comparisons": a.shape[1] * b.shape[1],
            "omit_min": omit.min(1),
            "omit_max": omit.max(1),
        }
    )


def systems():
    paths = [BASE / CULTURE, Path(external.__file__), Path(stimulation.__file__)]
    results = {}
    selected = []

    def add(tag, left, right, good):
        require(left.index.is_unique and left.index.equals(right.index), "Ambiguous symbol")
        d = delta(left, right).set_axis(left.index, axis=0)
        d["supported"] = good
        results[tag] = (d.delta, d.supported)
        picked = d[d.index.isin(PANEL)].copy()
        picked["comparison"] = tag
        selected.append(picked.rename_axis("gene").reset_index())

    t = read_culture()
    for tag, (i, j) in CULTURE_PAIRS.items():
        left, right = t.iloc[:, i * 3 : (i + 1) * 3], t.iloc[:, j * 3 : (j + 1) * 3]
        add(tag, left, right, pd.concat([left, right], axis=1).mean(axis=1) > 0)
    p = stimulation.fetch()
    paths.extend(p)
    raw, design = stimulation.read(*p)
    y = np.log2(1 + raw.div(design.size_factor, axis=1))
    for x in ["IFNb", "IFNg"]:
        left, right = design.group.eq("NS"), design.group.eq(x)
        add(x, y.loc[:, left], y.loc[:, right], raw.loc[:, left | right].sum(axis=1) >= 30)
    soft, book = external.sources()
    paths.extend([soft, book])
    raw = external.table(book)
    stages, _ = external.headings(soft, raw.columns)
    y = np.log2(1 + raw)
    for left in ["regression", "vehicle"]:
        i, j = stages[left], stages["progression"]
        add("progression_" + left, y[i], y[j], (raw[i + j] >= 1).sum(1) >= 3)
    knockout = loadtab("ko_genes").query("unique_symbol").set_index("gene")
    results["global_KO"] = (knockout.log2, knockout.tested)
    clones = loadtab("clone_contrasts").dropna(subset=["gene"])
    for (history, day), z in clones.groupby(["history", "day"]):
        z = z[~z.gene.duplicated(keep=False)].set_index("gene")
        results[f"clone_{history}_d{day}"] = (z.delta, z.supported)
    return (
        results,
        paths,
        pd.concat(selected, ignore_index=True),
        t[t.index.isin(PANEL)].rename_axis("gene").reset_index(),
    )


def concordance(x, tags):
    stats = []
    for k in tags:
        pairs = x.screen & x[k + "_ok"] & x[k].notna()
        for subset in ["shared", "clean", "strong", "nuclear", "interior", "paired"]:
            use = pairs.copy()
            col = "tumor"
            if subset == "clean":
                use &= x.clean
            if subset == "strong":
                use &= x[["tumor_s", "tumor_r"]].min(1) >= 500
            if subset in ["nuclear", "interior"]:
                col += "_" + subset
                use &= x[[col + "_s", col + "_r"]].min(1) >= 20
            if subset == "paired":
                # The same genes in all four line and acute culture contrasts.
                use &= x[[j + "_ok" for j in CULTURE_PAIRS]].all(axis=1)
            a = x[use]
            if len(a) < 20:
                continue
            omit = [
                spearmanr(z[col], z[k]).statistic
                for chrom in sorted(a.chrom.dropna().unique())
                if chrom != "other"
                for z in [a[a.chrom != chrom]]
            ]
            stats.append(
                {
                    "comparison": k,
                    "subset": subset,
                    "n": len(a),
                    "rho": spearmanr(a[col], a[k]).statistic,
                    "agreement": (a[col] * a[k] > 0).mean(),
                    "zero": (a[k] == 0).sum(),
                    "chrom_min": min(omit),
                    "chrom_max": max(omit),
                }
            )
    return pd.DataFrame(stats)


def main():
    deps = [before(t) for t in ["native_S", "native_R", "references", "knockout", "clones", "spatial"]]
    local, paths = spatial()
    d, p, small, cell = systems()
    genes = local.index.union(pd.Index(PANEL), sort=False)
    panel = local.reindex(genes)
    panel[["screen", "clean"]] = panel[["screen", "clean"]].eq(True)
    for tag, (vals, good) in d.items():
        require(vals.index.is_unique, "Multiple public genes")
        panel[tag] = vals.reindex(genes)
        panel[tag + "_ok"] = good.reindex(genes, fill_value=False).astype(bool)
    require(panel.loc[TARGETS, list(d)].notna().all().all(), "Missing target")
    effect = concordance(panel, d)
    # Directional screen in line-matched comparisons. Show results when the
    # direction agrees in both exposures and every native restriction.
    ok = panel.screen & panel.AR_vehicle_ok & panel.AR_drug_ok
    cores = ["tumor", "tumor_nuclear", "tumor_interior", "AR_vehicle", "AR_drug"]
    w = panel.loc[ok, cores]
    panel["repeated"] = (w.min(1) > 0) | (w.max(1) < 0)
    panel["min_magnitude"] = w.abs().min(1)
    panel["acute_parent_same"] = (panel.drug_parent * panel.tumor > 0) & panel.drug_parent_ok
    panel["acute_ar_same"] = (panel.drug_AR * panel.tumor > 0) & panel.drug_AR_ok
    print("screen", panel.screen.sum(), "cell line", ok.sum(), "repeated", panel.repeated.sum())
    print(panel.loc[FEATURES, ["tumor", "rank_low", "rank_high", *d]].round(3).to_string())
    print(effect.pivot(index="comparison", columns="subset", values="rho").round(3))
    print(panel[panel.repeated.eq(True)].nlargest(15, "min_magnitude")[cores].round(2))
    files = [
        tab("comparators", panel.rename_axis("gene").reset_index()),
        tab("concordance", effect),
        tab("model_deltas", small),
        tab("culture_samples", cell),
    ]
    finish(
        "comparators",
        files,
        [Path(__file__), HERE / "references.py", HERE / "followup.json", *deps, *paths, *p],
        screen=panel.screen.sum(),
        n_culture=ok.sum(),
        repeated=panel.repeated.sum(),
        comparisons=list(d),
        expression="PV1 as supplied. IFN log2(1 + size corrected counts). Progression log2(1 + FPKM). See original receipts for other models.",
    )


if __name__ == "__main__":
    main()
