"""Scan the 5,006 panel genes for changes in their near-to-outer relationship."""

import numpy as np
import pandas as pd

from arborst.common import require, tsv

from ..core import SAMPLES
from ..response.base import MODULES, ratio
from .base import HERE, RESPONSE, RESULTS, prior, sample, save, setup
from .data import load
from .local import design
from .matching import overlap


def weights(keys, near, lib):
    """Weights for a sum of stratum-specific RNA rates, evaluated for every gene."""
    obs = overlap(keys, near)
    require(obs is not None, "Empty matched support")
    w = obs["weight"]
    weight = w / w.sum()
    for label in [True, False]:
        use = obs["side"] == label
        s = obs["id"][use]
        pick = np.flatnonzero(obs["used"])[use]
        den = np.bincount(s, weights=lib[pick])
        out = np.zeros(len(lib))
        out[pick] = 1e4 * weight[s] / den[s]
        require(np.isclose(out @ lib, 1e4), "Exposure sum")
        yield out


def analyze(name):
    a = load(name)
    c = a.c
    out = RESULTS / name
    groups = a.groups()
    reads = []
    for label in ["tumor", "myeloid", "all"]:
        table = pd.DataFrame({"gene": a.genes, "group": label})
        for side, within in [
            ("near", c.wall_um <= 25),
            ("outer", (c.wall_um > 50) & (c.wall_um <= 100)),
        ]:
            chosen = c.region.to_numpy() & groups[label] & within.to_numpy()
            vals = np.asarray(a.x[chosen].sum(0)).ravel()
            den = c.depth.to_numpy()[chosen].sum()
            require(vals.sum() == den, "RNA ledger")
            table[side + "_count"] = vals
            table[side + "_depth"] = den
            table[side] = vals * 1e4 / den
        if label != "all":
            for method in ["primary", "field", "guard", "multi", "clean"]:
                chosen, keys, inside, _ = design(a, method, label)
                W = np.stack(list(weights(keys, inside, c.depth.to_numpy()[chosen])))
                first, other = (a.x[chosen].T @ W.T).T
                for band, values in (("near", first), ("outer", other)):
                    table[f"{method}_{band}"] = values
        reads.append(table)
    target = out / "panel.tsv"
    tsv(pd.concat(reads, ignore_index=True), target)
    save(
        "expression",
        [target],
        [*a.sources, HERE / "followup.json", HERE / "local.py", HERE / "matching.py"],
        name,
        a.cache,
        rows=3 * len(a.genes),
    )


def signatures():
    f = RESPONSE / "pathways/followup.tsv"
    df = pd.read_csv(f, sep="\t").query("stratum=='tumor'").set_index("set")
    f2 = RESPONSE / "stim_members.tsv"
    gamma = pd.read_csv(f2, sep="\t").query("cutoff==2 and list=='gamma'")
    sets = {
        k: df.loc[k, "genes"].split()
        for k in ["induced_strict", "induced_both", "mitosis", "repressed_both"]
    }
    sets["gamma"] = list(gamma.gene)
    sets.update({k: MODULES[k] for k in ["division", "glycolysis_hypoxia", "IFN", "synthesis"]})
    require(len(sets["gamma"]) == 57 and len(sets["induced_strict"]) == 52, "Signature input")
    require(
        not set(sets["mitosis"]) & set(sets["division"] + sets["synthesis"]),
        "Overlapping cell cycle tests",
    )
    return sets, [f, f2]


def screen():
    setup()
    src = [prior("expression", name) for name in SAMPLES]
    paths = [RESULTS / n / "panel.tsv" for n in SAMPLES]
    a, b = [pd.read_csv(p, sep="\t").set_index(["group", "gene"], verify_integrity=True) for p in paths]
    require(a.index.equals(b.index), "Gene index")
    combined = a.add_prefix("s_").join(b.add_prefix("r_"))
    okay = np.ones(len(combined), bool)
    for z in (a, b):
        okay &= (z.near_count >= 20) & (z.outer_count >= 20) & (z.near_count + z.outer_count >= 100)
    combined["eligible"] = okay
    for prefix in ("", "primary_", "field_", "guard_", "multi_", "clean_"):
        first, other = prefix + "near", prefix + "outer"
        for side, z in (("s", a), ("r", b)):
            combined[side + "_" + prefix + "gradient"] = z[first] - z[other]
        change = ratio(
            b[first].to_numpy() * a[other].to_numpy(), a[first].to_numpy() * b[other].to_numpy()
        )
        combined[prefix + "ratio"] = np.where(okay, change, np.nan)
        combined[prefix + "interaction"] = (
            combined["r_" + prefix + "gradient"] - combined["s_" + prefix + "gradient"]
        )
    combined = combined.reset_index()
    for ascending, tag in [(False, "rank_up"), (True, "rank_down")]:
        combined[tag] = (
            combined.groupby("group").ratio.rank(method="min", ascending=ascending).astype("Int64")
        )
    tsv(combined, RESULTS / "screen.tsv")
    pools, files = signatures()
    d = combined[combined.group == "tumor"].set_index("gene")
    for label in ["tumor", "myeloid"]:
        t = combined.query("eligible and group==@label").sort_values("ratio")
        print(label, len(t), t.head(8).gene.to_list(), t.tail(8).gene.to_list())
    rows = []
    for panel, names in pools.items():
        require(
            set(names).issubset(d.index) and len(names) == len(set(names)),
            "Unmeasured or repeated targets",
        )
        g = d.loc[names]
        for method in ["pooled", "primary", "guard", "multi", "clean"]:
            pre = "" if method == "pooled" else method + "_"
            ds = g["s_" + pre + "gradient"].to_numpy()
            dr = g["r_" + pre + "gradient"].to_numpy()
            gap = dr - ds
            drop = gap.sum() - gap
            row = {
                "panel": panel,
                "method": method,
                "n": len(names),
                "s_up": int((ds > 0).sum()),
                "r_up": int((dr > 0).sum()),
                "positive": int((gap > 0).sum()),
                "negative": int((gap < 0).sum()),
                "delta": gap.sum(),
                "drop_min": drop.min(),
                "drop_max": drop.max(),
                "genes": " ".join(sorted(names)),
            }
            for side in ["s", "r"]:
                n = g[f"{side}_{pre}near"]
                o = g[f"{side}_{pre}outer"]
                row[side + "_near"] = n.sum()
                row[side + "_outer"] = o.sum()
                row[side + "_median_log2"] = np.median(np.log2((n + 0.05) / (o + 0.05)))
            rows.append(row)
    tab = pd.DataFrame(rows)
    tsv(tab, RESULTS / "panels.tsv")
    print(tab.query("method=='primary'").drop(columns="genes").round(2).to_string(index=False))
    outputs = [RESULTS / "screen.tsv", RESULTS / "panels.tsv"]
    save(
        "expression",
        outputs,
        [*src, *paths, *files, HERE / "data.py", HERE / "followup.json"],
        groups=len(combined) // 5006,
        signatures=len(pools),
        eligible=int(okay.sum()),
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["summarize"]:
        screen()
    else:
        analyze(sample())
