"""Evaluate atlas-derived repair programs in an untouched study of 14 mice."""

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require

from .base import HERE, TARGETS, before, bh, finish, loadtab, tab
from .heldout import filename
from .repair import lists
from .replicate import CORE, allocations
from .wound_source import MOUSE


def profiles():
    meta = loadtab("wound_source")
    rows = []
    data = []
    common = None
    for i, r in enumerate(meta.itertuples()):
        with np.load(filename(i)) as a:
            g = pd.Index(a["genes"])
            if common is None:
                common = g
            require(g.equals(common), "Mismatch of external genes")
            for label, y in zip(a["groups"], a["counts"], strict=True):
                rows.append({"gsm": r.gsm, "group": label, "study": r.study, "day": r.day, "sex": r.sex})
                data.append(y)
    raw = np.stack(data)
    m = pd.DataFrame(rows)
    t = loadtab("validation_rates")
    keys = ["gsm", "study", "group", "day", "sex"]
    d = t[t.gene == "Cdc42"].set_index(keys).loc[pd.MultiIndex.from_frame(m[keys])]
    for k in TARGETS:
        q = t[t.gene == k].set_index(keys).loc[d.index]
        require(np.array_equal(q["count"], raw[:, g.get_loc(k)]), "Target sums changed")
    require(np.array_equal(raw.sum(axis=1), d.common), "External pseudobulk depth")
    m["cells"] = d.cells.to_numpy()
    m["common"] = d.common.to_numpy()
    y = np.log2(1 + raw * 1e6 / np.maximum(1, raw.sum(axis=1, keepdims=True)))
    return m, g, y


def test(m, y):
    """Columns can contain signed module scores or individual log CPMs."""
    day = m.day.to_numpy()
    sex = m.sex.to_numpy()
    w = allocations(sex, day)
    if w is None or min((day == 0).sum(), (day == 4).sum()) < 3:
        return None
    b = w @ y
    omit = []
    effects = []
    for s in ["Female", "Male"]:
        effects.append(y[(sex == s) & (day == 4)].mean(0) - y[(sex == s) & (day == 0)].mean(0))
    for j in range(len(day)):
        use = np.arange(len(day)) != j
        parts = [y[(day == d) & (sex == s) & use] for s in ["Female", "Male"] for d in [0, 4]]
        if all(len(v) > 0 for v in parts):
            omit.append(np.array([-0.5, 0.5, -0.5, 0.5]) @ np.stack([v.mean(0) for v in parts]))
    require(np.allclose(b[0], np.mean(effects, axis=0)) and len(omit) > 0, "Mouse test")
    return pd.DataFrame(
        {
            "n0": (day == 0).sum(),
            "n4": (day == 4).sum(),
            "female": effects[0],
            "male": effects[1],
            "delta": b[0],
            "p": (np.abs(b) >= np.abs(b[0]) - 1e-11).mean(axis=0),
            "permutations": len(b),
            "omit_min": np.min(omit, axis=0),
            "omit_max": np.max(omit, axis=0),
            "omitted": len(omit),
        }
    )


def run(full, m, g, y):
    sources = []
    trials = []
    genes = []
    for label, tag, u, d in lists(full):
        positive = g.get_indexer(u)
        negative = g.get_indexer(d)
        pos = positive[positive >= 0]
        neg = negative[negative >= 0]
        if min(len(pos), len(neg)) < 5 or len(pos) < 0.9 * len(u) or len(neg) < 0.9 * len(d):
            continue
        idx = m.group == label
        meta = m[idx].reset_index(drop=True).copy()
        dat = y[idx]
        keep = ((meta.study == MOUSE) & (meta.cells >= 10)).to_numpy()
        up = dat[:, pos].mean(axis=1)
        down = dat[:, neg].mean(axis=1)
        scores = up - down
        sources.append(meta.assign(panel=tag, up=up, down=down, score=scores).query("cells>0"))
        a = test(meta[keep], scores[keep, None])
        if a is None:
            continue
        trials.append(a.assign(lineage=label, panel=tag, up=len(pos), down=len(neg)))
        if tag == "20":
            sel = np.r_[pos, neg]
            r = test(meta[keep], dat[keep, :][:, sel])
            r["gene"] = g[sel]
            r["lineage"] = label
            genes.append(r)
    trials = pd.concat(trials, ignore_index=True)
    focus = trials.panel.eq("20")
    p = trials.loc[focus, "p"]
    require(len(p) <= len(CORE), "Test count")
    trials.loc[focus, "q"] = bh(np.r_[p.to_numpy(), np.ones(len(CORE) - len(p))])[: len(p)]
    detail = full[full.selected].merge(
        pd.concat(genes, ignore_index=True),
        how="left",
        on=["lineage", "gene"],
        suffixes=("_training", ""),
    )
    detail["q"] = bh(detail.p.fillna(1))
    detail["concordant"] = detail.delta * detail.direction > 0
    return pd.concat(sources, ignore_index=True), trials, detail


def main():
    deps = [before(k) for k in ["replicate", "repair"]] + [
        before(f"heldout_{i}", True) for i in range(20)
    ]
    m, g, y = profiles()
    full = loadtab("repair_training")
    sources, trials, genes = run(full, m, g, y)
    print(trials.round(4).to_string(index=False))
    print(
        genes.groupby("lineage").agg(
            n=("gene", "size"),
            evaluated=("p", "count"),
            same=("concordant", "sum"),
            low_q=("q", lambda s: (s < 0.05).sum()),
        )
    )
    print(genes.nsmallest(12, "p")[["lineage", "gene", "d4", "d7", "delta", "p", "q"]].round(3))
    files = [
        tab("external_programs", trials),
        tab("external_scores", sources),
        tab("external_genes", genes),
    ]
    finish(
        "external_repair",
        files,
        [Path(__file__), HERE / "repair_plan.json", HERE / "repair.py", HERE / "replicate.py", *deps],
        family=len(CORE),
        tests=len(genes),
    )


if __name__ == "__main__":
    main()
