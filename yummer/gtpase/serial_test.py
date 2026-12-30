"""Prespecified transfer of the unchanged score to serial mouse melanoma biopsies."""

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require, sha

from .base import HERE, SEED, WORK, before, bh, finish, loadtab, tab
from .transfer_test import CELLS

PLAN = HERE / "serial_plan.json"
PIN = "a0e85d99b467ce670aa3a211265152ac936ac9da1c2f2f1e578b6f041967e969"
EXTRA = ["Cdc42", "Rhoj", "Rhoq", "Cdc42ep4", "Foxc2", "Ccl2", "Igf2bp1", "Has2", "Msln", "Ccr2"]
SIGNALS = ["local", *EXTRA, "wound/myeloid"]
CONTROLS = ["Ppia", "Tbp", "Ubc", "Hmbs", "Ywhaz", "Sdha", "Gusb"]


def signs(d):
    y = d.to_numpy()
    n = len(y)
    require(2 <= n <= 18 and np.isfinite(y).all(), "Incomplete pairs")
    w = 2 * ((np.arange(2**n, dtype=int)[:, None] >> np.arange(n)) & 1) - 1
    vals = w @ y / n
    observed = y.mean(axis=0)
    require(np.allclose(vals[-1], observed) and np.allclose(vals[0], -observed), "Observed flips")
    p = (np.abs(vals) >= np.abs(observed) - 1e-12).mean(0)
    loo = (y.sum(0) - y) / (n - 1)
    rng = np.random.default_rng(SEED)
    boot = y[rng.integers(0, n, size=(10000, n))].mean(axis=1)
    return pd.DataFrame(
        {
            "gene": d.columns,
            "n": n,
            "positive": (y > 0).sum(0),
            "effect": observed,
            "median": np.median(y, axis=0),
            "lo": np.quantile(boot, 0.025, axis=0),
            "hi": np.quantile(boot, 0.975, axis=0),
            "omit_min": loo.min(0),
            "omit_max": loo.max(0),
            "flips": len(vals),
            "p": p,
        }
    )


def score(x, proj):
    out = x[EXTRA].copy()
    for k in ["high", "low"]:
        genes = proj.gene[proj.arm == k]
        hit = x.columns.intersection(genes)
        require(len(hit) >= 0.75 * len(genes) and len(genes) == 250, "Coverage")
        out[k] = x[hit].mean(1)
    out["local"] = out.high - out.low
    for key, markers in CELLS.items():
        hit = x.columns.intersection(markers)
        require(len(hit) >= 3, "Marker coverage")
        out[key] = x[hit].mean(1)
    out["wound"] = x[["Acp5", "Egln3", "Fam20c"]].mean(1)
    out["wound/myeloid"] = out.wound - out.myeloid
    out["reference"] = x[x.columns.intersection(CONTROLS)].median(axis=1)
    return out


def pairs(values):
    a, b = [
        values[values.timepoint == phase].set_index("animal").sort_index() for phase in ["pre", "late"]
    ]
    require(a.index.is_unique and a.index.equals(b.index), "Pair key")
    return b.drop(columns="timepoint") - a.drop(columns="timepoint")


def main():
    require(sha(PLAN) == PIN, "Review the serial plan")
    deps = [before("serial_source", True), before("culture_test")]
    meta = loadtab("serial_origin").set_index("gsm")
    require(
        len(meta) == 34
        and meta.index.is_unique
        and meta.animal.nunique() == 17
        and meta.groupby("animal").timepoint.nunique().eq(2).all(),
        "Serial design",
    )
    proj = loadtab("culture_projection")
    with np.load(WORK / "serial_bulk.npz") as f:
        counts = pd.DataFrame(f["counts"], index=f["gsm"], columns=f["genes"]).loc[meta.index]
    require(
        counts.columns.is_unique and (counts.sum(1) <= meta.total + 1e-4).all(), "Assigned fragments"
    )
    depth = meta.total.values[:, None]
    y = np.log2(1 + counts / depth * 1e6)
    base = counts.loc[:, counts.min() > 0]
    center = np.exp(np.log(base).mean(axis=0))
    med = (base / center).median(axis=1)
    alt = np.log2(1 + counts.div(med, axis=0) * 1e6 / np.exp(np.log(depth).mean()))
    summaries = []
    samples = []
    diffs = []
    for name, x in [("CPM", y), ("median_ratio", alt)]:
        scorecard = meta[["animal", "timepoint"]].join(score(x, proj))
        d = pairs(scorecard)
        tests = signs(d[SIGNALS])
        tests["scale"] = name
        if name == "CPM":
            use = tests.gene.ne("local")
            require(use.sum() == 11, "Secondary checks")
            tests.loc[use, "q"] = bh(tests.loc[use, "p"])
        else:
            tests["p"] = np.nan
        summaries.append(tests)
        samples.append(scorecard.assign(scale=name).reset_index())
        diffs.append(d.assign(scale=name).reset_index())
    z = pd.concat(summaries, ignore_index=True)
    main = z.query("gene=='local' & scale=='CPM'").iloc[0]
    passed = main.effect > 0 and main.p < 0.05 and main.omit_min > 0
    print(z.round(5).to_string(index=False), passed)
    print(diffs[0][["high", "low", "reference", "myeloid", "pigment", "endothelial"]].mean())
    files = [
        tab("serial_tests", z),
        tab("serial_profiles", pd.concat(samples, ignore_index=True)),
        tab("serial_changes", pd.concat(diffs, ignore_index=True)),
    ]
    finish(
        "serial_test",
        files,
        [Path(__file__), HERE / "transfer_test.py", PLAN, *deps],
        success=bool(passed),
        genes=counts.shape[1],
        reference_genes=base.shape[1],
        high=proj.gene[proj.arm == "high"].isin(counts.columns).sum(),
        low=proj.gene[proj.arm == "low"].isin(counts.columns).sum(),
        scope="Observed change on exposure and time. No baseline response prediction. Serial whole tumors.",
    )


if __name__ == "__main__":
    main()
