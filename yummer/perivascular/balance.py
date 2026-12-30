"""Equalize spatial and molecular support across sections and check prior field pairs."""

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv

from ..core import OUT, SAMPLES
from .base import BANDS, HERE, RESULTS, WORK, prior, save, setup
from .matching import by_stratum
from .state import columns_for

SPECS = (
    "distance",
    "background",
    "primary",
    "guard",
    "size",
    "stress",
    "high",
    "rare200",
    "rare400",
    "fine",
)
STUDY = OUT / "tumor"


def between(t, case, band):
    on = t.guard if case == "guard" else t.tumor
    lib = {"rare200": 200, "rare400": 400}.get(case, 0)
    use = on & (t.background >= 50) & (t.depth >= lib)
    if band != "all":
        use &= t.band == BANDS.index(band)
    if case == "high":
        use &= t.glycolysis_hypoxia_pct > 0
    x = t[use]
    keys = [np.ceil(x.wall / (2 if case == "fine" else 5))]
    if case != "distance":
        keys.append(x.background // (50 if case == "fine" else 100))
    if case not in ("distance", "background"):
        keys.extend(
            [np.searchsorted([50, 80, 120, 180], x.area), np.searchsorted([50, 100, 200, 400], x.edge)]
        )
    if case == "size":
        keys.append(np.searchsorted([1, 3, 6], x.source))
    if case == "stress":
        keys.append(np.searchsorted([0, 2, 5, 9, 15, 29], x.stress_counts))
    cols, y, z = columns_for(x, lib)
    r = x.resistant.to_numpy()
    rec = by_stratum(keys, r, y, z, None)
    if rec is None:
        return None
    obs, right, left = rec
    w = obs["weight"]
    out = pd.DataFrame(cols, columns=["marker", "unit"])
    out["case"] = case
    out["band"] = band
    out["strata"] = len(w)
    for side, matrix, n, av in [("s", left, obs["zero"], (~r).sum()), ("r", right, obs["one"], r.sum())]:
        out[side + "_available"] = av
        out[side + "_n"] = n.sum()
        out[side + "_ess"] = w.sum() ** 2 / (w**2 / n).sum()
        out[side] = w @ matrix / w.sum()
    out["delta"] = out.r - out.s
    require(np.isfinite(out.delta).all(), "Comparison invalid")
    return out


def placed(pairs, ledgers):
    rows = []
    for scenario, table in pairs.groupby("scenario"):
        matched = []
        for k, t in zip(("s", "r"), ledgers, strict=True):
            ids = table[k + "_row"] * 1000 + table[k + "_col"]
            area = t.groupby("field").area.sum()
            require(ids.is_unique and np.array_equal(area.loc[ids], table[k + "_area"]), "Field support")
            a = t[t.field.isin(ids)].copy()
            a["pair"] = a.field.map(dict(zip(ids, table["rank"], strict=True)))
            matched.append(a)
        for band in ["all", *BANDS, "gradient"]:
            use = [b for b in ("near", "outer")] if band == "gradient" else [band]
            arr = []
            for df in matched:
                vals = []
                for b in use:
                    d = (
                        (df if b == "all" else df.loc[df.band == b])
                        .groupby("pair")
                        .sum(numeric_only=True)
                    )
                    cols = {}
                    for g in ["division", "glycolysis_hypoxia", "IFN", "Ccl2", "joint", "Igf2bp1"]:
                        cols[g + "_pct"] = 100 * d["tumor_" + g + "_positive"] / d.tumor
                        if g != "joint":
                            cols[g + "_RNA"] = 1e4 * d["tumor_" + g + "_molecules"] / d.tumor_depth
                    vals.append(pd.DataFrame(cols).loc[d.tumor >= 10])
                arr.append(vals[0] if len(vals) == 1 else (vals[0] - vals[1]).dropna())
            ids = arr[0].index.intersection(arr[1].index)
            if not len(ids):
                continue
            p, q = [a.loc[ids] for a in arr]
            for mark in p.columns:
                delta = q[mark] - p[mark]
                m, u = mark.rsplit("_", 1)
                rows.append(
                    {
                        "scenario": scenario,
                        "available": len(table),
                        "band": band,
                        "pairs": len(ids),
                        "marker": m,
                        "unit": u,
                        "s": p[mark].mean(),
                        "r": q[mark].mean(),
                        "delta": delta.mean(),
                        "positive": (delta > 0).sum(),
                        "negative": (delta < 0).sum(),
                        "median": delta.median(),
                        "minimum": delta.min(),
                        "maximum": delta.max(),
                    }
                )
    return pd.DataFrame(rows)


def combined():
    data = []
    for name in SAMPLES:
        with np.load(WORK / name / "local.npz") as z:
            data.append((z["labels"], z["draw"]))
    require(np.array_equal(data[0][0], data[1][0]), "Alignment")
    z = data[1][1] - data[0][1]
    tab = pd.DataFrame([k.split("/") for k in data[0][0]], columns=["group", "marker", "unit"])
    tab["lo"], tab["hi"] = np.quantile(z, [0.025, 0.975], axis=0)
    tmp = []
    for n, k in zip(SAMPLES, ("s", "r"), strict=True):
        f = pd.read_csv(RESULTS / n / "local.tsv", sep="\t")
        tmp.append(f.set_index(["group", "marker", "unit", "case"]).add_prefix(k + "_"))
    d = tmp[0].join(tmp[1], how="inner").reset_index()
    d["change"] = d.r_delta - d.s_delta
    tab["case"] = "primary"
    out = d.merge(tab, how="left", on=["group", "marker", "unit", "case"], validate="1:1")
    require(np.array_equal(out["case"] == "primary", out.lo.notna()), "Missing interval")
    return out


def main():
    setup()
    pairs = STUDY / "pairs.tsv"
    require(readj(STUDY / "pairs.json")["files"]["pairs.tsv"] == sha(pairs), "Earlier matches")
    inputs = [
        pairs,
        STUDY / "pairs.json",
        HERE.parent / "tumor/pairs.py",
        HERE / "state.py",
        HERE / "matching.py",
        HERE / "challenge.json",
    ]
    data, ledgers, cache = [], [], []
    for n in SAMPLES:
        inputs.extend(prior(k, n) for k in ("state", "local", "measure"))
        p = WORK / n / "state.parquet"
        cache.extend([p, WORK / n / "local.npz"])
        f = pd.read_parquet(p)
        f["resistant"] = n == SAMPLES[1]
        data.append(f)
        ledgers.append(pd.read_csv(RESULTS / n / "ledger.tsv", sep="\t"))
    pooled = pd.concat(data, ignore_index=True)
    tab = pd.concat(
        [between(pooled, case, band) for case in SPECS for band in ["all", *BANDS]], ignore_index=True
    )
    seen = placed(pd.read_csv(pairs, sep="\t"), ledgers)
    print(
        tab.query("band in ['near','outer','all'] and marker=='division' and unit!='RNA'")[
            ["case", "band", "unit", "s_n", "r_n", "s", "r", "delta"]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        seen.query("scenario=='rna' and marker=='division' and unit=='pct'")
        .round(2)
        .to_string(index=False)
    )
    files = []
    for filename, d in [("balance", tab), ("paired", seen), ("local", combined())]:
        p = RESULTS / (filename + ".tsv")
        tsv(d, p)
        files.append(p)
    save("balance", files, inputs, cache=cache)


if __name__ == "__main__":
    main()
