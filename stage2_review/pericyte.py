"""Cross-check the archived mural tables against native counts and the exact source formulas.

Only compare already reported rows at their published precision. No new
clinical contrast or estimate is requested, retained or released.
"""

import argparse
import os

import numpy as np
import pandas as pd

from arborst.common import now, readj, require, sha, writej

from . import atlas, groups, lock, regions, replay, screen, statistics
from .sources import CACHE, LOG, OUT, roster

DIR = CACHE / "pericyte"
PROGRAMS = {
    "contractile": ["ADRA2B", "ADRA2A", "RRAD", "NOTCH3", "KCNJ8", "ABCC9", "RGS5"],
    "matrix": ["COL4A1", "COL4A2", "EGFL6", "ECEL1", "LOXL2", "TDO2"],
}
NAMES = sorted({"CCL26"} | {gene for items in PROGRAMS.values() for gene in items})
CHECK = NAMES + ["IL13", "IL4R"]
KEYS = ["total", *CHECK]
STATES = {
    "L-NL": (["L"], ["NL", "NL_res"]),
    "Post-L": (["W12", "W8"], ["L"]),
    "Post-NL": (["W12", "W8"], ["NL", "NL_res"]),
    "PastL-Never": (["PastL", "NL_res"], ["Never"]),
}


def run(index):
    lock.verify()
    os.umask(0o077)
    DIR.mkdir(parents=True, exist_ok=True)
    for r in atlas.rows()[index::10]:
        sid = r["sid"]
        c = replay.cells(sid, regions.OTHER)
        d = c[regions.selected(c)].copy()
        d["band"] = pd.cut(d.depth, [0, 100, 200, 400, 800], labels=False).fillna(9).astype(int)
        d["away"] = (d.tdist > 15) | ((d.broad == "T").sum() <= 1)
        d["cells"] = 1
        d["type"] = d.broad.astype(str)
        d["subtype"] = np.where(d.broad == "Pericyte", d.fine.astype(str), "other")
        sums = d.groupby(["type", "subtype", "away", "band"])[["cells", *KEYS]].sum()
        dest = DIR / f"{sid}.parquet"
        sums.reset_index().to_parquet(dest, index=False)
        writej(dest.with_suffix(".json"), {"job": os.getenv("SLURM_ARRAY_JOB_ID"), "sha": sha(dest)})
        print(sid, len(sums), flush=True)


def compare_rows(name, frame):
    reported = screen.table(name).set_index(frame.index.name).sort_index()
    frame = frame.sort_index()
    require(frame.index.is_unique and frame.index.equals(reported.index), "Missing or duplicate " + name)
    for key in frame:
        require(statistics.rounded(frame[key], reported[key]), f"Mismatch {name} {key}")
    return len(reported)


def fields(v):
    v = np.asarray(v, float)
    require(len(v) >= 2 and np.isfinite(v).all(), "Wrong support")
    loo = (v.sum() - v) / (len(v) - 1)
    lo, hi = np.percentile(v[statistics.draws(len(v), 10000, 5306)].mean(1), [2.5, 97.5])
    return {
        "n": len(v),
        "pos": int((v > 0).sum()),
        "mean": v.mean(),
        "lo": lo,
        "hi": hi,
        "p_flip": statistics.flip(v),
        "loo_min": loo.min(),
        "loo_max": loo.max(),
    }


def check_values(v, record):
    """Check one existing row. Do not emit paired data."""
    for key, w in fields(v).items():
        if hasattr(record, key):
            require(
                statistics.rounded(w, getattr(record, key)),
                "Mismatched " + key + " for " + record.feature + " " + record.contrast,
            )


def paired(values, meta, contrast):
    s = meta.loc[values.index]
    arms = [values[s.state.isin(states)].groupby(s.donor).mean() for states in STATES[contrast]]
    return (arms[0] - arms[1]).dropna().sort_index()


def subset_values(z, row, which):
    d = which.reindex(z.index)
    use = {
        "all": np.ones(len(z), bool),
        "AD": d == "AD",
        "PSO": d == "PSO",
        "no holds, no BK27": ~z.index.isin(["BK21", "BK22", "BK25", "BK27"]),
        "AD dupilumab": (d == "AD") & (z.index != "BK27"),
    }
    return z.loc[use[row.subset], row.feature].dropna()


def source(primary):
    frame = (
        primary.groupby("type")[["total", "CCL26", "ADRA2B"]].sum().rename(columns={"total": "counts"})
    )
    for g in ("CCL26", "ADRA2B"):
        frame[g + "_share"] = frame[g] / frame[g].sum()
    frame["CCL26_cp10k"] = 10000 * frame.CCL26 / frame.counts
    return compare_rows("claims_sources", frame)


def per_sample(data, s, records):
    vals = data.groupby("sid")[["total", "cells", *NAMES]].sum()
    vals = vals[vals.cells >= 50]
    x = np.log2((vals[NAMES] + 0.5).div(vals.total + 1, axis=0) * 10000)
    scores = []
    for _, u in x.groupby(s.cohort):
        u = u.copy()
        for name, genes in PROGRAMS.items():
            u[name] = (u[genes] - u[genes].mean()).mean(axis=1)
        scores.append(u)
    x = pd.concat(scores)
    n = compare_rows("claims_pericyte_samples", x.assign(cells=vals.cells, counts=vals.total))
    which = s.groupby("donor").disease.first()
    for (cohort, contrast), choices in records.groupby(["cohort", "contrast"]):
        z = paired(x.loc[s.loc[x.index, "cohort"] == cohort], s, contrast)
        for row in choices.itertuples():
            check_values(subset_values(z, row, which), row)
    return n


def il13(primary):
    vals = primary[primary.band < 4].groupby(["type", "sid"])[["total", "cells", "IL13", "CCL26"]].sum()
    v = vals[vals.cells >= 50]
    t, p = v.loc["T"], v.loc["Pericyte"]
    common = t.index.intersection(p.index)
    rates = pd.DataFrame(
        {
            "IL13 in T": np.log2((t.IL13 + 0.5) * 10000 / t.total),
            "CCL26 in pericytes": np.log2((p.CCL26 + 0.5) * 10000 / p.total),
        }
    )
    return compare_rows("claims_il13", rates.loc[common])


def floors(x, y):
    """Calculate positive float64 correction and emulate the source's signed 32-bit wrap.

    Return the legacy correction only for checking the pinned records. It can
    be negative, so it must never enter the exploratory tissue measurements.
    """
    x, y = np.asarray(x, np.int64), np.asarray(y, np.int64)
    require(
        x.shape == y.shape and (x > 0).all() and (y > 0).all() and max(x.max(), y.max()) < 2**31,
        "Invalid exposure",
    )
    product = x * y
    wrapped = (product + 2**31) % 2**32 - 2**31
    total = x + y
    scale = 0.5 / total.sum()
    safe = scale * ((x.astype(float) / total) * y).sum()
    legacy = scale * (wrapped / total).sum()
    return safe, legacy, int((product != wrapped).sum())


def matched(q, s, contrast):
    """Two parallel checks. Reject original rows affected by an invalid half-count."""
    data = q.join(s[["donor", "state"]], on="sid")
    a, b = STATES[contrast]
    data = data[data.state.isin(a + b)].copy()
    data["high"] = data.state.isin(a)
    safe, legacy = {}, {}
    qc = {"products": 0, "wrapped": 0, "floors": 0, "negative": 0, "invalid_log": 0}
    for donor, frame in data.groupby("donor"):
        tab = frame.groupby(["high", "band"])[KEYS].sum().reset_index()
        tab = tab[(tab.total > 0) & (tab.groupby("band").high.transform("size") == 2)]
        if tab.empty:
            continue
        v = groups.contrasts(
            tab[CHECK].to_numpy(float),
            tab.total.to_numpy(float),
            pd.factorize(tab.band)[0],
            tab.high.to_numpy(int),
        )
        high, low = [tab[tab.high == h] for h in (True, False)]
        require(np.array_equal(high.band, low.band), "Unmatched bands")
        x, y = high.total.to_numpy(), low.total.to_numpy()
        proper, old, n = floors(x, y)
        qc["products"] += len(x)
        qc["wrapped"] += n
        qc["floors"] += 1
        qc["negative"] += int(old < 0)
        top = (y / (x + y)) @ high[CHECK].to_numpy(float)
        bottom = (x / (x + y)) @ low[CHECK].to_numpy(float)
        require(
            np.allclose(np.log2((top + proper) / (bottom + proper)), v[0], rtol=0, atol=1e-11),
            "Independent estimator failed",
        )
        safe[donor] = v[0]
        with np.errstate(invalid="ignore"):
            legacy[donor] = np.log2((top + old) / (bottom + old))
        qc["invalid_log"] += int(np.isnan(legacy[donor]).sum())

    def unroll(out):
        z = pd.DataFrame.from_dict(out, orient="index", columns=CHECK)
        for k, genes in PROGRAMS.items():
            z[k] = z[genes].mean(axis=1)
        z["contractile without ADRA2B"] = z[PROGRAMS["contractile"][1:]].mean(1)
        return z.sort_index()

    return unroll(safe), unroll(legacy), qc


def audit_matched(v, s, weighted, which):
    rows = []
    for (label, contrast), choices in weighted.groupby(["cells", "contrast"]):
        subset = v if label == "all pericytes" else v[v.away]
        subset = subset[subset.groupby("sid").cells.transform("sum") >= 50]
        z, old, qc = matched(subset, s, contrast)
        qc.update(
            rows=len(choices),
            different=0,
            changed_mean=0,
            sign_count=0,
            direction=0,
            support=0,
            p_flip=0,
            nominal=0,
        )
        for row in choices.itertuples():
            check_values(subset_values(old, row, which), row)
            fresh = fields(subset_values(z, row, which))
            different = {k for k, w in fresh.items() if not statistics.rounded(w, getattr(row, k))}
            qc["different"] += int(bool(different))
            qc["changed_mean"] += int("mean" in different)
            qc["support"] += int("n" in different)
            qc["sign_count"] += int("pos" in different)
            qc["direction"] += int(np.sign(fresh["mean"]) != np.sign(row.mean))
            qc["p_flip"] += int("p_flip" in different)
            qc["nominal"] += int((fresh["p_flip"] < 0.05) != (row.p_flip < 0.05))
        rows.append({"selection": label, "contrast": contrast, **qc})
    return {
        "details": rows,
        "totals": {k: sum(x[k] for x in rows) for k in rows[0] if k not in ("selection", "contrast")},
    }


def collect():
    lock.verify()
    s = pd.DataFrame(roster()).astype({"sid": int}).set_index("sid")
    jobs = set()
    blocks = []
    for sid in s.index:
        p = DIR / f"{sid}.parquet"
        info = readj(p.with_suffix(".json"))
        require(sha(p) == info["sha"], "Changed mural data")
        jobs.add(info["job"])
        blocks.append(pd.read_parquet(p).assign(sid=sid))
    d = pd.concat(blocks)
    primary = d[d.sid.isin(s.index[s.cohort == "primary"])]
    checked = {"claims_sources": source(primary), "claims_il13": il13(primary)}
    v = d[(d.type == "Pericyte") & (d.band < 4)]
    original = screen.table("claims_pericyte")
    checked["claims_pericyte_samples"] = per_sample(v, s, original)
    checked["claims_pericyte"] = len(original)
    weighted = screen.table("claims_pericyte_matched")
    which = s.groupby("donor").disease.first()
    v = v[v.sid.isin(primary.sid)]
    overflow = audit_matched(v, s, weighted, which)
    print(overflow["totals"], flush=True)
    checked["claims_pericyte_matched"] = len(weighted)
    print(checked)
    ids = [r["sid"] for r in atlas.rows() if r["reason"] == "eligible"]
    p = primary[primary.sid.isin(ids)]
    groups_by_type = p.groupby("type")[["cells", "total", "CCL26", "ADRA2B"]].sum()
    sub = p[p.type == "Pericyte"].groupby("subtype")[["cells", "total", "CCL26", "ADRA2B"]].sum()
    writej(
        OUT / "mural.json",
        {
            "checked": checked,
            "overflow": overflow,
            "eligible": groups_by_type.to_dict("index"),
            "subtypes": sub.to_dict("index"),
            "clinical_estimate": False,
        },
    )
    writej(
        LOG / "mural.json",
        {
            "date": now(),
            "jobs": sorted(jobs),
            "collection": os.getenv("SLURM_JOB_ID"),
            "data": sha(OUT / "mural.json"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        collect()
    else:
        run(int(os.environ["SLURM_ARRAY_TASK_ID"]))
