"""Audit both raw coordinate series and sign a compact aggregate for the investigator report."""

import os

import numpy as np
import pandas as pd

from arborst.common import require, sha, writej

from ...core import ROOT, SAMPLES, hashes, private
from . import HERE, RAW_CACHE, RESULTS
from .aggregate import GROUPS, MODULES, PLAN, SYMBOLS, fold, ratio
from .audit import DESIGN, count_audit, data, replay

REGIONS = ["panel_b", "intersection", "inner100", "whole"]
TECHNICAL = ["assigned", "Q30", "nuclear", "unassigned"]
SPATIAL = [(50, 0, 0, "T_core", False), (50, 0, 0, "CD3", False), (50, 0, 0, "T_core", True)]


def qc(tbl):
    q = tbl["quality"].set_index(["mode", "region"])
    main = q.loc[("Q20", "main")]
    occ = tbl["coverage"].set_index(["width_um", "y_offset", "x_offset", "marker"])
    return {
        "area_um2": int(main.area_um2),
        "genic": int(main.genic),
        "genic_mm2": 1e6 * main.genic / main.area_um2,
        "assigned": int(q.loc[("assigned", "main"), "genic"]),
        "unassigned": int(q.loc[("unassigned", "main"), "genic"]),
        "Q30": int(q.loc[("Q30", "main"), "genic"]),
        "nuclear": int(q.loc[("nuclear", "main"), "genic"]),
        "negative_probe_Q20": int(main.control_negative_control_probe),
        "negative_codeword_Q20": int(main.control_negative_control_codeword),
        "retained": float(occ.loc[(25, 0, 0, "T_core"), "retain"]),
        "coverage": {
            str(w): occ.loc[
                (w, 0, 0, "T_core"), ["n_squares", "draw", "eligible_squares", "eligible_um2"]
            ]
            .astype(int)
            .to_dict()
            for w in PLAN["widths_um"]
        },
    }


def omission_bounds(omission, scale):
    keys = ["block_um", "metric", "marker"]
    limits = [
        t.groupby(keys).agg(low=("lo", "min"), high=("hi", "max")).to_dict("index") for t in omission
    ]
    out = {}
    for k in GROUPS:
        a, b = [v[(800, scale, k)] for v in limits]
        out[k] = [ratio(b["low"], a["high"]), ratio(b["high"], a["low"])]
    return out


def metrics(tables):
    totals = [t["totals"].set_index(["mode", "region", "marker"]).to_dict("index") for t in tables]
    omit = [t["omissions"] for t in tables]
    library = omission_bounds(omit, "per10k")
    area = omission_bounds(omit, "mm2")
    occupied = [
        t["coverage"].set_index(["width_um", "y_offset", "x_offset", "marker"]).to_dict("index")
        for t in tables
    ]
    results = {}
    for key, symbols in GROUPS.items():
        primary = [d[("Q20", "main", key)] for d in totals]
        row = {k: [v[k] for v in primary] for k in ("count", "per10k", "mm2")}
        row.update(
            genes=symbols,
            fold10k=fold(*row["per10k"]),
            fold_area=fold(*row["mm2"]),
            omit800=library[key],
            omit800_area=area[key],
        )
        for measure, suffix in [("per10k", ""), ("mm2", "_area")]:
            row["technical" + suffix] = {
                mode: fold(*(t[(mode, "main", key)][measure] for t in totals)) for mode in TECHNICAL
            }
            row["region" + suffix] = {
                region: fold(*(t[("Q20", region, key)][measure] for t in totals)) for region in REGIONS
            }
        for w in PLAN["widths_um"]:
            for label, metric in [("occ", "observed_pct"), ("equal", "equal_pct"), ("draw", "draw_pct")]:
                row[label + str(w)] = [o[(w, 0, 0, key)][metric] for o in occupied]
        results[key] = row
    return results


def select_spots(tables, key):
    support = tables["support"].set_index(DESIGN)
    effects = tables["spots"].set_index(DESIGN).sort_index()
    row = support.loc[key].to_dict()
    row["endpoints"] = effects.loc[key].set_index("marker").to_dict("index")
    return row


def summarize_spots(tables):
    f = tables["spots"].merge(
        tables["support"][DESIGN + ["supported"]], on=DESIGN, validate="many_to_one"
    )
    selected = f[f.supported]
    lo = selected.groupby("marker")["mean_diff"].min()
    hi = selected.groupby("marker")["mean_diff"].max()
    return {
        "eligible_designs": int(tables["support"].supported.sum()),
        "total_designs": len(tables["support"]),
        "mean_diff_range": {k: [lo[k], hi[k]] for k in lo.index},
    }


def paths(paths):
    return hashes(ROOT, [str(path.relative_to(ROOT)) for path in paths])


def run():
    private(RESULTS)
    tables = []
    checks = {}
    raw = {}
    rates = []
    for name in SAMPLES:
        frame = pd.read_csv(RESULTS / name / "quality.tsv", sep="\t").set_index(["mode", "region"])
        value = frame.loc[("Q20", "main")]
        rates.append(value.genic / value.area_um2)
    for name, rate in zip(SAMPLES, rates, strict=True):
        c, frame, pairs, t = data(name)
        raw[name] = c.record["raw_sha256"]
        checked = count_audit(c, frame, t)
        print(name, "verified counts", checked, flush=True)
        proof = replay(frame, pairs, t, min(rates) / rate)
        checks[name] = {**proof, "rates": checked, **c.record["audit"]}
        tables.append(t)
        print(name, checks[name], flush=True)
    summary = {
        "study": PLAN["id"],
        "order": SAMPLES,
        "qc": [qc(t) for t in tables],
        "metrics": metrics(tables),
        "spots": [select_spots(t, SPATIAL[0]) for t in tables],
        "CD3_spots": [select_spots(t, SPATIAL[1]) for t in tables],
        "balanced_spots": [select_spots(t, SPATIAL[2]) for t in tables],
        "spot_variants": [summarize_spots(t) for t in tables],
    }
    require(len(summary["metrics"]) == len(MODULES) + len(SYMBOLS), "Summary dimension")
    writej(RESULTS / "summary.json", summary)
    for key in ["T_core", "cytotoxic", "IFN", "division", "Ccl2", "Ccl7", "Ccr2", "glycolysis_hypoxia"]:
        v = summary["metrics"][key]
        print(
            key, "R/S area", round(v["fold_area"], 3), "800 µm omission", np.round(v["omit800_area"], 3)
        )
    files = [RESULTS / "summary.json"]
    cache = []
    for name in SAMPLES:
        files += sorted((RESULTS / name).glob("*.tsv")) + sorted((RESULTS / name).glob("*.json"))
        cache.append(RAW_CACHE / name / "receipt.json")
    writej(
        RESULTS / "verification.json",
        {
            "status": "verified",
            "study": PLAN["id"],
            "job": os.getenv("SLURM_JOB_ID"),
            "summary_sha256": sha(RESULTS / "summary.json"),
            "files": paths(files),
            "scripts": paths([HERE / "plan.json", *sorted(HERE.glob("*.py"))]),
            "sources": paths(
                [
                    ROOT / "results/yummer/verification.json",
                    ROOT / "results/yummer/tumor/verification.json",
                    ROOT / "results/yummer/tumor/boundary.json",
                    *cache,
                ]
            ),
            "transcript_sha256": raw,
            "checks": checks,
            "panels": len(MODULES),
            "markers": len(SYMBOLS),
        },
    )
    print("Verified", PLAN["id"], sha(RESULTS / "summary.json"), flush=True)


if __name__ == "__main__":
    run()
