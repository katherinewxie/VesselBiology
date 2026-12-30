"""Aggregate the exploratory wall map contrasts without exporting cellular linkage."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import digest, hash_files, readj, require, sha, tsv, verify
from biology.geometry import SHELLS
from refinement import records

from . import core, section, space, stats

SEED = core.PLAN["seed"]
TABLE = core.RESULT / "effects.tsv"
DONORS = core.RESULT / "donors.tsv"
ROBUST = core.RESULT / "sensitivity.tsv"
BANDS = core.RESULT / "bands.tsv"
SUMMARY = core.RESULT / "summary.json"
RATE_DEN = {
    "t_cell": "pool",
    "immune": "pool",
    "frc": "fibroblast",
    "rna_f_ccl": "rna_fibroblast",
    "atlas_f_ccl": "fibroblast",
    "both_f_ccl": "both_f",
    "matched": "cells",
    "f3_ccl": "frc",
}


def threshold(key):
    return 1.0 if key == "ccl19_same" else 5.0


def band_summary(meta, sections):
    """Both cell density and composition, with all denominators visible."""
    rows, overview = [], {}
    for shell in SHELLS:
        part = pd.DataFrame([d["bands"][shell] for d in sections])
        require((part.original >= part.cells).all() and (part.matched <= part.cells).all(), "Band QA")
        pooled = {k: int(part[k].sum()) for k in part.columns}
        overview[shell] = pooled
        for k in (
            "t_cell",
            "immune",
            "dendritic",
            "macrophage",
            "mast",
            "pericyte",
            "fibroblast",
            "frc",
            "rna_t",
            "rna_fibroblast",
            "rna_f_ccl",
            "matched",
            "cells",
        ):
            if k != "cells":
                part[k + "_mm2"] = 1e6 * part[k] / part.area.replace(0, np.nan)
        for k, den in RATE_DEN.items():
            part[k + "_share"] = part[k] / part[den].replace(0, np.nan)
        for k in ("t_cell", "macrophage", "mast", "dendritic"):
            part[k + "_of_immune"] = part[k] / part.immune.replace(0, np.nan)
        means = part.groupby([r["donor"] for r in meta], sort=True).mean()
        for k in part.columns:
            if k in pooled:
                continue
            values = means[k].dropna().to_numpy()
            row = stats.donor_stats(values)
            rows.append(
                {
                    "shell": shell,
                    "measure": k,
                    "donors": len(values),
                    "mean": row["mean"],
                    "lower": (row["ci"] or [None])[0],
                    "upper": (row["ci"] or [None, None])[1],
                }
            )
    return pd.DataFrame(rows), overview


def collect(meta, sections):
    out = {}
    for key in sections[0]["results"]:
        series = []
        for r, data in zip(meta, sections, strict=True):
            a = {k: r[k] for k in ("section", "scan", "donor", "condition")}
            series.append((a, data["results"][key]))
        choices = list(series[0][1])
        require(all(list(v) == choices for _, v in series), "Missing sensitivity")
        cases = {mode: [{**m, **d[mode]} for m, d in series] for mode in choices}
        cases["AD_Lesional"] = [r for r in cases["base"] if r["condition"] == "AD_Lesional"]
        cases["AD"] = [r for r in cases["base"] if r["condition"].startswith("AD_")]
        cases["S1"] = [r for r in cases["base"] if r["scan"] == "S1"]
        cases["S2"] = [r for r in cases["base"] if r["scan"] == "S2"]
        s = {
            mode: stats.summarize(rows, threshold(key), full=mode == "base")
            for mode, rows in cases.items()
        }
        base = s.pop("base")
        if key.startswith("focal_"):
            base["movable"] = sum(v["movable"] for v in cases["base"] if v["weight"] >= 5)
            base["max_mc_se"] = max(v["null_mc_se"] for v in cases["base"] if v["weight"] >= 5)
        if key.startswith("check_"):
            # These are changes of measurement, not additional inferential claims.
            for k in ("sign", "flip"):
                base.pop(k)
        out[key] = {"primary": base, "sensitivity": s}
    p = {k: out[k]["primary"]["sign"] for k in core.FAMILY}
    for k, a in stats.adjust(p).items():
        out[k]["primary"].update(a)
    return out


def outputs(res):
    main, donors, sensitivity = [], [], []
    for key in [*core.FAMILY, *sorted(set(res) - set(core.FAMILY))]:
        fam = "exploratory" if key in core.FAMILY else "measurement_check"
        m = res[key]["primary"]
        leading = {"id": key, "family": fam}
        main.append(
            {
                **leading,
                **{k: v for k, v in m.items() if not isinstance(v, list)},
                **{
                    f"{k}_{j}": v
                    for k in ("ci", "loo", "scan_means", "range")
                    for j, v in enumerate(m.get(k) or [])
                },
            }
        )
        donors.extend({**leading, **row} for row in m["donors"])
        sensitivity.extend(
            {**leading, "scenario": label, **row} for label, row in res[key]["sensitivity"].items()
        )
    for path, data in ((TABLE, main), (DONORS, donors), (ROBUST, sensitivity)):
        tsv(pd.DataFrame(data), path)


def main():
    start = time.monotonic()
    require(SEED == stats.SEED and core.PLAN["bootstrap"] == stats.BOOT, "Inconsistent random seed")
    meta, sections, sealed = core.roster(), [], {}
    code = {**section.sources(), **hash_files([Path(__file__), Path("results/discovery/labels.json")])}
    for i, r in enumerate(meta):
        f = section.OUTPUT / f"{i:02d}.json"
        s = records.receipt(f)
        require(s["code"] == section.sources() and s["index"] == i, "Stale section")
        require(str(space.ROOT / r["section"] / "cells.parquet") in s["data"], "Section association")
        verify(s["data"])
        sealed[str(f)] = sha(f)
        sections.append(s)
    frame, pooled = band_summary(meta, sections)
    desc = {k: sum(s["desc"][k] for s in sections) for k in sections[0]["desc"]}
    prior = readj("results/biology/technical/allocation.json")
    require(
        desc["profiles"] == prior["totals"]["assigned_profiles"]
        and all(
            pooled[s]["original"] == prior["shells"][s]["n_cells"]
            and pooled[s]["area"] == prior["shells"][s]["area_um2"]
            for s in SHELLS
        ),
        "Cohort differs from archived allocation",
    )
    res = collect(meta, sections)
    outputs(res)
    tsv(frame, BANDS)
    for k, val in res.items():
        v = val["primary"]
        print(
            k,
            "n",
            v["n"],
            "sections",
            v["sections"],
            "pos",
            v["pos"],
            "neg",
            v["neg"],
            *[
                (field, round(v[field], 5))
                for field in ("left", "right", "mean", "bh")
                if v.get(field) is not None
            ],
        )
    totals = {k: sum(line[k] for line in pooled.values()) for k in pooled[SHELLS[0]]}
    verify(code)
    records.seal(
        SUMMARY,
        {
            "schema": "arborst.discovery.a.v1",
            "status": "verified",
            "scope": "exploratory_associations_only",
            "gate_modified": False,
            "sections": len(meta),
            "donors": len({r["donor"] for r in meta}),
            "totals": totals,
            "bands": pooled,
            "profile_support": desc,
            "tests": res,
            "family": core.FAMILY,
            "sealed_sections_sha256": digest(sealed),
            "sources": code,
            "outputs": hash_files([TABLE, DONORS, ROBUST, BANDS]),
            **records.usage(start),
        },
    )
    print("Verified", totals, desc)


if __name__ == "__main__":
    main()
