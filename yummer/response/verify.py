"""Reconcile audits, aggregate results and seal exact report inputs."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, readtsv, require, sha, tsv, writej

from ..core import ROOT
from .base import BASE, HERE, PLAN, READOUTS, SAMPLES, WORK, check, previous, ratio, sign


def ledger():
    parents = [
        WORK / (k + ".json")
        for k in ("robust", "leads", "external", "stimulation", "challenge", "context")
    ]
    for name in SAMPLES:
        parents.extend(
            WORK / name / (k + ".json") for k in ("cells", "expression", "location", "atlas", "replay")
        )
    parents.extend(
        BASE / k / "verification.json"
        for k in ("refcheck", "refcheck/lead_check", "refcheck/myeloid", "pathways")
    )
    parents.append(BASE / "refcheck/myeloid/audit_verification.json")
    evidence = {}
    records = {}

    def collect(p, fields):
        records[str(p.relative_to(ROOT))] = sha(p)
        for field in fields:
            for k, v in readj(p)[field].items():
                require(v == evidence.setdefault(k, v), "Contradictory evidence")

    for path in parents:
        previous(path)
        collect(path, ["inputs", "files"])
    for key in ("coordinates", "coordinates/artifacts"):
        path = BASE / key / "verification.json"
        stamp = readj(path)
        require(
            stamp["status"] == "verified"
            and sha(BASE / key / "summary.json") == stamp["summary_sha256"],
            "Coordinates not verified",
        )
        for field in ("scripts", "sources", "files"):
            check(stamp[field])
        collect(path, ["scripts", "sources", "files"])
    require(
        all(k not in evidence or evidence[k] == v for k, v in records.items()), "Updated run receipt"
    )
    evidence.update(records)
    evidence.update(
        sign([Path(__file__), HERE / "__init__.py", HERE.parent / "core.py", HERE.parent / "run.sbatch"])
    )
    return evidence, records


def close(a, b, why):
    require(np.allclose(a, b, equal_nan=True, rtol=1e-8, atol=1e-9), why)


def spatial_check():
    blocks = readtsv(BASE / "blocks.tsv")
    design = readtsv(BASE / "spatial.tsv")
    principal = design.query("width==800 and ox==0 and oy==0").set_index(["group", "marker"])
    require(
        len(design) == 12 * len(principal)
        and not design.duplicated(["group", "marker", "width", "ox", "oy"]).any(),
        "Grids",
    )
    for key, z in blocks.groupby(["group", "marker"]):
        dates = []
        factor = z.scale.unique().item()
        for side, name in zip(("s", "r"), SAMPLES, strict=True):
            a = z[z["sample"] == name]
            x, y = a.num.sum(), a.den.sum()
            full = factor * x / y
            close(full, principal.loc[key, side], "Grid estimate")
            require(
                (a.den > 0).sum() == principal.loc[key, side + "_blocks"]
                and not a.duplicated(["row", "col"]).any(),
                "Block locations",
            )
            dates.append((full, factor * (x - a.num) / (y - a.den)))
        s, r = dates
        span = np.r_[r[1] - s[0], r[0] - s[1]]
        close([span.min(), span.max()], principal.loc[key, ["omit_low", "omit_high"]], "Omitted blocks")
    close(design.r - design.s, design.delta, "Resampled rates")
    for side in ("r", "s"):
        require(design.groupby(["group", "marker"])[side].std().max() < 1e-8, "Grid changed pooled rate")
    require(
        (design.valid <= PLAN["draws"]).all() and (design.lo <= design.hi).all(), "Spatial variation"
    )
    pairs = readtsv(BASE / "pairs.tsv").query("scenario=='rna'").set_index(["group", "marker"])
    values = readtsv(BASE / "pair_values.tsv")
    require(not values.duplicated(["group", "marker", "pair"]).any(), "Matched field repeated")
    for key, a in values.groupby(["group", "marker"]):
        s, r = 1e4 * a.s_count / a.s_total, 1e4 * a.r_count / a.r_total
        close(
            [len(a), s.mean(), r.mean(), (r > s).sum(), (r == s).sum(), np.median(r - s)],
            pairs.loc[key, ["n", "s", "r", "positive", "ties", "median"]],
            "Field comparison",
        )
    return design, principal, pairs


def biology(details):
    panels = readtsv(BASE / "screen.tsv")
    require(
        len(panels) == 5006 * 9 and not panels.duplicated(["group", "gene"]).any(),
        "Incomplete gene space",
    )
    t = panels.query("group=='tumor' and screen")
    for side in ["s", "r"]:
        close(
            panels[side + "_rate"],
            panels[side + "_count"] * 1e4 / panels[side + "_genic"],
            "Screen rate",
        )
    close(t.fold, t.r_rate / t.s_rate, "Tumor screen")
    require(t.rank_up.equals(t.fold.rank(method="min", ascending=False)), "Rank arithmetic")
    mix = readtsv(BASE / "mixture.tsv")
    close(
        mix.groupby("marker")[["mix", "within"]].sum().sum(axis=1),
        mix.groupby("marker").delta.first(),
        "RNA mixture",
    )
    coordinates = readj(BASE / "coordinates/summary.json")
    site = readj(BASE / "coordinates/artifacts/summary.json")
    rare = readtsv(BASE / "rare.tsv")
    joint = readtsv(BASE / "overlap.tsv")
    for j, name in enumerate(SAMPLES):
        z = details[name]
        matrix = readtsv(BASE / name / "genes.tsv")
        gene = matrix.query("group=='tumor'").set_index("gene").loc["Igf2bp1"]
        require(gene["count"] == z["Igf2bp1"] and gene.detected == z["detected"], "Lead gene mismatch")
        q = joint[(joint["sample"] == name) & (joint.group == "tumor")]
        require(q[q.depth == 0].both.item() == z["both"], "Joint detection")
        for k in (200, 400):
            p = q[q.depth == k]
            for key, outcome in [("IFN", "interferon"), ("division", "division")]:
                analytic = rare[
                    (rare.k == k)
                    & (rare.marker == key)
                    & (rare.group == "tumor")
                    & (rare["sample"] == name)
                ]
                require(
                    len(p) == 30
                    and (p.n == analytic.n.item()).all()
                    and abs(p[outcome].mean() - analytic.expected.item())
                    < 6 * p[outcome].std() / np.sqrt(len(p)) + 1,
                    "Joint simulation versus exact marginal",
                )
        spatial = readtsv(BASE / "coordinates" / name / "genes.tsv").set_index("gene")
        require(
            len(spatial) == 5006
            and spatial.Q20.sum() == coordinates["qc"][j]["genic"]
            and z["area"] == coordinates["qc"][j]["area_um2"],
            "Coordinate denominator",
        )
        for key, val in coordinates["metrics"].items():
            if not val.get("genes") or not set(val["genes"]) <= set(spatial.index):
                continue
            count = spatial.loc[val["genes"], "Q20"].sum()
            close(
                [count, 1e6 * count / z["area"]],
                [val["count"][j], val["mm2"][j]],
                "Coordinate count " + key,
            )
        require(
            sum(code["Q20"][j] for code in site["genes"]["Igf2bp1"]["codes"])
            == spatial.loc["Igf2bp1", "Q20"],
            "Codeword totals",
        )
        balanced = readtsv(BASE / "thinning.tsv")
        selection = balanced[balanced["sample"] == name]
        reach = readtsv(BASE / name / "reach.tsv")
        lookup = reach.set_index(["landmark", "group", "radius"]).share
        for row in selection.itertuples():
            close(row.measured, lookup[row.landmark, row.origins, row.radius], "Thinning baseline")
            require(0 <= row.expected <= row.measured + 1e-8, "Inconsistent thinning")
    return len(t)


def external_check():
    stim = readtsv(BASE / "stim_samples.tsv").set_index("sample")
    source = readtsv(BASE / "stim_values.tsv").set_index("gene")
    names = {**READOUTS, **{k: [k] for k in readj(HERE / "discovery.json")["genes"].split()}}
    require(len(stim) == 9 and (stim.groupby("group").size() == 3).all(), "Stimulation groups")
    expected = readtsv(BASE / "stimulation.tsv").set_index("marker")
    for marker, z in expected.iterrows():
        pieces = source.index.intersection(names[marker])
        require(len(pieces) == z.measured, "Public mapping")
        rates = 1e4 * source.loc[pieces, stim.index].sum() / stim.common
        for group, rate in rates.groupby(stim.group):
            close(rate.median(), z[group + "_rate"], "Public stimulation median")
    ext = readtsv(BASE / "external_values.tsv")
    require(ext["sample"].nunique() == 18, "External treatment groups")
    median = ext.groupby(["marker", "stage"]).per10k.median().unstack()
    target = readtsv(BASE / "external.tsv").set_index("marker")
    close(median, target.loc[median.index, median.columns], "Public treatment median")
    close(ext.per10k, 1e4 * ext.fpkm_sum / ext.panel_sum, "Public treatment denominator")
    return {"GSE206443": len(source), "GSE103725": readj(WORK / "external.json")["n_common"]}


def effects(principal, design, pairs):
    a, b = [readtsv(BASE / n / "rates.tsv").set_index(["scenario", "group", "marker"]) for n in SAMPLES]
    depth = readtsv(BASE / "depth.tsv").set_index(["sample", "group", "marker"])
    ref = readj(BASE / "refcheck/summary.json")["samples"]
    screen = readtsv(BASE / "screen.tsv").set_index(["group", "gene"])
    fields = []
    for (group, marker), d in principal.iterrows():
        if marker == "density" or marker.endswith("_mm2"):
            continue
        entry = {
            "group": group,
            "marker": marker,
            "s": d.s,
            "r": d.r,
            "delta": d.delta,
            "fold": ratio(d.r, d.s).item(),
            "lo": d.lo,
            "hi": d.hi,
            "s_blocks": int(d.s_blocks),
            "r_blocks": int(d.r_blocks),
            "s_eff": d.s_eff,
            "r_eff": d.r_eff,
            "draws": int(d.valid),
            "omit_low": d.omit_low,
            "omit_high": d.omit_high,
        }
        shift = design[(design.group == group) & (design.marker == marker)]
        entry.update(grid_lo=shift.lo.min(), grid_hi=shift.hi.max())
        for prefix, table, name in zip(("s", "r"), (a, b), SAMPLES, strict=True):
            if marker == "Ccl7":
                row = screen.loc[(group, marker)]
                for field in ["count", "genic", "n", "detected", "equal_cell", "per_cell"]:
                    entry[prefix + "_" + field] = row[prefix + "_" + field]
                close(entry[prefix], row[prefix + "_rate"], "Extra readout")
            else:
                x = table.loc[("main", group, marker)]
                close(d[prefix], x.rate, "Wrong effect estimate")
                for k in [
                    "count",
                    "genic",
                    "n",
                    "detected",
                    "equal_cell",
                    "per_cell",
                    "multiple_pct",
                    "mm2",
                ]:
                    entry[prefix + "_" + k] = x[k]
                for scenario in (
                    "whole",
                    "intersection",
                    "inner100",
                    "panel_b",
                    "no_strip",
                    "gate_tight",
                    "gate_loose",
                    "gate_counts",
                    "gate_panel_b",
                ):
                    if (scenario, group, marker) in table.index:
                        entry[prefix + "_" + scenario] = table.loc[(scenario, group, marker), "rate"]
            entry[prefix + "_depth"] = depth.loc[(name, group, marker), "rate"]
            if group in ("tumor", "T", "myeloid"):
                other = ref[name]["guard"][group]
                # Preserve missing entries. Only readouts audited against the independent
                # marker lists are suitable for checking sensitivity to annotation.
                if marker in other["counts"]:
                    entry[prefix + "_guard"] = 1e4 * other["counts"][marker] / other["library"]
        if (group, marker) in pairs.index:
            row = pairs.loc[(group, marker)]
            entry.update(pairs=int(row.n), r_higher=int(row.positive), s_matched=row.s, r_matched=row.r)
        fields.append(entry)
    out = pd.DataFrame(fields)
    cols = [
        "group",
        "marker",
        "s",
        "r",
        "fold",
        "delta",
        "lo",
        "hi",
        "s_n",
        "r_n",
        "s_count",
        "r_count",
        "s_genic",
        "r_genic",
    ]
    return out[cols + [k for k in out if k not in cols]]


def run():
    evidence, records = ledger()
    design, principal, pairs = spatial_check()
    details = {n: readj(WORK / n / "replay.json")["details"] for n in SAMPLES}
    n = biology(details)
    overlap = external_check()
    data = effects(principal, design, pairs)
    tsv(data, BASE / "effects.tsv")
    summary = {
        "study": PLAN["study"],
        "order": SAMPLES,
        "unit": "one treated section per label",
        "cells": details,
        "gene_rows": 9 * 5006,
        "ranked_tumor": n,
        "eligible_effects": len(data),
        "grids": 12,
        "draws": PLAN["draws"],
        "measure": "assigned genic molecules per 10,000",
        "external_overlap": overlap,
        "pairs": int(pairs.loc[("tumor", "division"), "n"]),
        "panel": 5006,
    }
    writej(BASE / "summary.json", summary)
    check(evidence)
    # Keep caches, complete hash trail and source details outside the report and loopback routes.
    private = BASE / "audit.json"
    writej(private, {"inputs": evidence, "parents": records})
    public = {
        k: v
        for k, v in evidence.items()
        if k.startswith(("yummer/response/", "results/yummer/response/"))
    }
    public.update(sign([BASE / "effects.tsv", BASE / "summary.json"]))
    writej(
        BASE / "verification.json",
        {
            "status": "verified",
            "study": PLAN["study"],
            "job": os.getenv("SLURM_JOB_ID", "cpu"),
            "files": public,
            "inputs": sign(
                [private, BASE.parent / "verification.json", BASE.parent / "tumor/verification.json"]
            ),
            "parents": len(records),
            "sources": len(evidence),
            "checks": [
                "vendor H5",
                "centroids",
                "exclusive calls",
                "5006 genes",
                "positions",
                "nearest neighbor",
                "ligand control",
                "joint depth",
                "field pairs",
                "spatial deletions",
                "codewords",
                "external medians",
                "composition",
                "all input and output digests",
            ],
        },
    )
    print(
        "Verified",
        len(records),
        "upstream receipts,",
        len(evidence),
        "sources and",
        len(data),
        "effects",
    )
    print(summary)


if __name__ == "__main__":
    run()
