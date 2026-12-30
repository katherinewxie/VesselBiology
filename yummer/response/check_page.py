"""Independent count-to-page audit for the private mouse report.

Run on the original two sections after building the standalone HTML, from the
repository root with YUMMER_ROOT set. Example for an XHX_LAB allocation
    sbatch --parsable --wait --array=0-1 --mem=12G yummer/run.sbatch yummer.response.check_page
The array uses raw vendor cell order, the archived territory export and the
HTML downloads. No working RNA matrices or lineage assignment caches are used.
"""

import base64
import hashlib
import io
import json
import os
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from arborst.common import readj, require, sha, writej


def matching(cells, measures, selected, program, result):
    """Recompute the main IFN comparison by paired tables of group means."""
    eligible = selected & (measures["background"] >= 100)
    design = pd.DataFrame(
        {
            "x": cells.x_centroid.to_numpy() // 200,
            "y": cells.y_centroid.to_numpy() // 200,
            "area": np.searchsorted([50, 80, 120, 180], cells.cell_area.to_numpy(), side="right"),
            "depth": measures["background"] // 50,
            "positive": program,
            **measures,
        }
    )
    groups = design[eligible].groupby(["x", "y", "area", "depth", "positive"])
    totals = groups.size().unstack("positive").dropna()
    means = groups[list(measures)].mean().unstack("positive").loc[totals.index]
    weight = 1 / (1 / totals[True] + 1 / totals[False])
    recorded = pd.read_csv(result, sep="\t").query("rule=='primary'").set_index("marker")
    require(set(measures) == set(recorded.index), "Marker mismatch")
    for label, col, n in [(True, "first", "n1"), (False, "second", "n0")]:
        require((recorded[n] == totals[label].sum()).all(), "Incorrect matched support")
        for name in measures:
            calc = np.average(means[name, label], weights=weight)
            require(
                np.isclose(calc, recorded.loc[name, col], atol=1e-9, rtol=1e-10), "Matched mean " + name
            )
    return len(totals)


def check(i):
    require(i in (0, 1), "Two sections")
    name, side = [("yummer_tumor", "S"), ("yummer_resistance", "R")][i]
    (folder,) = Path(os.environ["YUMMER_ROOT"]).glob(f"output-*__{name}__*")
    here = Path("results/yummer/response")
    study = readj(here / "verification.json")
    source = Path("reports/yummer.html")
    receipt = readj("runs/illustrated/yummer_report.json")
    require(
        sha(source) == receipt["sha256"]
        and receipt["status"] == "verified"
        and receipt["full_screenshots"],
        "Use the verified standalone page",
    )
    match = re.search(
        rb'<script id="ym-data" type="application/json">(.*?)</script>', source.read_bytes(), re.DOTALL
    )
    packet = json.loads(match[1])["response"]
    require(packet["version"] == sha(here / "verification.json"), "Page uses a different analysis")

    def download(key):
        raw = base64.b64decode(packet[key]["b64"], validate=True)
        require(hashlib.sha256(raw).hexdigest() == packet[key]["sha"], "Download mismatch")
        return pd.read_csv(io.BytesIO(raw), sep="\t", keep_default_na=False)

    panel = download("panel").set_index("gene")
    effects = download("effects")
    plan = readj("yummer/response/plan.json")
    require(sha("yummer/response/plan.json") == study["files"]["yummer/response/plan.json"], "Plan")
    inputs = {k: sha(folder / k) for k in ("cell_feature_matrix.h5", "cells.parquet")}
    intake = Path("runs/cache/yummer") / name / "intake.json"
    require(
        readj(f"results/yummer/{name}/evidence.json")["input_sha256"] == sha(intake)
        and all(readj(intake)["sources"][k] == v for k, v in inputs.items()),
        "Vendor data changed",
    )
    region_file = Path("results/yummer/tumor") / name / "territory_groups.csv"
    require(
        sha(region_file)
        == readj("results/yummer/tumor/verification.json")["local"][name + "/territory_groups.csv"],
        "Territory changed",
    )
    territory = pd.read_csv(region_file).set_index("cell_id", verify_integrity=True)
    with h5py.File(folder / "cell_feature_matrix.h5", "r") as file:
        m = file["matrix"]
        ids = pd.Index(m["barcodes"].asstr()[...])
        gene_ids = np.flatnonzero(m["features/feature_type"].asstr()[...] == "Gene Expression")
        symbols = pd.Index(m["features/name"].asstr()[...][gene_ids])
        # The vendor's cell columns are the rows in the transposed CSR view.
        counts = csr_matrix(
            (m["data"][:].astype(np.int32), m["indices"][:], m["indptr"][:]),
            shape=tuple(m["shape"][:][::-1]),
        )[:, gene_ids]
    require(
        ids.is_unique
        and symbols.is_unique
        and len(symbols) == len(panel) == 5006
        and set(symbols) == set(panel.index),
        "Barcode/gene mismatch",
    )
    cells = (
        pd.read_parquet(folder / "cells.parquet").set_index("cell_id", verify_integrity=True).loc[ids]
    )
    region = territory.loc[ids, "group"].eq("Tumor-rich territory").to_numpy()
    depth = np.asarray(counts.sum(axis=1)).ravel()
    require(
        len(ids) == len(territory) and np.array_equal(depth, cells.transcript_counts),
        "Vendor cell alignment",
    )
    seen = {}

    def values(marker):
        if marker not in seen:
            names = plan["modules"].get(marker, marker).split()
            ix = symbols.get_indexer(names)
            require(ix.min() >= 0, "Missing gene")
            seen[marker] = np.asarray(counts[:, ix].sum(axis=1)).ravel()
        return seen[marker]

    def positive(genes):
        return sum(values(k) > 0 for k in genes.split())

    hits = {}
    for label, gate in plan["gates"].items():
        total = sum(values(k) for k in gate["genes"].split())
        hits[label] = (
            (positive(gate["genes"]) >= 2)
            & (positive(gate["anchor"]) >= 1)
            & (total >= 3)
            & (total * 10000 >= depth * gate["per10k"])
        )
    hits["NK"] &= ~hits["T"]
    calls = sum(v.astype(int) for v in hits.values())
    lookup = {k: region & (calls == 1) & u for k, u in hits.items()}
    lookup.update(
        has_T=region & hits["T"],
        has_myeloid=region & hits["myeloid"],
        all=region,
        nonimmune=region & (calls == hits["tumor"].astype(int)),
        CD8_T=region & hits["T"] & (values("CD8") > 0),
    )
    for group in packet["panel"]["groups"]:
        sel = lookup[group]
        sub = counts[sel]
        parsed = packet["panel"]["den"][group]
        require(
            (sel.sum(), depth[sel].sum()) == (parsed[i], parsed[i + 2]), "Sample denominator " + group
        )
        for key, metric in [("molecules", sub.sum(axis=0)), ("detected", (sub > 0).sum(axis=0))]:
            expect = panel.loc[symbols, group + "_" + side + "_" + key].to_numpy()
            require(np.array_equal(expect, np.asarray(metric).ravel()), "Gene lookup " + group)
    for _, r in effects.iterrows():
        sel = lookup[r.group]
        val = values(r.marker)[sel].sum()
        require(
            r[side.lower() + "_count"] == val
            and np.isclose(1e4 * val / depth[sel].sum(), r[side.lower()], rtol=1e-10),
            "Effect mismatch " + r.marker,
        )
    tumor = lookup["tumor"]
    state = {k: (positive(plan["modules"][k]) >= 2) & (values(k) >= 3) for k in ["division", "IFN"]}
    coords = cells[["x_centroid", "y_centroid"]].to_numpy(dtype=float)
    target = cKDTree(coords[lookup["has_T"]])
    close = target.query_ball_point(coords[tumor], r=50, return_length=True) > 0
    tab = readj(here / "summary.json")["cells"][name]
    joint = int((tumor & state["IFN"] & state["division"]).sum())
    cycling = int((tumor & state["division"]).sum())
    require(joint == tab["both"] and tumor.sum() == tab["tumor"], "Joint detection")
    text = source.read_text()
    for label, total in [
        ("Division markers", cycling),
        ("Both division and interferon response", joint),
        ("Within 50 µm of a T-cell marker site", int(close.sum())),
    ]:
        summary = text.split('<div class="yr-summary"><b>' + label + "</b>")[1].split(
            '<div class="yr-summary">'
        )[0]
        pct = 100 * total / tumor.sum()
        require(
            f'<span>{side}</span><i style="width:{pct:.1f}%"></i>{pct:.1f}%' in summary,
            "Overview " + label,
        )
    gamma = pd.read_csv(here / "stim_members.tsv", sep="\t").query("cutoff==2 and list=='gamma'").gene
    focus = ["division", "synthesis", "IFN", "Ccl2", "Ccl7", "Cd274", "Igf2bp1"]
    molecules = {k: values(k) for k in focus}
    molecules["gamma"] = sum(values(k) for k in gamma)
    metrics = {
        **molecules,
        "background": depth - sum(molecules.values()),
        "area_um2": cells.cell_area.to_numpy(dtype=float),
        "division_pct": state["division"].astype(float) * 100,
    }
    levels = matching(cells, metrics, tumor, state["IFN"], here / name / "within.tsv")
    proof = {
        "status": "verified",
        "sample": name,
        "job": os.environ.get("SLURM_JOB_ID"),
        "raw": inputs,
        "script": sha(Path(__file__)),
        "html": sha(source),
        "territory": sha(region_file),
        "cells": len(cells),
        "genes": len(panel),
        "groups": len(packet["panel"]["groups"]),
        "effects": len(effects),
        "markers": len(metrics),
        "matched_strata": levels,
        "tumor": int(tumor.sum()),
        "division": cycling,
        "joint": joint,
        "within_50": int(close.sum()),
    }
    print(proof)
    writej(Path(f"runs/illustrated/yummer_counts_{side}.json"), proof)


if __name__ == "__main__":
    check(int(os.environ["SLURM_ARRAY_TASK_ID"]))
