"""Profile-level controls for expression yield, opportunity and spatial specificity.

Every result here follows the original 18 comparisons. No new p-values. Redo
matching at each restriction using geometry and source counts only. Neither the
presence of T cells nor total immune counts are required for a profile to enter.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from arborst.common import digest, hash_files, require, sha, verify
from refinement import records

from . import core, labels, posthoc, space, stats

CACHE = core.CACHE / "paired"
PUBLIC = core.RESULT / "adhesion.json"
SCENARIOS = (
    "original",
    "balanced",
    "both_shells",
    "typed",
    "confirmed",
    "no_cd3",
    "selectin",
    "icam",
    "one_source",
)


def sources():
    return {**posthoc.sources(), **hash_files([Path(__file__), core.RESULT / "posthoc.json"])}


def indices(p, active, mode):
    """Optimize each matching anew with explicit technical and spatial calipers."""
    require(mode in SCENARIOS, "Unknown matching version")
    admit = p.n_src.gt(0) & p.area_um2.ge(500) & p.src_depth.gt(0) & p.length_um.gt(0)
    if mode == "typed":
        admit &= p.type.gt(0)
    if mode == "confirmed":
        admit &= p.n_src.eq(p.n_ve)
    if mode == "both_shells":
        admit &= p.far_area.ge(500)
    if mode == "no_cd3":
        admit &= p.cd3.eq(0)
    if mode == "one_source":
        admit &= p.n_src.eq(1)
    a, b = p[admit & active], p[admit & ~active]
    dist = cdist(a[space.XY], b[space.XY])
    allowed = dist <= 400.0
    loss = dist / 400.0
    for k in ["n_src", "support_component"] + (["type"] if mode == "typed" else []):
        allowed &= a[k].to_numpy()[:, None] == b[k].to_numpy()
    for k in ["area_um2", "src_depth", "length_um"] + (["far_area"] if mode == "both_shells" else []):
        delta = np.abs(np.log2(a[k].to_numpy()[:, None] / b[k].to_numpy()))
        cap = np.log2(1.15) if k == "src_depth" and mode != "original" else 1.0
        allowed &= delta <= cap
        loss += delta / cap
    u, v = linear_sum_assignment(np.where(allowed, loss, 6.0 * (1 + min(len(a), len(b)))))
    keep = allowed[u, v]
    left = a.index.to_numpy()[u[keep]]
    right = b.index.to_numpy()[v[keep]]
    require(len(np.unique(np.r_[left, right])) == len(left) * 2, "Repeated matched profile")
    return left, right, dist[u[keep], v[keep]]


def prepare(p, t, sh, source, label):
    raw = source.merge(
        label[["cell_id", "SELE", "SELP", "ICAM1", "CD3E", "CD3G"]], on="cell_id", validate="m:1"
    )
    sums = raw.groupby("profile_id")[["SELE", "SELP", "ICAM1", "CD3E", "CD3G"]].sum()
    x = p.join(sums, on="profile_id", validate="1:1")
    require((x.adhesion == x.SELE + x.SELP + x.ICAM1).all(), "Changed definition of exposure")
    x["cd3"] = x.CD3E + x.CD3G
    x["selectin"] = x.SELE + x.SELP
    x["far_area"] = x.profile_id.map(sh.loc[sh.shell == "40-80"].set_index("profile_id").area_um2)
    for window, take, area in [
        ("near", t.distance_um.le(40), "area_um2"),
        ("far", t.distance_um.gt(40) & t.distance_um.le(80), "far_area"),
    ]:
        for gene in ("t_cell", "rna_t", "immune", "macrophage", "fibroblast", "frc", "pool"):
            number = x.profile_id.map(t[take].groupby("profile_id")[gene].sum()).fillna(0)
            x[f"{window}_{gene}"] = 1e6 * number / x[area].replace(0, np.nan)
    return x


def metrics(x, mode):
    marker = {"selectin": "selectin", "icam": "ICAM1"}.get(mode, "adhesion")
    i, j, distances = indices(x, x[marker].gt(0), mode)
    a, b = x.loc[i], x.loc[j]
    out = {}

    def diff(k, left, right):
        n = len(i)
        left, right = np.asarray(left, float), np.asarray(right, float)
        require(left.shape == right.shape == (n,), "Bad pair shape")
        mask = np.isfinite(left) & np.isfinite(right)
        count = int(mask.sum())
        l = float(left[mask].mean()) if count else None
        r = float(right[mask].mean()) if count else None
        out[k] = {
            "eligible": n * 2,
            "used1": count,
            "used0": count,
            "weight": count,
            "strata": count,
            "left": l,
            "right": r,
            "delta": l - r if count else None,
        }

    for k in (
        "src_depth",
        "length_um",
        "area_um2",
        "near_t_cell",
        "near_rna_t",
        "near_immune",
        "near_fibroblast",
        "near_macrophage",
        "near_frc",
    ):
        diff(k, a[k], b[k])
    for k in ("pool", "immune"):
        diff("frac_" + k, a.near_t_cell / a["near_" + k], b.near_t_cell / b["near_" + k])
    if mode == "both_shells":
        for k in ("t_cell", "rna_t", "immune", "fibroblast", "macrophage", "frc"):
            diff("far_" + k, a["far_" + k], b["far_" + k])
            diff("interaction_" + k, a["near_" + k] - a["far_" + k], b["near_" + k] - b["far_" + k])
    q = {
        "pairs": len(a),
        "d": distances.tolist(),
        "capture_log2": np.log2(a.src_depth.to_numpy() / b.src_depth.to_numpy()).tolist(),
        "untyped": int((a.type.to_numpy() == 0).sum() + (b.type.to_numpy() == 0).sum()),
    }
    return out, q


def run(i):
    start = time.monotonic()
    row = core.roster()[i]
    code = sources()
    t, p, sh, _, files = core.load(row)
    src = pd.read_parquet(space.ROOT / row["section"] / "sources.parquet")
    label = pd.read_parquet(labels.CACHE / f"{row['section']}.parquet")
    x = prepare(p, t, sh, src, label)
    estimates, qc = {}, {}
    for mode in SCENARIOS:
        estimates[mode], qc[mode] = metrics(x, mode)
    verify({**code, **files})
    records.seal(
        CACHE / f"{i:02d}.json",
        {
            "index": i,
            "sources": code,
            "data": files,
            "estimates": estimates,
            "qc": qc,
            **records.usage(start),
        },
    )
    print("Profile pairs", i, [(k, v["pairs"]) for k, v in qc.items()])


def summarize():
    catalog, code = core.roster(), sources()
    parts, hashes = [], []
    for i in range(len(catalog)):
        f = CACHE / f"{i:02d}.json"
        item = records.receipt(f)
        require(item["sources"] == code and item["index"] == i, "Stale pair record")
        parts.append(item)
        hashes.append(sha(f))
    comparisons = {}
    for mode in SCENARIOS:
        qc = [p["qc"][mode] for p in parts]
        distances = [v for g in qc for v in g["d"]]
        ratios = [v for g in qc for v in g["capture_log2"]]
        tests = {}
        for k in parts[0]["estimates"][mode]:
            rows = [
                {**{z: r[z] for z in ("section", "donor", "scan")}, **p["estimates"][mode][k]}
                for r, p in zip(catalog, parts, strict=True)
            ]
            v = stats.summarize(rows, 3)
            v.pop("sign")
            v.pop("flip")
            tests[k] = v
        qc = {
            "pairs": len(distances),
            "median_distance_um": float(np.median(distances)),
            "max_capture_ratio": float(2 ** np.max(np.abs(ratios))),
        }
        comparisons[mode] = {"qc": qc, "estimates": tests}
        require(
            qc["max_capture_ratio"] <= (2.0 if mode == "original" else 1.15) + 1e-10, "Yield mismatch"
        )
        for k in ("near_t_cell", "near_rna_t", "src_depth", "frac_pool", "interaction_t_cell"):
            if k in tests:
                v = tests[k]
                print(mode, k, v["n"], v["pos"], v["used1"], v["mean"], v["ci"])
    old = records.receipt(core.RESULT / "posthoc.json")["tests"]["pairs"]["base_t_density"]
    require(
        np.isclose(comparisons["original"]["estimates"]["near_t_cell"]["mean"], old["mean"]),
        "Original profile check failed",
    )
    records.seal(
        PUBLIC,
        {
            "scope": "post_hoc_profile_pairs",
            "status": "verified",
            "scenarios": comparisons,
            "sources": code,
            "receipts_sha256": digest(hashes),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summarize()
    else:
        run(records.job_index(args.index, 20))
