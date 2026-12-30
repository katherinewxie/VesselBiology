"""Post hoc depth ordering and exact attribution of the CCL19 detection gradient.

All comparisons are descriptive. No claim of temporal ordering or state transition.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from arborst.common import digest, hash_files, readj, require, sha, verify
from refinement import records

from . import atlas, atlas_data, atlas_position, contrasts, core, stats

PLAN = Path("discovery/ordering_plan.json")
OUT = core.RESULT / "ordering.json"
CACHE = core.CACHE / "ordering"
LIMIT = readj(PLAN)["threshold"]
KEYS = ("t_mac", "f3_other", "rna_ccl", "t_f3")
MODES = ("base", "r20", "r80", "gap", "size", "rna", "equal", "B", "C")
XMODES = ("base", "r25", "r85", "equal")


def sources():
    return hash_files(
        [
            PLAN,
            Path(__file__),
            *(
                Path("discovery") / (k + ".py")
                for k in (
                    "atlas",
                    "atlas_data",
                    "atlas_position",
                    "labels",
                    "space",
                    "core",
                    "contrasts",
                    "stats",
                )
            ),
            core.RESULT / "atlas.json",
            core.RESULT / "atlas_verify.json",
        ]
    )


def ordered(d, owner, first, second, *, added=None, equal=False, audit=False):
    """Within-owner rank probability. Give each exact tie half weight."""
    d, owner, first, second = map(np.asarray, (d, owner, first, second))
    require(
        d.ndim == 1
        and owner.shape == first.shape == second.shape == d.shape
        and first.dtype == second.dtype == bool
        and not (first & second).any(),
        "Expected disjoint cell groups",
    )
    use = first | second
    require(np.isfinite(d[use]).all() and (d[use] > 0).all(), "Invalid exterior distances")
    ix = [owner[use]]
    if added is not None:
        ix.append(np.asarray(added)[use])
    k = stats.codes(*ix) if use.any() else np.array([], dtype=int)
    a, b, identity, distance = first[use], second[use], owner[use], d[use]
    n = k.max(initial=-1) + 1
    m, r = (np.bincount(k[mask], minlength=n) for mask in (a, b))
    valid = (m > 0) & (r > 0)
    result = {
        "eligible": int(use.sum()),
        "used1": int(m[valid].sum()),
        "used0": int(r[valid].sum()),
        "strata": int(valid.sum()),
        "profiles": len(np.unique(identity[valid[k]])),
        "weight": 0.0,
        "probability": None,
        "first": None,
        "second": None,
        "difference": None,
    }
    if not valid.any():
        return result
    rank = pd.Series(distance).groupby(k).rank(method="average", ascending=False).to_numpy()
    win = np.bincount(k[a], weights=rank[a], minlength=n) - m * (m + 1) / 2
    score = win[valid] / (m[valid] * r[valid])
    require(np.all((score >= 0) & (score <= 1)), "Impossible pair score")
    if audit:
        # Count every comparison directly, without ranks.
        rows = np.argsort(k)
        start = np.r_[0, np.cumsum(m + r)]
        for g in np.flatnonzero(valid):
            ids = rows[start[g] : start[g + 1]]
            gaps = distance[ids[b[ids]]][None, :] - distance[ids[a[ids]]][:, None]
            require(2 * win[g] == (2 * np.sum(gaps > 0) + np.sum(gaps == 0)), "Pair count disagreement")
    size = m[valid] * r[valid] / (m[valid] + r[valid])
    w = np.ones_like(size) if equal else size
    x, y = (
        np.bincount(k[mask], weights=distance[mask], minlength=n)[valid] / n0[valid]
        for mask, n0 in ((a, m), (b, r))
    )
    return {
        **result,
        "weight": float(w.sum()),
        "probability": float(np.average(score, weights=w)),
        "first": float(np.average(x, weights=w)),
        "second": float(np.average(y, weights=w)),
        "difference": float(np.average(x - y, weights=w)),
    }


def components(t):
    """Split CCL19-positive numerator on a common denominator and common matched support."""
    near = (t.distance_um > 0) & (t.distance_um <= 20)
    far = (t.distance_um > 40) & (t.distance_um <= 80)
    out = {}
    for name, denominator in [
        ("atlas", t.fibroblast),
        ("rna", t.rna_fibroblast),
        ("concordant", t.fibroblast & t.rna_fibroblast),
    ]:
        for mode in ("base", "capture"):
            columns = [t.nonccl] if mode == "capture" else []
            key = contrasts.spatial(t, 250, 0, *columns)
            group = {
                tag: stats.match(near & denominator, far & denominator, flag, key)
                for tag, flag in [("total", t.ccl), ("f3", t.ccl & t.frc), ("other", t.ccl & ~t.frc)]
            }
            for pos in ("left", "right", "delta"):
                if group["total"][pos] is not None:
                    require(
                        abs(group["total"][pos] - group["f3"][pos] - group["other"][pos]) < 1e-12,
                        "Not an additive partition",
                    )
            out[f"{name}_{mode}"] = group
    return out


def walls(t, mode):
    require(mode in MODES, "Unknown wall variant")
    lo = 5 if mode == "gap" else 0
    hi = {"r20": 20, "r80": 80}.get(mode, 40)
    d = t.distance_um
    keep = (d > lo) & (d <= hi)
    bins = None
    if mode == "size":
        require((t.area_um2 > 0).all() and np.isfinite(t.area_um2).all(), "Missing cell area")
        bins = np.floor(np.sqrt(t.area_um2 / np.pi))
    elif mode == "rna":
        bins = t.nonccl
    masks = {
        "t_mac": (t.t_cell, t.macrophage),
        "f3_other": (t.frc, t.fibroblast & ~t.frc),
        "rna_ccl": (t.rna_fibroblast & t.ccl, t.rna_fibroblast & ~t.ccl),
        "t_f3": (t.t_cell, t.frc),
    }
    return {
        key: ordered(
            d, t.profile_id, keep & x, keep & y, added=bins, equal=mode == "equal", audit=mode == "base"
        )
        for key, (x, y) in masks.items()
    }


def run(i):
    code = sources()
    row = core.roster()[i]
    t, _, _, alt, files = core.load(row, variants=True)
    out = {mode: walls(alt.get(mode, t), mode) for mode in MODES}
    parts = components(t)
    verify(files)
    verify(code)
    records.seal(
        CACHE / f"{i:02d}.json", {"index": i, "data": files, "code": code, "walls": out, "parts": parts}
    )
    print(i, len(t), "cells", len(out), "specifications")


def extra():
    """Separate donor group with a nearest marked endothelial center as anchor."""
    code = sources()
    source = records.receipt(atlas.OUT)
    verify(source["sources"])
    selection, frames, qc = atlas_data.samples()
    require(qc == source["linkage"], "Additional donor input changed")
    people = sorted(
        {r["donor"] for r in selection.values()}, key=lambda d: digest(["atlas-centroid-check-v1", d])
    )
    names = {d: f"X{j + 1:02d}" for j, d in enumerate(people)}
    chosen = {s: r for s, r in selection.items() if r["group"] in atlas_data.NEW}
    data, _ = atlas_position.layout({s: frames[s] for s in chosen})
    results = []
    for i, (s, z) in enumerate(sorted(data.items())):
        xy = z["xy"]
        d, owner = cKDTree(xy[z["ve"]]).query(xy)
        require(np.allclose(d, z["distance"], atol=1e-9, rtol=0), "Landmark mismatch")
        epi = z["epithelial_distance"]
        valid = z["connected"] & ~z["tied"] & z["nonve"] & np.isfinite(epi) & (epi > 20) & (d > 0)
        row = {"section": i, "donor": names[chosen[s]["donor"]], "scan": chosen[s]["run"]}
        tests = {
            "t_mac": (z["t_cell"], z["macrophage"]),
            "f3_other": (z["frc"], z["fibroblast"] & ~z["frc"]),
            "t_f3": (z["t_cell"], z["frc"]),
        }
        for mode, cap in [("base", 45), ("r25", 25), ("r85", 85), ("equal", 45)]:
            keep = valid & (d <= cap)
            row[mode] = {
                k: ordered(d, owner, keep & x, keep & y, equal=mode == "equal", audit=mode == "base")
                for k, (x, y) in tests.items()
            }
        results.append(row)
    require(len(results) == 22 and len({v["donor"] for v in results}) == 9, "Changed extra sample set")
    verify(code)
    records.seal(CACHE / "extra.json", {"code": code, "observations": results})
    print("Extra samples", len(results))


def describe(values, center=0.0):
    values = np.asarray(values, dtype=float)
    require(np.isfinite(values).all(), "Invalid depth statistic")
    if len(values) == 0:
        return {"mean": None, "ci": None, "pos": 0, "neg": 0, "loo": None}
    avg = float(values.mean())
    interval, loo = None, None
    if len(values) > 1:
        sample = np.random.default_rng(stats.SEED).choice(values, (stats.BOOT, len(values))).mean(axis=1)
        interval = np.quantile(sample, [0.025, 0.975]).tolist()
        omits = (values.sum() - values) / (len(values) - 1)
        loo = [float(omits.min()), float(omits.max())]
    return {
        "mean": avg,
        "ci": interval,
        "loo": loo,
        "pos": int((values > center + 1e-12).sum()),
        "neg": int((values < center - 1e-12).sum()),
    }


def aggregate(rows):
    require(len({r["section"] for r in rows}) == len(rows), "Duplicate section")
    valid = [r for r in rows if r["weight"] >= LIMIT]
    groups = defaultdict(list)
    for row in valid:
        groups[row["donor"]].append(row)
    donors = []
    for donor, matched in sorted(groups.items()):
        estimates = {
            k: float(np.mean([r[k] for r in matched]))
            for k in ("probability", "first", "second", "difference")
        }
        require(
            abs(estimates["first"] - estimates["second"] - estimates["difference"]) < 1e-10,
            "Inconsistent mean gap",
        )
        donors.append({"donor": donor, "sections": len(matched), **estimates})
    return {
        "n": len(donors),
        "donors": donors,
        "sections": len(valid),
        "available": sum(r["eligible"] for r in rows),
        **{k: sum(r[k] for r in valid) for k in ("used1", "used0", "profiles", "strata")},
        **{
            k: describe([r[k] for r in donors], 0.5 if k == "probability" else 0.0)
            for k in ("probability", "difference", "first", "second")
        },
    }


def combine(rows, modes):
    results = {}
    for k in rows[0]["base"]:
        results[k] = {
            mode: aggregate([{"section": r["section"], "donor": r["donor"], **r[mode][k]} for r in rows])
            for mode in modes
        }
        a = results[k]["base"]
        print(k, a["n"], a["profiles"], "P", a["probability"], "gap", a["difference"])
    return results


def split_effects(parts, primary):
    estimates = {}
    for label in parts[0]["parts"]:
        fields = {}
        for group in ("total", "f3", "other"):
            values = [{**r["id"], **r["parts"][label][group]} for r in parts]
            v = stats.summarize(values, threshold=LIMIT)
            for key in ("flip", "sign"):
                v.pop(key)
            fields[group] = v
        for name in ("left", "right", "mean"):
            require(
                abs(fields["total"][name] - fields["f3"][name] - fields["other"][name]) < 1e-12,
                "Change in additive split",
            )
        for key in ("sections", "n", "strata", "used0", "used1"):
            require(len({v[key] for v in fields.values()}) == 1, "Unequal denominators")
        estimates[label] = fields
        print(label, [v["mean"] for v in fields.values()])
    for label, k in [("atlas", "check_cc_f"), ("rna", "radial_ccl19_rna")]:
        expected = primary["tests"][k]
        for mode, result in (
            ("base", expected["primary"]),
            ("capture", expected["sensitivity"]["capture"]),
        ):
            val = estimates[f"{label}_{mode}"]["total"]
            require(abs(val["mean"] - result["mean"]) < 1e-12, "CCL19 denominator replay failed")
    actual = estimates["concordant_base"]["total"]
    require(
        abs(actual["mean"] - primary["tests"]["radial_ccl19_rna"]["sensitivity"]["concordant"]["mean"])
        < 1e-12,
        "CCL19 among concordant cells does not reconcile",
    )
    return estimates


def summary():
    plan = readj(PLAN)
    require(
        plan["threshold"] == LIMIT == 5
        and plan["seed"] == stats.SEED
        and plan["bootstrap"] == stats.BOOT,
        "Changed plan",
    )
    code = sources()
    primary = records.receipt(core.RESULT / "summary.json")
    verify(primary["sources"])
    roster = core.roster()
    rows, parts, records_sha = [], [], []
    for i, meta in enumerate(roster):
        path = CACHE / f"{i:02d}.json"
        rec = records.receipt(path)
        require(rec["code"] == code and rec["index"] == i, "Stale depth data")
        verify(rec["data"])
        records_sha.append(sha(path))
        identity = {k: meta[k] for k in ("section", "donor", "scan")}
        rows.append({**identity, **rec["walls"]})
        parts.append({"id": identity, "parts": rec["parts"]})
    added = records.receipt(CACHE / "extra.json")
    require(added["code"] == code, "Stale extra comparisons")
    records_sha.append(sha(CACHE / "extra.json"))
    main = combine(rows, MODES)
    new = combine(added["observations"], XMODES)
    split = split_effects(parts, primary)
    require(
        tuple(sorted(main)) == tuple(sorted(KEYS)) and set(new) == set(KEYS) - {"rna_ccl"},
        "Incomplete comparisons",
    )
    verify(code)
    records.seal(
        OUT,
        {
            "status": "verified",
            "scope": "post_hoc_relative_position_only",
            "sources": {**code, **hash_files([core.RESULT / "summary.json"])},
            "private_receipts": digest(records_sha),
            "plan": plan,
            "walls": main,
            "additional_centers": new,
            "decomposition": split,
            "verified": "Direct all-pairs checks of the primary ranks for every shared owner in both samples. CCL19 matched denominators and point estimates reconcile with the primary study.",
            "limits": [
                "Selected co-present populations",
                "F3 labeling could use CCL19",
                "Cell area and centroid location depend on segmentation",
                "Assay and atlas shared",
            ],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--summary", action="store_true")
    action.add_argument("--extra", action="store_true")
    action.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.summary:
        summary()
    elif args.extra:
        extra()
    else:
        run(records.job_index(args.index, 20))
