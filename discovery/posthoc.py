"""Post hoc checks of three anatomical leads. Descriptive uncertainty only."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from arborst.common import digest, hash_files, require, sha, verify
from biology import allocation, geometry
from refinement import records

from . import contrasts, core, stats

CACHE = core.CACHE / "posthoc"
PUBLIC = core.RESULT / "posthoc.json"
STROMA = ("local", "same", "same_r", "same_rq", "overlap_r", "overlap_rq")
RADIAL = ("base", "same", "common", "displaced", "ten", "centroid_adjusted", "centroid_local")
XY = ["x_um", "y_um"]


def sources():
    return hash_files(
        [
            Path(__file__),
            *(Path("discovery") / f"{s}.py" for s in ("core", "stats", "contrasts", "space", "labels")),
            core.RESULT / "summary.json",
            Path("biology/geometry.py"),
            Path("biology/allocation.py"),
        ]
    )


def support(left, right, key):
    """Mark every subject in a shared stratum on the two-armed subset."""
    n = key.max(initial=-1) + 1
    return (np.bincount(key[left], minlength=n)[key] > 0) & (
        np.bincount(key[right], minlength=n)[key] > 0
    )


def neighborhood(t):
    """Disentangle composition of the comparison set from the change of strata."""
    a = t[t.distance_um.le(40)].reset_index(drop=True)
    y = contrasts.t_neighbor(a, 30)
    k0 = stats.codes(a.profile_id)
    bins = np.ceil(a.distance_um / 10)
    kr = stats.codes(a.profile_id, bins)
    kq = stats.codes(a.profile_id, bins, a.nonccl)
    kl = contrasts.spatial(a, 250, 0, bins)
    out = {}
    for label, den, pos in [
        ("frc", a.fibroblast, a.frc),
        ("ccl", a.rna_fibroblast, a.ccl),
        ("strict", a.rna_fibroblast & a.fibroblast, a.ccl),
    ]:
        u, v = (den & pos).to_numpy(), (den & ~pos).to_numpy()
        same_r = support(u, v, kr)
        same_q = support(u, v, kq)
        for case, key, scope in [
            ("local", kl, True),
            ("same", k0, True),
            ("same_r", kr, True),
            ("same_rq", kq, True),
            ("overlap_r", k0, same_r),
            ("overlap_rq", k0, same_q),
        ]:
            out[f"{label}_{case}"] = stats.match(u & scope, v & scope, y, key)
        for case, flag in [("t_rna", "rna_t"), ("mac", "macrophage")]:
            out[f"{label}_{case}"] = stats.match(u, v, contrasts.t_neighbor(a, 30, flag), kr)
    return out


def radial(t, partition):
    """Check centroids, a displaced coordinate control and a two-lineage balance."""
    coords = t[XY].to_numpy()
    shifted = partition.query(coords + (80.0, 0.0))
    common = (shifted.owner >= 0) & (shifted.component == t.support_component.to_numpy())
    local = contrasts.spatial(t)
    center = np.floor(t.seed_um / 5)
    d0 = t.distance_um
    f3 = t.frc
    myeloid = (t.CD163 + t.CD68).ge(2) & (t.CD3E + t.CD3G).eq(0)
    out = {}
    for label in RADIAL:
        d = shifted.distance if label == "displaced" else d0
        scope = common if label in ("common", "displaced") else np.ones(len(d), bool)
        if label in ("ten", "centroid_adjusted", "centroid_local"):
            near, far = scope & (d <= 10), scope & (d > 10) & (d <= 30)
        else:
            near, far = scope & (d <= 20), scope & (d > 40) & (d <= 80)
        key = local
        if label == "same":
            key = stats.codes(t.profile_id)
        elif label == "centroid_adjusted":
            key = contrasts.spatial(t, 250, 0, center)
        elif label == "centroid_local":
            key = stats.codes(t.profile_id, center)
        for name, num, den in [
            ("t_mac", t.t_cell, t.t_cell | t.macrophage),
            ("rna_ratio", t.rna_t, t.rna_t | myeloid),
            ("mac_immune", t.macrophage, t.immune),
            ("t_if", t.t_cell, t.pool),
            ("immune_if", t.immune, t.pool),
            ("frc", f3, t.fibroblast),
            ("ccl", t.ccl, t.rna_fibroblast),
            ("atlas", t.matched, np.ones(len(d), bool)),
        ]:
            out[f"{name}_{label}"] = stats.match(near & den, far & den, num, key)
    return out


def profile_pairs(p, maximum=400, typed=False, strict=False):
    """Maximum-cardinality, then minimum-cost matching with no profile reuse.

    Each endpoint has an assigned 40 µm territory before looking at expression
    in neighboring cells. Do not require a positive outcome or any cells.
    """
    positive = p.adhesion.gt(0)
    ok = p.n_src.gt(0) & p.area_um2.ge(500) & p.src_depth.gt(0) & p.length_um.gt(0)
    if typed:
        ok &= p.type.gt(0)
    if strict:
        ok &= p.n_src.eq(p.n_ve)
    first = p.loc[positive & ok]
    second = p.loc[~positive & ok]
    if not len(first) or not len(second):
        return p.iloc[:0], p.iloc[:0], np.array([])
    distance = cdist(first[XY], second[XY])
    allow = distance <= maximum
    for col in ["support_component", "n_src"] + (["type"] if typed else []):
        allow &= first[col].to_numpy()[:, None] == second[col].to_numpy()
    cost = distance / maximum
    for col in ("area_um2", "src_depth", "length_um"):
        diff = np.abs(np.log2(first[col].to_numpy()[:, None] / second[col].to_numpy()))
        allow &= diff <= 1
        cost += diff
    # A single impossible match costs more than the total cost of all possible pairs.
    a, b = linear_sum_assignment(np.where(allow, cost, 5.0 * (1 + min(len(first), len(second)))))
    selected = allow[a, b]
    a, b = a[selected], b[selected]
    return first.iloc[a], second.iloc[b], distance[a, b]


def paired(t, profiles, shell):
    """Within-section pairs. Estimate cell rates per area, with zeros kept."""
    p = profiles.copy()
    near = t[t.distance_um <= 40]
    for name in (
        "t_cell",
        "immune",
        "macrophage",
        "frc",
        "rna_t",
        "pool",
        "fibroblast",
        "matched",
        "rna_fibroblast",
    ):
        p[name] = p.profile_id.map(near.groupby("profile_id")[name].sum()).fillna(0)
    # Aggregate outer rings on these pairs to assess whether the whole area is inflamed.
    outer = shell[shell.shell == "40-80"].set_index("profile_id")
    p["area_far"] = p.profile_id.map(outer.area_um2)
    p["t_far"] = p.profile_id.map(
        t[(t.distance_um > 40) & (t.distance_um <= 80)].groupby("profile_id").t_cell.sum()
    ).fillna(0)
    out, qc = {}, {}
    for mode, opts in [
        ("base", {}),
        ("close", {"maximum": 200}),
        ("typed", {"typed": True}),
        ("strict", {"strict": True}),
    ]:
        a, b, dist = profile_pairs(p, **opts)
        require(
            a.profile_id.is_unique
            and b.profile_id.is_unique
            and not set(a.profile_id).intersection(b.profile_id),
            "Reused profile",
        )
        qc[mode] = {
            "pairs": len(a),
            "distance": dist.tolist(),
            "area_1": float(a.area_um2.sum()),
            "area_0": float(b.area_um2.sum()),
        }
        for k, num, den, scale in (
            ("t_density", "t_cell", "area_um2", 1e6),
            ("fibro_density", "fibroblast", "area_um2", 1e6),
            ("mac_density", "macrophage", "area_um2", 1e6),
            ("rna_t_density", "rna_t", "area_um2", 1e6),
            ("immune_density", "immune", "area_um2", 1e6),
            ("t_if", "t_cell", "pool", 1),
            ("t_immune", "t_cell", "immune", 1),
            ("t_far", "t_far", "area_far", 1e6),
            ("capture", "src_depth", None, 1),
            ("length", "length_um", None, 1),
            ("size", "area_um2", None, 1),
        ):
            support_mask = np.ones(len(a), dtype=bool)
            if den is not None:
                min_val = 500 if den == "area_far" else 1
                support_mask = (a[den].to_numpy() >= min_val) & (b[den].to_numpy() >= min_val)
            n = int(support_mask.sum())
            values = []
            for frame in (a, b):
                f = frame.loc[support_mask]
                values.append(float((scale * f[num] / (f[den] if den else 1.0)).mean()) if n else None)
            x, y = values
            out[f"{mode}_{k}"] = {
                "eligible": len(a) * 2,
                "used1": n,
                "used0": n,
                "weight": n,
                "strata": n,
                "left": x,
                "right": y,
                "delta": x - y if n else None,
            }
    return out, qc


def run(i):
    start = time.monotonic()
    code = sources()
    row = core.roster()[i]
    t, p, shells, _, files = core.load(row)
    f, roster, _ = allocation.setup()
    shapes, _, mask, origin = allocation.load(f, roster[i])
    part = geometry.Partition(shapes, mask, section=row["section"], origin_um=origin)
    require(
        np.array_equal(part.table[part.keep].profile_id, p.profile_id)
        and np.allclose(part.query(t[XY].to_numpy()).distance, t.distance_um),
        "Geometry changed",
    )
    pairs, qc = paired(t, p, shells)
    shared = {"near": int(t.distance_um.le(20).sum()), "q20": int(t.q20.sum())}
    rates = {}
    for kind in ("t_cell", "macrophage", "immune", "frc"):
        vals = []
        for label in ("0-20", "40-80"):
            area = float(shells.loc[shells.shell.eq(label), "area_um2"].sum())
            vals.append(float(t.loc[t.shell.eq(label), kind].sum() * 1e6 / area))
        rates[kind] = vals
    verify({**code, **files})
    records.seal(
        CACHE / f"{i:02d}.json",
        {
            "index": i,
            "inputs": files,
            "code": code,
            "results": {"radial": radial(t, part), "stroma": neighborhood(t), "pairs": pairs},
            "rates": rates,
            "pairing": qc,
            "support": shared,
            **records.usage(start),
        },
    )
    print("Verified", i, {k: v["pairs"] for k, v in qc.items()})


def summarize():
    data, hashes, catalog = [], [], core.roster()
    code = sources()
    for i in range(len(catalog)):
        f = CACHE / f"{i:02d}.json"
        rec = records.receipt(f)
        require(rec["index"] == i and rec["code"] == code, "Stale post hoc section")
        data.append(rec)
        hashes.append(sha(f))
    output = {}
    for category in ("radial", "stroma", "pairs"):
        out = {}
        for key in data[0]["results"][category]:
            rows = [
                {
                    **{k: r[k] for k in ("section", "donor", "scan", "condition")},
                    **part["results"][category][key],
                }
                for r, part in zip(catalog, data, strict=True)
            ]
            threshold = {"radial": 5.0, "stroma": 1.0, "pairs": 3.0}[category]
            if key.endswith(("centroid_adjusted", "centroid_local")):
                threshold = 5.0
            v = stats.summarize(rows, threshold)
            v.pop("sign")
            v.pop("flip")
            v["ad_lesion"] = stats.summarize(
                [r for r in rows if r["condition"] == "AD_Lesional"], threshold, full=False
            )
            out[key] = v
            print(
                category,
                key,
                v["n"],
                v["pos"],
                v["neg"],
                v["used1"],
                v["used0"],
                *(round(v[k], 6) if v[k] is not None else None for k in ("left", "right", "mean")),
            )
        output[category] = out
    qc = {}
    for key in data[0]["pairing"]:
        parts = [p["pairing"][key] for p in data]
        d = [x for p in parts for x in p["distance"]]
        qc[key] = {
            "total_pairs": len(d),
            "median_separation_um": float(np.median(d)) if d else None,
            "included_pairs": output["pairs"][key + "_t_density"]["used1"],
        }
    density = {}
    for k in data[0]["rates"]:
        frame = pd.DataFrame([p["rates"][k] for p in data], columns=["near", "far"])
        pooled = frame.groupby([r["donor"] for r in catalog]).mean()
        density[k] = {
            "near": float(pooled.near.mean()),
            "far": float(pooled.far.mean()),
            "ratio_of_means": float(pooled.near.mean() / pooled.far.mean()),
            "positive": int((pooled.near > pooled.far).sum()),
            "donors": len(pooled),
        }
    records.seal(
        PUBLIC,
        {
            "scope": "post_hoc_descriptive",
            "tests": output,
            "density": density,
            "pairing": qc,
            "status": "verified",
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
