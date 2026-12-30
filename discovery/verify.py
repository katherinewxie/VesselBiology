"""Independent audit of the exploratory wall contrasts on fixed Stage I geometry.

No production comparison, shuffle or inference functions are imported here.
Rebuild exposures from the archived sources. Audit the cache at assigned
centroids without attempting to resegment tissue or adjudicate any wall.
"""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from math import comb, fsum
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import false_discovery_control

from arborst.common import digest, hash_files, readj, require, sha, verify
from refinement import records
from visual_review.extract import Frozen

ROOT = Path("runs/cache/discovery")
RESULT = Path("results/discovery")
SUMMARY = RESULT / "summary.json"
OUT = RESULT / "verify.json"
BANDS = ("0-20", "20-40", "40-80", "80-150", "150+")
COORD = ["x_um", "y_um"]
N_NEW = 2048
TOL = 1e-10


def compare(expected, actual, name="result"):
    """Check the requested fields with a strict absolute tolerance. Return the worst error."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(expected) <= set(actual), f"Missing fields at {name}")
        return max((compare(v, actual[k], f"{name}.{k}") for k, v in expected.items()), default=0.0)
    if isinstance(expected, (list, tuple)):
        require(len(expected) == len(actual), f"Length mismatch at {name}")
        return max((compare(v, actual[i], name) for i, v in enumerate(expected)), default=0.0)
    if expected is None or isinstance(expected, str):
        require(expected == actual, f"Mismatch at {name}")
        return 0.0
    error = abs(expected - actual)
    require(error <= TOL, f"Mismatch at {name} ({expected} vs {actual})")
    return float(error)


def balanced(use, exposure, event, strata):
    """Count cross-arm pairs in each stratum, each pair worth 1 / stratum size."""
    groups = defaultdict(lambda: [0, 0, 0, 0])
    for i in np.flatnonzero(use):
        z = int(exposure[i])
        counts = groups[strata[i]]
        counts[z] += 1
        counts[z + 2] += int(event[i])
    kept = [c for c in groups.values() if c[0] and c[1]]
    w = sum((Fraction(a * b, a + b) for a, b, _, _ in kept), Fraction())
    out = {
        "eligible": int(np.sum(use)),
        "used1": sum(c[1] for c in kept),
        "used0": sum(c[0] for c in kept),
        "strata": len(kept),
        "weight": float(w),
        "left": None,
        "right": None,
        "delta": None,
    }
    if not w:
        return out
    high = sum(Fraction(a * y, a + b) for a, b, _, y in kept) / w
    low = sum(Fraction(b * x, a + b) for a, b, x, _ in kept) / w
    return dict(
        out,
        left=float(high),
        right=float(low),
        delta=float(high - low),
        y1=sum(c[3] for c in kept),
        y0=sum(c[2] for c in kept),
    )


def classify(z):
    """Recode broad labels from their names and the marker rules from Q20 counts."""
    a = z.annotation.fillna("").astype(str)
    t = a.str.match(r"^(T$|TRM_|T_|Tc|Th|Tnaive|Treg)")
    dc = a.str.match(r"^(cDC|MigDC|MoDC|TransitionalDC|pDC|LC$)")
    mac = a.str.startswith("Mac")
    mast = a == "Mast cell"
    immune = (
        t
        | dc
        | mac
        | mast
        | a.str.startswith("ILC")
        | a.isin(["NK", "Bcell", "Plasma cell", "Neutrophil", "Monocyte"])
    )
    fibro = a.str.match(r"^F[0-9]")
    cd3 = z.CD3E + z.CD3G
    rna_t = (cd3 > 0) & ((cd3 + z.CD2 + z.CD5 + z.CD7 + z.CD247) >= 2)
    rna_f = (cd3 == 0) & ((z.PDGFRA + z.DPT + z.PI16) > 0)
    rna_f &= np.count_nonzero(z[["PDGFRA", "DPT", "PI16", "COL5A1", "COL5A2", "CDH11"]], axis=1) >= 2
    flags = {
        "t_cell": t,
        "dendritic": dc,
        "macrophage": mac,
        "mast": mast,
        "immune": immune,
        "fibroblast": fibro,
        "pericyte": a.str.startswith("Pericyte"),
        "matched": a.ne(""),
        "blood": a.str.startswith("VE"),
        "rna_t": rna_t,
        "rna_fibroblast": rna_f,
    }
    for k, v in flags.items():
        require(np.array_equal(z[k], v), f"Different label rule for {k}")
    flags.update(
        frc=a.eq("F3: FRC-like"), pool=immune | fibro, ccl=z.CCL19 > 0, cd3=cd3 > 0, qok=z.q20 >= 20
    )
    return pd.DataFrame(flags)


def profile_markers(cells, labels, outer, pairs, ids):
    """Recover profile attributes from the original blood-call barcodes."""
    keys = dict(zip(cells.cell_id, range(len(cells)), strict=True))
    require(len(keys) == len(cells), "Repeated barcode")
    source = [
        (name, keys[barcode])
        for name, group in zip(outer.index, outer.source_cell_ids, strict=True)
        for barcode in group
    ]
    require(
        len(source) == len(pairs) == len(set(source))
        and set(source) == set(zip(pairs.profile_id, pairs.cell_id, strict=True)),
        "Source index mismatch",
    )
    rows = [j for _, j in source]
    require(cells.call.iloc[rows].eq("blood").all(), "Unexpected profile source")
    groups = defaultdict(list)
    for name, idx in source:
        groups[name].append(idx)
    raw_names = labels.annotation.fillna("").astype(str).to_numpy()
    signals = labels[["SELE", "SELP", "ICAM1"]].to_numpy()
    props = []
    for name in ids:
        idx = groups[name]
        kinds = set(raw_names[idx])
        typed = {k for k in kinds if k.startswith("VE")}
        venous = bool(typed) and typed <= {"VE3_Ven", "VE3_Ven_APLN+"}
        cap = typed == {"VE4_Cap"}
        props.append((3 if venous else 4 if cap else 0, len(idx), signals[idx].any(), bool(typed)))
    return pd.DataFrame(props, index=ids, columns=["type", "n", "active", "has_ve"])


def spatial_check(f, sec, row, cells, owners, outer):
    """Check assigned support, distance to the assigned exterior and epithelial depth bin."""
    folder = f"data/derived/inputs/{sec}"
    grid = readj(f.source(folder + "/grid.json"))["grid"]
    require(grid["pitch"] == 1, "Unexpected pixel pitch")
    xy = cells[COORD].to_numpy()
    px = np.floor(xy - [grid["x0"], grid["y0"]]).astype(int)[:, ::-1]
    with np.load(f.source(folder + "/support.npz")) as z:
        epi = z["epithelial"]
        mask = z["dermis"] & z["tissue"] & ~z["forbidden"] & ~epi
    with np.load(f.source(f"data/derived/registration/{sec}/support.npz")) as z:
        mask &= z["valid"]
    with np.load(f.source(row["path"] + "/masks.npz", row["masks_sha256"])) as z:
        mask &= z["support"]
    require(((px >= 0) & (px < mask.shape)).all(), "Off-grid cell")
    component = ndimage.label(mask)[0][tuple(px.T)]
    require(
        (component > 0).all() and np.array_equal(component, cells.support_component),
        "Tissue component mismatch",
    )
    edge = np.argwhere(epi & ~ndimage.binary_erosion(epi))
    depth = cKDTree(edge).query(px)[0]
    bins = np.array([50, 150, 300, 600])
    require(
        np.array_equal(
            np.searchsorted(bins, depth, side="right"), np.searchsorted(bins, cells.epi_um, side="right")
        ),
        "Depth mismatch",
    )
    walls = shapely.from_wkb(outer.loc[owners.profile_id, "outer_wkb"].to_numpy())
    require(
        shapely.equals(walls, shapely.from_wkb(owners.outer_wkb.to_numpy())).all(),
        "Unexpected eligible exterior",
    )
    ix = pd.Index(owners.profile_id).get_indexer(cells.profile_id)
    require(
        (ix >= 0).all() and np.array_equal(owners.support_component.iloc[ix], component), "Missing owner"
    )
    pts = shapely.points(xy)
    dist = shapely.distance(pts, walls[ix])
    error = float(np.max(abs(dist - cells.distance_um.to_numpy())))
    require(error < 1e-8 and (dist > 0).all(), "Distance mismatch")
    for key in np.unique(component):
        group = component == key
        tree = shapely.STRtree(walls[owners.support_component.to_numpy() == key])
        ii, min_dist = tree.query_nearest(pts[group], return_distance=True, all_matches=False)
        require(
            len(min_dist) == group.sum()
            and np.allclose(dist[group][ii[0]], min_dist, atol=1e-8, rtol=0),
            "A nearer retained exterior exists",
        )
    return error


def rejoin(f, row, signed, checksum):
    """Build the exposures without calling the study's join or classification routines."""
    sec = row["section"]
    path = ROOT / "space" / sec
    source = records.receipt(path / "base.json")
    verify(source["outputs"])
    require(all(signed["data"][k] == v for k, v in source["outputs"].items()), "Input set mismatch")
    raw = pd.read_parquet(
        f.source(f"data/derived/inputs/{sec}/cells.parquet"), columns=["cell_id", "call", *COORD]
    )
    archive = pd.read_parquet(
        f.source(row["path"] + "/profiles.parquet", row["profiles_sha256"]),
        columns=["profile_id", "lineage", "source_cell_ids", "outer_wkb"],
    )
    outer = archive.loc[archive.lineage == "blood"].sort_values("profile_id")
    outer.index = [f"p{i:06d}" for i in range(len(outer))]
    p = ROOT / "labels" / f"{sec}.parquet"
    require(sha(p) == signed["data"][str(p)] == checksum, "Label hash mismatch")
    z = pd.read_parquet(p)
    require(
        np.array_equal(raw[COORD], z[COORD]) and np.array_equal(np.arange(len(raw)), z.cell_id),
        "Label row mismatch",
    )
    flag = classify(z)
    cell = pd.read_parquet(path / "cells.parquet")
    pp = pd.read_parquet(path / "profiles.parquet")
    require(
        cell.cell_id.is_unique
        and cell.section.eq(sec).all()
        and pp.section.eq(sec).all()
        and pp.profile_id.is_unique,
        "Repeated cell or incorrect sample",
    )
    ix = cell.cell_id.to_numpy()
    require(
        ix.min() >= 0
        and ix.max() < len(raw)
        and np.array_equal(raw[COORD].iloc[ix], cell[COORD])
        and np.array_equal(raw.call.iloc[ix] == "blood", cell.input_blood),
        "Broken cell assignment",
    )
    discrepancy = spatial_check(f, sec, row, cell, pp, outer)
    attrs = profile_markers(raw, z, outer, pd.read_parquet(path / "sources.parquet"), pp.profile_id)
    props = attrs.loc[cell.profile_id]
    shell = np.searchsorted([20, 40, 80, 150], cell.distance_um)
    require(np.array_equal(np.array(BANDS)[shell], cell.shell), "Wrong shell")
    extra = z[["CCL19", "q20"]].iloc[ix]
    joined = pd.concat([v.reset_index(drop=True) for v in (cell, flag.iloc[ix], props, extra)], axis=1)
    t = joined[~joined.input_blood].reset_index(drop=True)
    profile_counts = {
        "profiles": len(pp),
        "with_src": int((attrs.n > 0).sum()),
        "adhesion": int(attrs.active.sum()),
        "typed_ve3": int((attrs["type"] == 3).sum()),
        "typed_ve4": int((attrs["type"] == 4).sum()),
        "single": int((attrs.n == 1).sum()),
        "with_atlas_ve": int(attrs.has_ve.sum()),
    }
    compare(profile_counts, signed["desc"])
    for band in BANDS:
        pool = t[t.shell == band]
        fields = {k: int(pool[k].sum()) for k in flag if k not in ("blood", "qok", "cd3")}
        fields.update(
            cells=len(pool),
            original=int((cell.shell == band).sum()),
            rna_f_ccl=int((pool.rna_fibroblast & pool.ccl).sum()),
            atlas_f_ccl=int((pool.fibroblast & pool.ccl).sum()),
            both_f=int((pool.rna_fibroblast & pool.fibroblast).sum()),
            both_f_ccl=int((pool.rna_fibroblast & pool.fibroblast & pool.ccl).sum()),
            f3_ccl=int((pool.frc & pool.ccl).sum()),
        )
        compare(fields, signed["bands"][band])
    return t, pp.profile_id.tolist(), discrepancy


def neighbor(t):
    """Brute-force comparisons inside each profile, excluding the index cell."""
    hit = np.zeros(len(t), dtype=bool)
    xy = t[COORD].to_numpy()
    targets = t.t_cell.to_numpy()
    for ii in t.groupby("profile_id", sort=False).indices.values():
        d = cdist(xy[ii], xy[ii])
        np.fill_diagonal(d, np.inf)
        hit[ii] = np.any(d[:, targets[ii]] <= 30, axis=1)
    return hit


def keys(t, width, *extra):
    columns = [
        t.support_component,
        np.searchsorted([50, 150, 300, 600], t.epi_um, side="right"),
        np.floor(t.x_um / width),
        np.floor(t.y_um / width),
        *extra,
    ]
    return list(zip(*columns, strict=True))


def opportunities(t):
    """All 16 primary matched contrasts and all nine base measurement checks."""
    out = {}
    d = t.distance_um
    near = (d > 0) & (d <= 20)
    far = (d > 40) & (d <= 80)
    short = (d > 0) & (d <= 40)
    local = keys(t, 250)
    radius = np.ceil(d / 10)
    type_keys = keys(t, 500, radius)
    active_keys = keys(t, 500, radius, t.n)
    typed = t["type"].isin([3, 4]) & short & (t.n > 0)
    outcomes = {
        "t_if": (t.pool, t.t_cell),
        "immune_if": (t.pool, t.immune),
        "t_immune": (t.immune, t.t_cell),
        "f3_f": (t.fibroblast, t.frc),
        "ccl19_rna": (t.rna_fibroblast, t.ccl),
        "dc_immune": (t.immune, t.dendritic),
        "mac_immune": (t.immune, t.macrophage),
        "mast_immune": (t.immune, t.mast),
    }
    for name, (den, y) in outcomes.items():
        out["radial_" + name] = balanced((near | far) & den, near, y, local)
        if name in ("t_if", "immune_if", "t_immune", "f3_f"):
            out["type_" + name] = balanced(typed & den, t["type"] == 3, y, type_keys)
        if name in ("t_if", "immune_if"):
            out["adhesion_" + name] = balanced(short & (t.n > 0) & den, t.active, y, active_keys)
    for name, den, event in [
        ("rna_t", t.qok, t.rna_t),
        ("rna_t_f", t.rna_t | t.rna_fibroblast, t.rna_t),
        ("cc_f", t.fibroblast, t.ccl),
        ("annotation", d > 0, t.matched),
        ("cd3", t.qok, t.cd3),
        ("ccl_f3", t.frc, t.ccl),
        ("pericyte", t.pericyte | t.pool, t.pericyte),
    ]:
        out["check_" + name] = balanced((near | far) & den, near, event, local)
    out["check_type_rna"] = balanced(typed & t.qok, t["type"] == 3, t.rna_t, type_keys)
    out["check_adhesion_rna"] = balanced(short & (t.n > 0) & t.qok, t.active, t.rna_t, active_keys)
    u = t.loc[short].reset_index(drop=True)
    y = neighbor(u)
    bins = np.searchsorted([50, 100, 200, 400, 800], u.q20 - u.CCL19, side="right")
    local = keys(u, 250, np.ceil(u.distance_um / 10), bins)
    out["ccl19_local"] = balanced(u.rna_fibroblast, u.ccl, y, local)
    out["ccl19_same"] = balanced(u.rna_fibroblast, u.ccl, y, u.profile_id)
    return out


def concentration(count):
    """Fully sort each draw, retaining zero-count profiles in the denominator."""
    values = np.sort(count, axis=-1)
    k = (values.shape[-1] + 4) // 5
    total = values.sum(axis=-1)
    require((total > 0).all(), "No concentration denominator")
    return values[..., -k:].sum(axis=-1) / total


def shuffled(owners, event, groups, n, seed, draws, fresh):
    """Replay count draws and independently permute binary cell labels in each stratum."""
    rng = np.random.default_rng(seed)
    other = np.random.default_rng([172341, *seed])
    base = np.zeros((draws, n), dtype=np.int32)
    check = np.zeros((fresh, n), dtype=np.int32)
    movable = 0
    strata = defaultdict(list)
    for i, key in enumerate(groups):
        strata[key].append(i)
    fixed = np.zeros(n, dtype=np.int32)
    for ii in strata.values():
        idx = owners[ii]
        values = event[ii]
        cases = int(values.sum())
        ix, sizes = np.unique(idx, return_counts=True)
        if len(ix) < 2 or cases == 0 or cases == len(ii):
            np.add.at(fixed, idx[values], 1)
            continue
        movable += len(idx)
        base[:, ix] += rng.multivariate_hypergeometric(sizes, cases, size=draws)
        trial = other.permuted(np.broadcast_to(values, (fresh, len(values))), axis=1)
        require(np.all(trial.sum(axis=1) == cases), "Shuffled label totals")
        starts = np.r_[0, np.cumsum(sizes[:-1])]
        check[:, ix] += np.add.reduceat(trial[:, np.argsort(idx)], starts, axis=1, dtype=np.int32)
    base += fixed
    check += fixed
    for matrix in (base, check):
        require(
            (matrix.sum(axis=1) == event.sum()).all()
            and (matrix <= np.bincount(owners, minlength=n)).all(),
            "Null capacity error",
        )
    return concentration(base), concentration(check), movable, len(strata)


def focal(t, ids, section, plan):
    results = {}
    zscores = []
    for j, (name, den, target) in enumerate(
        [("t_immune", "immune", "t_cell"), ("immune_if", "pool", "immune")]
    ):
        u = t[(t.distance_um <= 40) & t[den]]
        event = u[target].to_numpy()
        owner = pd.Index(ids).get_indexer(u.profile_id)
        strata = keys(u, 500, np.ceil(u.distance_um / 20))
        require(
            (owner >= 0).all() and event.sum() >= 5 and not event.all() and len(ids) >= 10,
            "Unsupported concentration section",
        )
        seed = [plan["seed"], section, 0, j]
        base, independent, movable, n_grp = shuffled(
            owner, event, strata, len(ids), seed, plan["permutations"], N_NEW
        )
        obs = float(concentration(np.bincount(owner[event], minlength=len(ids))))
        mc = base.std() / np.sqrt(len(base))
        pooled = np.hypot(mc, independent.std() / np.sqrt(len(independent)))
        gap = abs(base.mean() - independent.mean())
        require(gap <= 6 * pooled + 1e-12, "Direct permutation and count nulls disagree")
        zscores.append(float(gap / pooled) if pooled else 0.0)
        results["focal_" + name] = {
            "eligible": len(u),
            "used1": int(event.sum()),
            "used0": int((~event).sum()),
            "strata": n_grp,
            "profiles": len(ids),
            "top": (len(ids) + 4) // 5,
            "weight": movable,
            "movable": movable,
            "left": obs,
            "right": float(base.mean()),
            "delta": float(obs - base.mean()),
            "null_sd": float(base.std()),
            "null_mc_se": float(mc),
            "draws": len(base),
        }
    return results, zscores


def inference(values, seed, draws):
    """Enumerate sign flips and sign probabilities rather than calling binomtest."""
    n = len(values)
    pos = sum(x > 1e-12 for x in values)
    neg = sum(x < -1e-12 for x in values)
    result = {
        "n": n,
        "pos": pos,
        "neg": neg,
        "ties": n - pos - neg,
        "mean": None,
        "ci": None,
        "range": None,
        "loo": None,
        "sign": None,
        "flip": None,
    }
    if not n:
        return result
    result.update(mean=fsum(values) / n, range=[min(values), max(values)])
    if n < 2:
        return result
    removed = [fsum(values[:j] + values[j + 1 :]) / (n - 1) for j in range(n)]
    picks = np.random.default_rng(seed).integers(0, n, (draws, n))
    means = np.asarray(values)[picks].mean(axis=1)
    result.update(loo=[min(removed), max(removed)], ci=np.percentile(means, [2.5, 97.5]).tolist())
    m = pos + neg
    if m:
        probability = 2 * sum(comb(m, k) for k in range(min(pos, neg) + 1)) / 2**m
        extreme = 0
        for mask in range(2**n):
            signed = fsum((-v if mask & (1 << i) else v) for i, v in enumerate(values))
            extreme += abs(signed) >= abs(fsum(values)) - 1e-12
        result.update(sign=min(1.0, probability), flip=extreme / 2**n)
    return result


def adjusted(p):
    """Holm at each distinct threshold, plus an independent SciPy BH check."""
    vals = np.array([x if x is not None else 1.0 for x in p.values()], float)
    bh = false_discovery_control(vals, method="bh")
    out = {}
    for i, (name, x) in enumerate(p.items()):
        if x is None:
            out[name] = {"bh": None, "holm": None}
        else:
            peak = max(v * np.sum(vals >= v) for v in vals if v <= x)
            out[name] = {"bh": float(bh[i]), "holm": float(min(1.0, peak))}
    return out


def reduce_sections(data, minimum):
    """Recreate section filtering and equal donor weights, including available counts."""
    used = defaultdict(list)
    totals = {
        "available": 0,
        "total_sections": len(data),
        "sections": 0,
        "eligible": 0,
        "used1": 0,
        "used0": 0,
        "strata": 0,
    }
    for d, s, r in data:
        totals["available"] += r["eligible"]
        if r["weight"] < minimum or r["delta"] is None:
            continue
        totals["sections"] += 1
        for key in ("eligible", "used1", "used0", "strata"):
            totals[key] += r[key]
        used[d].append((s, r))
    donors = []
    for d, g in sorted(used.items()):
        (scan,) = {s for s, _ in g}
        high, low = (fsum(row[k] for _, row in g) / len(g) for k in ["left", "right"])
        donors.append(
            {
                "donor": d,
                "scan": scan,
                "sections": len(g),
                "left": high,
                "right": low,
                "delta": high - low,
                "used1": sum(r["used1"] for _, r in g),
                "used0": sum(r["used0"] for _, r in g),
            }
        )
    for field in ("left", "right"):
        totals[field] = fsum(d[field] for d in donors) / len(donors) if donors else None
    return donors, totals


def combined(data, key, plan):
    rows, result = reduce_sections(data, 1 if key == "ccl19_same" else 5)
    values = [row["delta"] for row in rows]
    result.update(inference(values, plan["seed"], plan["bootstrap"]))
    scans = sorted({r["scan"] for r in rows})
    by_scan = [float(np.mean([r["delta"] for r in rows if r["scan"] == s])) for s in scans]
    result.update(donors=rows, scan_means=by_scan)
    if key.startswith("check_"):
        result.pop("sign")
        result.pop("flip")
    if key.startswith("focal_"):
        result.update(
            movable=sum(r["movable"] for _, _, r in data if r["weight"] >= 5),
            max_mc_se=max(r["null_mc_se"] for _, _, r in data if r["weight"] >= 5),
        )
    return result


def summarize_checks(replay, stats, ledger, plan, meta):
    """Rebuild donor estimates and scan contrasts. Check sensitivity reductions separately."""
    family = plan["tests"]
    bases = {key: combined(data, key, plan) for key, data in replay.items()}
    corrected = adjusted({key: bases[key]["sign"] for key in family})
    for key, params in corrected.items():
        bases[key].update(params)
    errors = []
    n_scenarios = 0
    for key, row in bases.items():
        errors.append(compare(row, stats["tests"][key]["primary"], key))
        by_scenario = stats["tests"][key]["sensitivity"]
        for label, candidate in by_scenario.items():
            items = []
            for (donor, scan, _), entry, m in zip(replay[key], ledger, meta, strict=True):
                which = label
                if label in ("AD_Lesional", "AD", "S1", "S2"):
                    if label in ("S1", "S2") and scan != label:
                        continue
                    if label == "AD" and not m["condition"].startswith("AD_"):
                        continue
                    if label == "AD_Lesional" and m["condition"] != label:
                        continue
                    which = "base"
                items.append((donor, scan, entry["results"][key][which]))
            people, res = reduce_sections(items, 1 if key == "ccl19_same" else 5)
            values = [r["delta"] for r in people]
            res.update(
                n=len(values),
                mean=fsum(values) / len(values) if values else None,
                pos=sum(x > 1e-12 for x in values),
                neg=sum(x < -1e-12 for x in values),
            )
            errors.append(compare(res, candidate, key + " " + label))
            n_scenarios += 1
    return max(errors), n_scenarios, sum(len(x["donors"]) for x in bases.values())


def check_bands(rows, record):
    totals = {}
    for band in BANDS:
        pool = [r["bands"][band] for r in rows]
        sums = {k: sum(r[k] for r in pool) for k in pool[0]}
        compare(sums, record["bands"][band])
        for k, num in sums.items():
            totals[k] = totals.get(k, 0) + num
    compare(totals, record["totals"])


def check():
    manifest = hash_files(
        [
            Path(__file__),
            SUMMARY,
            Path("discovery/plan.json"),
            Path("results/discovery/labels.json"),
            Path("runs/discovery/plan.json"),
        ]
    )
    stats = records.receipt(SUMMARY)
    plan = readj("discovery/plan.json")
    verify(readj("runs/discovery/plan.json")["inputs"])
    verify(stats["sources"])
    verify(stats["outputs"])
    require(
        stats["family"] == plan["tests"]
        and len(set(stats["family"])) == 18
        and not stats["gate_modified"]
        and stats["status"] == "verified",
        "Unexpected result family",
    )
    frozen = Frozen()
    meta = sorted(
        [m for m in frozen.rows("manifests/folds.tsv") if m["role"] == "test" and m["design"] == "LODO"],
        key=lambda m: m["section"],
    )
    raw_maps = [
        r
        for r in frozen.rows("results/metrics/frozen_predictions.tsv")
        if (r["design"], r["role"], r["method"], r["variant"]) == ("LODO", "test", "A", "base")
    ]
    by_section = {row["section"]: row for row in raw_maps}
    people = sorted({r["donor"] for r in meta}, key=lambda name: digest(["exploratory-v1", name]))
    scans = sorted({r["scan"] for r in meta})
    require(
        len(people) == 8 and len(scans) == 2 and len(meta) == len(raw_maps) == len(by_section) == 20,
        "Incorrect cohort",
    )
    labels = records.receipt(RESULT / "labels.json")
    checksums = {}
    for i in range(labels["regions"]):
        chunk = records.receipt(ROOT / "labels" / f"region-{i:02d}.json")["outputs"]
        require(not set(chunk).intersection(checksums), "Overlapping label outputs")
        checksums.update(chunk)
    require(digest(checksums) == labels["private_output_manifest_sha256"], "Missing label outputs")
    replay = defaultdict(list)
    ledger = []
    sealed = {}
    scores = []
    errors = []
    distances = []
    n = 0
    for i, m in enumerate(meta):
        sec = m["section"]
        row = by_section[sec]
        require(row["fold"] == m["fold"] and row["donor"] == m["donor"], "Fold mismatch")
        path = ROOT / "effects" / f"{i:02d}.json"
        sealed[str(path)] = sha(path)
        item = records.receipt(path)
        require(
            item["index"] == i and all(stats["sources"][k] == v for k, v in item["code"].items()),
            "Different section implementation",
        )
        ledger.append(item)
        t, ids, error = rejoin(frozen, row, item, checksums[sec])
        distances.append(error)
        n += len(ids)
        local = opportunities(t)
        concentration_rows, z = focal(t, ids, i, plan)
        scores.extend(z)
        local.update(concentration_rows)
        require(set(local) == set(item["results"]) == set(stats["tests"]), "Missing checks")
        donor = f"D{people.index(m['donor']) + 1}"
        scan = f"S{scans.index(m['scan']) + 1}"
        for name, entry in local.items():
            errors.append(compare(entry, item["results"][name]["base"], name))
            replay[name].append((donor, scan, entry))
        print("Independent checks", i, len(t), len(local), round(max(z), 3), flush=True)
    require(digest(sealed) == stats["sealed_sections_sha256"], "Wrong section manifest")
    check_bands(ledger, stats)
    delta, scenarios, pairs = summarize_checks(replay, stats, ledger, plan, meta)
    require(stats["profile_support"]["profiles"] == n, "Wrong profile count")
    verify(manifest)
    verify(sealed)
    record = {
        "schema": "arborst.discovery.audit.v1",
        "status": "verified",
        "sources": manifest,
        "sections": len(meta),
        "donors": len(people),
        "primary_tests": len(stats["family"]),
        "measurement_checks": len(replay) - len(stats["family"]),
        "section_comparisons": len(errors),
        "donor_comparisons": pairs,
        "sensitivity_reductions": scenarios,
        "assigned_centroids": stats["totals"]["original"],
        "analysis_centroids": stats["totals"]["cells"],
        "retained_profiles": n,
        "max_wall_distance_error_um": max(distances),
        "max_statistic_error": max(max(errors), delta),
        "nulls": {
            "sections_by_target": len(scores),
            "replayed_draws_each": plan["permutations"],
            "independent_cell_permutations_each": N_NEW,
            "independent_seed_prefix": 172341,
            "max_abs_difference_in_pooled_mc_se": max(scores),
            "tolerance_mc_se": 6,
        },
        "checks": [
            "Stage I source barcodes, component membership, retained exterior and epithelial bins",
            "Cell labels, RNA gates, shell counts, source annotations and adhesion exposure",
            "Rational cross-arm pair weights and brute force profile-specific T neighbors",
            "Reranked concentration including zero counts, count replay and new cell permutations",
            "Section inclusion, donor and scan means, bootstrap, leave-one-out and exact signs",
            "All donor sign flips, BH and Holm over 18 tests, sensitivity aggregation",
        ],
        "limits": [
            "Fixed segmentation, contour selection, transcript assignments and atlas labels",
            "No new pixel-area integration or independent decisions about excluded objects",
            "Sensitivity values reaggregated from existing sections without remeasuring variants",
            "Numerical agreement cannot establish biological validity or exchangeability",
        ],
    }
    records.seal(OUT, record)
    print(
        "Audit complete", record["section_comparisons"], record["max_statistic_error"], record["nulls"]
    )


if __name__ == "__main__":
    check()
