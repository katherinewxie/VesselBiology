"""Weak supervision from registered stains alone. No predictor or patient inputs."""

from __future__ import annotations

import os
import resource
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

from .common import (
    CFG,
    DER,
    digest,
    hash_files,
    load_yaml,
    output_dir,
    readj,
    require,
    sha,
    verify,
    writej,
)

ROOT = DER / "references"
REGISTERED = DER / "registration"
CONFIG = CFG / "weak.yaml"
ORDER = ["blood_wall", "blood_lumen", "lymphatic_wall", "lymphatic_lumen"]
PROTEINS = ["cd31", "cd34", "collagen_iv", "sma", "podoplanin"]
UNKNOWN = -1
cv2.setNumThreads(max(1, int(os.getenv("SLURM_CPUS_PER_TASK", 2))))


def write_arrays(path, **data):
    """Low-level lossless NPZ. Explicit dtypes, no pickle."""
    with zipfile.ZipFile(
        path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=2, allowZip64=True
    ) as out:
        for k, a in data.items():
            with out.open(k + ".npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asarray(a), allow_pickle=False)


def ball(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def near(a, r):
    return cv2.dilate(a.astype(np.uint8), ball(r)) > 0


def close(a, r):
    return cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_CLOSE, ball(r)) > 0


def scaled_stains(images, domain, c):
    """Apply the same robust, slide-independent quantile procedure per section."""
    require(set(images) == set(PROTEINS), "Only the five prespecified protein channels are permitted")
    scaled = {}
    info = {}
    bad = {}
    for name in PROTEINS:
        im = images[name]
        require(im.shape == domain.shape, "Protein shape")
        artifact = near(im >= c["exclude_saturation_adu"], c["dilate_artifact_um"])
        a = cv2.GaussianBlur(im.astype(np.float32), (0, 0), sigmaX=c["smooth_um"])
        if name in ("cd31", "podoplanin"):
            k = c["background_width_um"]
            # Remove spatially broad haze while retaining thin endothelial lines.
            a -= cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        region = domain & ~artifact
        require(region.sum() > 100, "No clean area for normalization")
        lo, hi = np.percentile(a[region], c["anchors"])
        measured = hi - lo >= c["min_contrast_adu"]
        denom = max(hi - lo, c["min_contrast_adu"])
        info[name] = dict(
            low_adu=float(lo),
            high_adu=float(hi),
            usable=bool(measured),
            n_saturation=int((artifact & domain).sum()),
        )
        a -= float(lo)
        a /= float(denom)
        np.clip(a, 0, 3, out=a)
        a[artifact] = 0
        if not measured:
            a[:] = 0
        bad[name] = artifact
        scaled[name] = a
    return scaled, info, bad


def lumen_supported(region, wall, raw, compatible, marker, c):
    """Holes only become proxy lumen with a closed, circumferentially stained inner edge."""
    ring = near(region, 1) & ~region
    n = ring.sum()
    if not n:
        return False
    y, x = np.nonzero(region)
    ry, rx = np.nonzero(ring & wall & raw)
    if not len(ry):
        return False
    phi = np.arctan2(ry - y.mean(), rx - x.mean())
    sectors = np.floor((phi + np.pi) / (2 * np.pi) * c["n_sectors"]).astype(int) % c["n_sectors"]
    support = (
        len(np.unique(sectors)) / c["n_sectors"] >= c["min_sector_support"]
        and (wall & compatible)[ring].mean() >= c["min_lineage_rim"]
        and raw[ring].mean() >= c["min_direct_rim"]
    )
    if not support:
        return False
    return bool(
        np.median(marker[region])
        <= c["max_inside_fraction"] * max(np.median(marker[ring & wall]), 1.0e-5)
    )


def label_components(permissive, seed, compatible, marker, dapi, domain, c, lymph=False):
    """Hysteresis with conservative compact-blob rejection. Gaps are never filled as wall interiors."""
    params = c["component"]
    lum = c["lumen"]
    core = permissive & domain
    preliminary = close(core, params["closing_radius_um"]) & domain
    n, groups, stats, centers = cv2.connectedComponentsWithStats(
        preliminary.astype(np.uint8), connectivity=8
    )
    seed_size = np.bincount(groups[seed & core], minlength=n)
    keep = (stats[:, 4] >= params["min_wall_um2"]) & (seed_size >= params["min_seed_um2"])
    keep &= np.max(stats[:, 2:4], axis=1) >= params["min_diameter_um"]
    keep &= seed_size >= params["min_seed_fraction"] * stats[:, 4]
    keep[0] = False
    wall_ids = np.zeros(domain.shape, np.uint16)
    inner = np.zeros(domain.shape, bool)
    uncertain = np.zeros(domain.shape, bool)
    results = []
    counts = {
        "unseeded_or_small": int((~keep).sum() - 1),
        "compact_rejected": 0,
        "broad_rejected": 0,
        "unknown_holes": 0,
        "accepted_holes": 0,
        "components": 0,
    }
    for lab in np.flatnonzero(keep):
        left, top, w, h, area = stats[lab]
        ys = slice(max(0, top - 2), min(domain.shape[0], top + h + 2))
        xs = slice(max(0, left - 2), min(domain.shape[1], left + w + 2))
        sl = (ys, xs)
        mask = groups[sl] == lab
        raw = core[sl] & mask
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter = sum(cv2.arcLength(q, True) for q in contours)
        circ = 4 * np.pi * area / max(1.0, perimeter * perimeter)
        filled = ndimage.binary_fill_holes(mask)
        empty = filled & ~mask
        elongated = max(w, h) / max(min(w, h), 1)
        contact = float(np.mean(compatible[sl][raw]))
        occupied = float(np.mean(dapi[sl][raw]))
        if (
            empty.sum() < lum["min_um2"]
            and elongated < 1.8
            and circ > 0.45
            and (
                (area < 85 and (occupied > 0.23 or contact < 0.70))
                or (area < 42)
                or (area > 90 and occupied > 0.52)
            )
        ):
            counts["compact_rejected"] += 1
            continue
        if (area > params["max_gland_um2"] and area / (w * h) > 0.53) or (lymph and contact < 0.48):
            counts["broad_rejected"] += 1
            continue
        idx = len(results) + 1
        require(idx < 65535, "Instance index out of bounds")
        wall_ids[sl][mask] = idx
        n_inner = 0
        if empty.any():
            num, holes, shape, _ = cv2.connectedComponentsWithStats(
                empty.astype("uint8"), connectivity=4
            )
            for j in range(1, num):
                region = holes == j
                accepted = (
                    lum["min_um2"] <= shape[j, 4] <= lum["max_um2"]
                    and domain[sl][region].all()
                    and not (groups[sl][region] > 0).any()
                    and lumen_supported(region, mask, raw, compatible[sl], marker[sl], lum)
                )
                if accepted:
                    inner[sl] |= region
                    counts["accepted_holes"] += 1
                    n_inner += 1
                else:
                    uncertain[sl] |= region
                    counts["unknown_holes"] += 1
        results.append(
            dict(
                local_id=idx,
                area_um2=int(area),
                seed_um2=int(seed_size[lab]),
                x_index=int(left),
                y_index=int(top),
                width_um=int(w),
                height_um=int(h),
                support_fraction=contact,
                dapi_fraction=occupied,
                n_inner=n_inner,
                truncated=bool((near(mask, 1) & ~domain[sl]).any()),
            )
        )
    counts["components"] = len(results)
    return wall_ids, inner, uncertain, results, counts


def states(positive, negative, domain, confidence, c):
    """Three states per class. Unknown never contributes to either part of a loss."""
    require(not (positive & negative).any(), "Contradictory class evidence")
    target = np.full(domain.shape, UNKNOWN, np.int8)
    target[negative & domain] = 0
    target[positive & domain] = 1
    score = np.zeros(domain.shape, np.uint8)
    score[target == 0] = round(255 * c["confidence"]["negative"])
    use = target == 1
    score[use] = np.rint(255 * np.clip(confidence[use], c["confidence"]["positive_floor"], 1.0)).astype(
        np.uint8
    )
    return target, score


def supervision(state, stain, registration):
    require(state.shape == stain.shape and state.shape[-2:] == registration.shape, "Invalid support")
    require(np.isin(state, [-1, 0, 1]).all(), "Invalid state")
    require(((stain == 0) == (state < 0)).all(), "Unknown labels leaked")
    require(np.all((registration >= 0) & (registration <= 1)), "Registration range")
    return (state == 1).astype(np.float32), stain.astype(np.float32) * (registration[None] / 255.0)


def build_weak(images, akoya_dapi, domain, config):
    c = config
    require(c["label_order"] == ORDER, "Unexpected head order")
    p, info, bad = scaled_stains(images, domain, c)
    cd, stromal, coll, sma, pdpn = (p[k] for k in PROTEINS)
    require(info["cd31"]["usable"], "No assessable CD31")
    b = c["blood"]
    l = c["lymph"]
    clean = domain & ~bad["cd31"] & ~bad["cd34"] & ~bad["collagen_iv"] & ~bad["sma"] & ~bad["podoplanin"]
    dapi = akoya_dapi > np.percentile(akoya_dapi[clean], 81)
    haze = cv2.boxFilter(dapi.astype(np.float32), -1, (33, 33)) > c["max_diffuse_fraction"]
    clean &= ~haze
    # Structural support near the endothelial signal. Neither SMA nor CD34 suffices by itself.
    structural = (stromal >= b["cd34"]) | (coll >= b["collagen"])
    near_b = near(structural, b["near_um"])
    near_l = near(cd >= l["seed_cd31"], l["near_um"])
    lymph_support = near_l & (stromal < l["max_cd34"]) & (sma < 0.35)
    direct_l = (pdpn >= l["seed_pdpn"]) & near(cd >= l["seed_cd31"], 2) & (stromal < l["max_cd34"])
    grow_l = (
        (pdpn >= l["grow_pdpn"])
        & near(cd >= l["grow_cd31"], l["near_um"])
        & (stromal < l["max_cd34"])
        & (sma < 0.35)
    )
    direct_b = (cd >= b["seed_cd31"]) & near_b
    grow_b = (cd >= b["grow_cd31"]) & near_b
    conflict = near(direct_l, 1) & direct_b & (stromal < b["cd34"])
    grow_b &= ~(grow_l & (stromal < b["cd34"]) & (pdpn >= 0.5))
    grow_l &= ~grow_b
    # Independent morphological closures can claim the same gap even if the two
    # source masks are disjoint. Reserve those pixels as disputed before labeling.
    radius = c["component"]["closing_radius_um"]
    conflict |= close(grow_b, radius) & close(grow_l, radius)
    clean &= ~near(conflict, 1)
    blood = label_components(grow_b, direct_b, near_b, cd, dapi, clean, c)
    lymph = label_components(grow_l, direct_l, lymph_support, pdpn, dapi, clean, c, True)
    blood_id, bl, bu, bt, bs = blood
    lymph_id, ll, lu, lt, ls = lymph
    bw, lw = blood_id > 0, lymph_id > 0
    ambiguous = (bl & (lw | ll)) | (ll & bw)
    bl &= ~ambiguous
    ll &= ~ambiguous
    components = []
    for k, items in [("blood", bt), ("lymphatic", lt)]:
        for r in items:
            components.append(dict(lineage=k, **r))
    # A weak negative is positive evidence of assessable low signal. Low evidence for an opening
    # inside any supported profile leaves its lumen unknown.
    doubtful = near(((cd >= 0.10) & ~bw & ~lw) | ((pdpn > 0.38) & near_l & ~lw & ~bw), 1)
    doubtful |= near((coll > 0.64) & (stromal > 0.30) & (cd > 0.04) & ~bw, 1)
    neg = clean & ~doubtful & ~ambiguous & (cd < 0.10)
    bscore = 0.43 + 0.36 * np.minimum(cd, 1) + 0.21 * np.minimum(stromal + coll + 0.25 * sma, 1)
    lscore = 0.43 + 0.35 * np.minimum(pdpn, 1) + 0.22 * np.minimum(cd * 2, 1)
    # Confidence on a supported lumen depends on the demonstrated inner border.
    inside = np.full(domain.shape, 0.72, dtype=np.float32)
    options = [
        (bw, ~bw & (neg | lw | bl | ll) & ~bu, bscore),
        (bl, ~bl & ~bu & ~ambiguous & (neg | bw | lw | ll), inside),
        (lw, ~lw & (neg | bw | bl | ll) & ~lu, lscore),
        (ll, ~ll & ~lu & ~ambiguous & (neg | bw | lw | bl), inside),
    ]
    target = np.empty((4, *domain.shape), np.int8)
    stain = np.empty((4, *domain.shape), np.uint8)
    for i, (positive, negative, conf) in enumerate(options):
        support = clean if i < 2 or info["podoplanin"]["usable"] else np.zeros(domain.shape, bool)
        target[i], stain[i] = states(positive, negative, support, conf, c)
    require(((target > 0).sum(0) <= 1).all(), "Overlapping protein decisions")
    require((target[:, ~domain] == UNKNOWN).all(), "Unregistered area")
    summary = dict(
        anchors=info,
        stats={"blood": bs, "lymphatic": ls},
        n_conflicts=int(conflict.sum()),
        diffuse_excluded_um2=int((haze & domain).sum()),
        domain_um2=int(domain.sum()),
        clean_um2=int(clean.sum()),
    )
    return target, stain, np.stack([blood_id, lymph_id]), components, summary


def root(s):
    return ROOT / s


def inputs(s):
    return [
        *(REGISTERED / s / (k + ".npy") for k in PROTEINS + ["dapi"]),
        REGISTERED / s / "support.npz",
        DER / "inputs" / s / "support.npz",
    ]


def weak_section(s, force=False, mode="full"):
    from .runner import validate

    parent = validate(2, mode, False)
    original = validate(1, mode, False)
    raw = inputs(s)
    hashes = hash_files(raw)
    require(
        all(
            parent["output_hashes"].get(k, original["output_hashes"].get(k)) == h
            for k, h in hashes.items()
        ),
        "Upstream stain or tissue change",
    )
    key = digest([hashes, sha(CONFIG), sha(__file__)])
    dst = output_dir(root(s))
    report = dst / "weak.json"
    if report.exists() and not force:
        result = readj(report)
        if key == result["key"]:
            verify(result["hashes"])
            return result
    c = load_yaml(CONFIG)
    t0 = time.monotonic()
    reg = REGISTERED / s
    im = {k: np.load(reg / (k + ".npy"), mmap_mode="r", allow_pickle=False) for k in PROTEINS}
    dapi = np.load(reg / "dapi.npy", mmap_mode="r", allow_pickle=False)
    support = np.load(reg / "support.npz")
    valid = support["valid"]
    r = support["weight"]
    dermis = np.load(DER / "inputs" / s / "support.npz")["dermis"]
    domain = valid & dermis
    target, stain, ids, components, summary = build_weak(im, dapi, domain, c)
    rows = []
    for j, label in enumerate(ORDER):
        z = target[j]
        pos = z == 1
        known = z >= 0
        weight = (stain[j].astype(np.float32) / 255) * r
        rows.append(
            dict(
                section=s,
                label=label,
                eligible_um2=int(domain.sum()),
                positive_um2=int(pos.sum()),
                negative_um2=int((z == 0).sum()),
                unknown_um2=int((domain & ~known).sum()),
                known_um2=int(known.sum()),
                weight_um2=float(weight.sum(dtype=np.float64)),
                positive_weight_um2=float(weight[pos].sum(dtype=np.float64)),
                high_confidence_um2=int((pos & (stain[j] / 255 >= c["confidence"]["high"])).sum()),
                lineage_components=int(ids[j // 2].max()),
            )
        )
    with tempfile.TemporaryDirectory(dir=dst) as d:
        folder = Path(d)
        write_arrays(
            folder / "weak.npz", state=target, stain=stain, ids=ids, domain=domain, registration=r
        )
        pd.DataFrame(
            components,
            columns=[
                "lineage",
                "local_id",
                "area_um2",
                "seed_um2",
                "x_index",
                "y_index",
                "width_um",
                "height_um",
                "support_fraction",
                "dapi_fraction",
                "n_inner",
                "truncated",
            ],
        ).to_parquet(folder / "components.parquet", index=False)
        for p in folder.iterdir():
            p.replace(dst / p.name)
    record = dict(
        key=key,
        version=c["version"],
        labels=ORDER,
        source="registered_protein_proxy",
        source_hashes=hashes,
        hashes=hash_files([dst / "weak.npz", dst / "components.parquet"]),
        summary=summary,
        prevalence=rows,
        seconds=time.monotonic() - t0,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        job_id=os.getenv("SLURM_JOB_ID"),
    )
    writej(report, record)
    return record
