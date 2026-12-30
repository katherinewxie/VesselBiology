"""Stage 02. DAPI-only estimation, held-out local support and single-pass resampling."""

from __future__ import annotations

import os
import resource
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import landmarks, warp
from .audit import PILOT_ID, md_table, paths
from .common import (
    CFG,
    DER,
    MAN,
    RAW,
    RES,
    atomic,
    digest,
    hash_files,
    load_yaml,
    output_dir,
    readj,
    readtsv,
    require,
    resolve,
    sha,
    tsv,
    verify,
    writej,
)
from .components import section_dir
from .pairing import robust_u8
from .qptiff import MARKERS, crop
from .runner import Result
from .warp import Warp, apply, grid_field, huber_affine, regular
from .xenium import DAPI, Grid, native_window

BASE = DER / "registration"
CONFIG = CFG / "registration.yaml"
LOCK = CFG / "registration_lock.json"
CHANNELS = {
    "DAPI": "dapi",
    "CD31": "cd31",
    "CD34": "cd34",
    "SMA": "sma",
    "Collagen IV": "collagen_iv",
    "Podoplanin": "podoplanin",
}


def roster(mode="full"):
    t = readtsv(
        paths(mode)[0] / "physical_sections.tsv",
        required=["section", "handoff", "role", "donor"],
        keep_default_na=False,
        dtype={"slide": str, "akoya_roi": str},
    )
    require(t.section.is_unique, "Ambiguous registration eligibility")
    require((~t.handoff | (~t.donor_conflict & t.verified)).all(), "Unverified pair")
    return t.loc[t.handoff].sort_values("section").reset_index(drop=True)


def registration_paths(section):
    x = section_dir(section)
    a = DER / "audit" / "sections" / section
    src = [x / k for k in ("grid.json", "support.npz", "nuclei.parquet", "dapi.npy")] + [
        a / k for k in ("pair.json", "section.json", "dapi_matches.parquet")
    ]
    return src


def read_pair(section):
    x = section_dir(section)
    aux = DER / "audit" / "sections" / section
    m = readj(aux / "section.json")
    r = readj(aux / "pair.json")
    require(r["verified"] and m["section"] == section, "Pair unsuitable")
    grid = Grid(**readj(x / "grid.json")["grid"])
    im = np.load(x / "dapi.npy", mmap_mode="r", allow_pickle=False)
    require(tuple(im.shape) == tuple(grid.shape), "Unexpected DAPI crop")
    mask = np.load(x / "support.npz")["tissue"]
    ak, origin, pitch = crop(m["scan"], "DAPI", r["akoya_box_px"])
    ag = Grid(ak.shape, pitch, *origin)
    require(ag.to_dict() == r["akoya_grid"], "Different pixel lattice")
    initial = np.asarray(r["matrix_akoya_um_to_xenium_um"])
    return m, r, grid, im, mask, ak, ag, initial


def landmark_cache(section, images, config, force=False):
    d = output_dir(DER / "audit" / "landmarks" / section)
    path = d / "candidates.parquet"
    stamp = d / "manifest.json"
    key = digest(
        [hash_files(registration_paths(section)), config, sha(landmarks.__file__), sha(warp.__file__)]
    )
    if not force and path.exists() and stamp.exists():
        rec = readj(stamp)
        if key == rec["key"] and rec["sha256"] == sha(path):
            return pd.read_parquet(path)
    m, r, grid, im, mask, ak, ag, initial = images
    nuclei = pd.read_parquet(
        section_dir(section) / "nuclei.parquet", columns=["label_id", "x_um", "y_um"]
    )
    frame = landmarks.correspondences(im, grid, ak, ag, initial, nuclei, mask, config)
    frame.to_parquet(path.with_suffix(".new"), index=False)
    path.with_suffix(".new").replace(path)
    writej(stamp, dict(key=key, sha256=sha(path)))
    return frame


def probe():
    c = load_yaml(CONFIG)
    images = read_pair(PILOT_ID)
    a = landmark_cache(PILOT_ID, images, c)
    print(a.groupby(["role", "reason"]).size(), flush=True)
    print(
        a[a.accepted & (a.role != "audit")].groupby("role").coarse_um.quantile([0.5, 0.9, 0.95]),
        flush=True,
    )


def xy(tab):
    return tab[["x_um", "y_um"]].to_numpy()


def moving_xy(tab):
    return tab[["a_x_um", "a_y_um"]].to_numpy()


def errors(transform, tab):
    return np.linalg.norm(transform.forward(moving_xy(tab)) - xy(tab), axis=1)


def quant(a):
    require(len(a) > 0 and np.isfinite(a).all(), "No finite landmark errors")
    return dict(zip(["median", "p90", "p95"], np.percentile(a, [50, 90, 95]).tolist()))


def estimate(fit, initial, grid, c):
    require(len(fit) >= c["min_matches_fit"] and fit.role.eq("fit").all(), "Need fit-only landmarks")
    x, a = xy(fit), moving_xy(fit)
    m = huber_affine(a, x, initial)
    res = apply(m, a) - x
    patch = fit[["dx_patch_um", "dy_patch_um"]].to_numpy()
    patch_est = apply(m, apply(warp.inverse(initial), x + patch)) - x
    # Local patch displacement is stable under changes in intranuclear staining.
    # Reject patch outliers inconsistent with the independently detected peak.
    p = np.linalg.norm(patch_est - res, axis=1)
    use = (p <= c["max_peak_delta_um"]) & (np.linalg.norm(res, axis=1) < 12.0)
    lat, field = grid_field(grid, x[use], patch_est[use], c["smooth_sigma_um"], c["lattice_um"])
    return {"affine": Warp(m), "local": Warp(m, lat, field)}


def select_model(fit, dev, initial, grid, c):
    require(
        dev.role.eq("development").all() and len(dev) >= c["min_development"],
        "Insufficient development matches",
    )
    require(set(fit.block).isdisjoint(dev.block), "Split overlap")
    models = estimate(fit, initial, grid, c)
    models["coarse"] = Warp(initial)
    stats = {}
    for k, w in models.items():
        diag = w.diagnostics(xy(dev))
        stats[k] = dict(**quant(errors(w, dev)), **diag, regular=bool(regular(diag, c)))
    chosen = "affine" if stats["affine"]["regular"] else "coarse"
    if stats["coarse"]["regular"] and stats[chosen]["p90"] > stats["coarse"]["p90"] + 0.02:
        chosen = "coarse"
    if (
        stats["local"]["regular"]
        and stats["local"]["p90"] + c["min_gain_p90_um"] <= stats[chosen]["p90"]
        and stats["local"]["p95"] <= stats[chosen]["p95"] + 0.02
    ):
        chosen = "local"
    require(stats[chosen]["regular"], "Unsafe deformation")
    return models, chosen, stats


def crossfit(fit, method, initial, grid, c):
    """Spatial out-of-fold TRE from the fitting partition, disjoint from final audit."""
    n = c["cv_folds"]
    fold = (5 * fit.block_x + 7 * fit.block_y) % n
    out = np.full(len(fit), np.nan)
    for j in range(n):
        held = fold.eq(j)
        require(
            set(fit.loc[held, "block"]).isdisjoint(fit.loc[~held, "block"]), "Invalid cross-fit blocks"
        )
        if not held.any():
            continue
        aux = estimate(fit[~held], initial, grid, c)
        # Conservative affine residual proxy if the global orientation wins.
        w = aux["local" if method == "local" else "affine"]
        out[held] = errors(w, fit[held])
    require(np.isfinite(out).all(), "Incomplete cross-fitting")
    return fit.assign(cv_fold=fold, cv_um=out)


def support_at(points, tab, error, radius, nmin, c, guard=0.0):
    """Use at most the nearest 64 accepted matches. Conservative empirical p90."""
    n = len(points)
    result = {
        "n": np.zeros(n, np.uint16),
        "p90": np.full(n, np.inf, np.float32),
        "nearest": np.full(n, np.inf, np.float32),
        "eligible": np.zeros(n, bool),
    }
    if not len(tab) or not n:
        return result
    require(np.isfinite(tab[error]).all(), "Invalid landmark residual")
    tree = cKDTree(xy(tab))
    blocks = np.r_[pd.factorize(tab.block)[0], -1]
    values = np.r_[tab[error].to_numpy(), np.inf]
    k = min(64, max(2, len(tab)))
    for start in range(0, n, 16384):
        sl = slice(start, start + 16384)
        d, j = tree.query(points[sl], k=k, distance_upper_bound=radius - guard)
        count = np.isfinite(d).sum(1)
        ids = blocks[j]
        nb = np.any((ids >= 0) & (ids != ids[:, 0, None]), axis=1)
        require(c["min_blocks"] == 2, "Implementation expects two independent blocks")
        p90 = np.sort(values[j], axis=1)[
            np.arange(len(j)), np.maximum(0, np.ceil(0.9 * count).astype(int) - 1)
        ]
        result["n"][sl] = count
        result["p90"][sl] = p90
        result["nearest"][sl] = d[:, 0]
        result["eligible"][sl] = (
            nb & (count >= nmin) & (d[:, 0] <= c["max_nearest_um"] - guard) & (p90 <= c["max_p90_um"])
        )
    return result


def centers(grid, mask, step):
    sub = mask[step // 2 :: step, step // 2 :: step]
    h, w = (np.ceil(np.array(grid.shape) / step)).astype(int)
    if sub.shape != (h, w):
        sub = np.pad(sub, ((0, h - sub.shape[0]), (0, w - sub.shape[1])))
    y, x = np.nonzero(sub)
    return grid.origin + (np.c_[x, y] + 0.5) * step, sub


def choose_support(grid, tissue, dev, model, c):
    require(dev.role.eq("development").all(), "Cannot tune on audit errors")
    points, _ = centers(grid, tissue, 32)
    dev = dev.assign(tre=errors(model, dev))
    rows = []
    for r in c["support_radii_um"]:
        for k in c["support_counts"]:
            local = support_at(points, dev, "tre", r, k, c, guard=c["local_tile_um"] * 0.71)
            rows.append(dict(radius_um=r, minimum=k, covered=float(local["eligible"].mean())))
    q = next((r for r in rows if r["covered"] >= c["min_development_coverage"]), None)
    if q is None:
        q = max(rows, key=lambda r: r["covered"])
    return dict(
        radius_um=q["radius_um"],
        minimum=q["minimum"],
        pilot_development_grid=rows,
        calibration_section=PILOT_ID,
        config_sha256=sha(CONFIG),
        version=1,
        rule="First radius then strictest count with preset coverage, else maximal coverage",
    )


def texture(ximg, aligned, c):
    """DAPI patch check for tears, blank image regions and gross local mismatch."""
    x = robust_u8(ximg)
    y = robust_u8(aligned)
    w = int(c["texture_window_um"])
    require(w % 2 == 1, "Need symmetric texture window")
    corr = np.empty(x.shape, np.float32)
    good = np.empty(x.shape, bool)
    for i in range(0, len(x), 320):
        j = min(len(x), i + 320)
        start = max(i - w, 0)
        sl = slice(start, min(j + w, len(x)))
        part = slice(i - start, j - start)
        a = x[sl].astype(np.float32)
        b = y[sl].astype(np.float32)

        def mean(img):
            return cv2.boxFilter(img, -1, (w, w), normalize=True)[part]

        ma, mb = mean(a), mean(b)
        va = np.maximum(0.0, mean(a * a) - ma * ma)
        vb = np.maximum(0.0, mean(b * b) - mb * mb)
        corr[i:j] = (mean(a * b) - ma * mb) / np.maximum(np.sqrt(va * vb), 1)
        good[i:j] = (np.minimum(va, vb) >= c["min_local_std"] ** 2) & (
            corr[i:j] >= c["min_patch_correlation"]
        )
    return corr, good


def quality_maps(grid, tissue, covered, textured, held, cv, lock, c):
    require(held.role.eq("audit").all() and cv.role.eq("fit").all(), "Partition contamination")
    step = c["local_tile_um"]
    require(grid.pitch == 1.0, "Inputs must have 1 µm pixels")
    # Evaluate only blocks with tissue, including slivers at the edge.
    coarse = cv2.dilate(tissue.astype("uint8"), np.ones((2 * step + 1, 2 * step + 1), np.uint8)).astype(
        bool
    )
    pts, sub = centers(grid, coarse, step)
    args = (lock["radius_um"], lock["minimum"], c)
    hold = support_at(pts, held, "tre_um", *args, guard=step * 0.71)
    weight = support_at(pts, cv, "cv_um", *args, guard=step * 0.71)

    def project(a, fill):
        result = np.full(sub.shape, fill, a.dtype)
        result[sub] = a
        return result.repeat(step, 0).repeat(step, 1)[: grid.shape[0], : grid.shape[1]]

    hard = project(hold["eligible"], False) & covered & tissue & textured
    # Cross-fit error severity is continuous. Never give an unsupported pixel nonzero weight.
    score = np.exp(-0.5 * (weight["p90"] / c["max_p90_um"]) ** 2) * np.minimum(
        1.0, weight["n"] / (2 * lock["minimum"])
    )
    hard &= project(weight["n"] >= lock["minimum"], False)
    score = project(score.astype(np.float32), 0.0)
    score[~hard] = 0
    return (
        hard,
        score,
        dict(
            tile_um=step,
            p90_um=hold["p90"],
            cv_p90_um=weight["p90"],
            n_matches=hold["n"],
            nearest_um=hold["nearest"],
            grid_support=sub,
        ),
    )


def lock_support(recompute=False):
    c = load_yaml(CONFIG)
    if LOCK.exists() and not recompute:
        lock = readj(LOCK)
        require(
            lock["config_sha256"] == sha(CONFIG) and lock["calibration_section"] == PILOT_ID,
            "Stale registration rule",
        )
        require(
            lock.get("fingerprint") == digest({k: v for k, v in lock.items() if k != "fingerprint"}),
            "Rule changed",
        )
        return lock
    a = read_pair(PILOT_ID)
    tab = landmark_cache(PILOT_ID, a, c)
    fit = tab.loc[tab.accepted & tab.role.eq("fit")]
    dev = tab.loc[tab.accepted & tab.role.eq("development")]
    models, method, scores = select_model(fit, dev, a[-1], a[2], c)
    lock = choose_support(a[2], a[4], dev, models[method], c)
    lock.update(
        pilot_method=method,
        pilot_development_errors=scores,
        n_fit=len(fit),
        n_development=len(dev),
        fit_blocks=fit.block.nunique(),
        development_blocks=dev.block.nunique(),
        selection_inputs=hash_files(
            [CONFIG, Path(landmarks.__file__), Path(warp.__file__), *registration_paths(PILOT_ID)]
        ),
    )
    lock["fingerprint"] = digest(lock)
    if LOCK.exists():
        require(
            readj(LOCK) == lock, "Locked rule differs from calibration. Check versions in a new run."
        )
    else:
        writej(LOCK, lock)
    return lock


def native_frames(s, mode, model, summary, dest):
    """Full-resolution visual QA. Each intensity image comes from its own original tiles."""
    native = readj(paths(mode)[0] / "native_windows.json")
    shots = [w for w in native["windows"] if w["section"] == s]
    require(len(shots) == 3, "Expected three native diagnostic windows")
    src = RAW / "S-BIAD3788" / summary["bundle"] / "morphology_focus" / DAPI
    results = []
    for w in shots:
        xy0 = np.array([w["center_x_um"], w["center_y_um"]]) - w["width_um"] / 2
        x, g = native_window(src, xy0, w["width_um"])
        planes = {}
        for name in MARKERS if s == PILOT_ID else ["DAPI"]:
            raw, origin, pitch = crop(w["scan"], name, w["box_native_px"], 0, native["ranges"])
            aligned, inside = model.sample(raw, Grid(raw.shape, pitch, *origin), g, coverage=True)
            require(inside.all(), "Native window outside downloaded bounds")
            planes[CHANNELS[name]] = aligned
        if s == PILOT_ID:
            np.savez_compressed(
                dest / (w["tag"] + ".npz"), xenium=x, origin_um=g.origin, pitch_um=g.pitch, **planes
            )
        results.append((w["tag"], g, x, planes["dapi"]))
    return results


def rgb_overlay(x, a):
    from .plotting import view

    # Saturation is for display only. Equal intensities approach white.
    f = view(x, 0.1, 99.75, 0.58)
    z = view(a, 0.1, 99.75, 0.58)
    return np.stack([z, f, 0.72 * z + 0.28 * f], axis=-1)


def plot_region(images, aligned, unwarped, valid, candidates, native, method, stats, dst):
    from .plotting import ORANGE, VIOLET, bar, plt, save, view

    m, r, g, x, tissue, ak, ag, initial = images
    stride = max(1, int(np.ceil(max(g.shape) / 850)))
    small = np.s_[::stride, ::stride]
    fig, axes = plt.subplots(3, 3, figsize=(11.3, 11.7))

    def panel(ax, title, im, ex=None, um=500):
        ax.imshow(
            im,
            extent=g.extent if ex is None else ex,
            cmap="gray",
            interpolation="nearest",
            vmin=0,
            vmax=1,
        )
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        bar(ax, um)

    a, b, d, e, f, j, h, i, l = axes.ravel()
    panel(a, "A    Crop origin only", rgb_overlay(x[small], unwarped[small]))
    panel(b, "B    Selected " + method, rgb_overlay(x[small], aligned[small]))
    yi, xi = np.indices(x[small].shape)
    mixed = np.where(
        ((yi * stride // 128 + xi * stride // 128) % 2) == 0, view(x[small]), view(aligned[small])
    )
    panel(d, "C    128 µm checkerboard", mixed)
    valid_tab = candidates[candidates.accepted]
    bg = view(x[small]) * 0.55
    panel(e, "D    Spatial partitions", bg)
    for k, col in (("fit", "#b0c4d6"), ("development", VIOLET), ("audit", ORANGE)):
        group = valid_tab[valid_tab.role == k]
        e.scatter(group.x_um, group.y_um, c=col, s=2, alpha=0.85, linewidth=0)
    panel(f, "E    Audit residuals, arrows ×45", bg)
    q = valid_tab[valid_tab.role == "audit"]
    f.quiver(
        q.x_um,
        q.y_um,
        q.ex_um,
        q.ey_um,
        color=ORANGE,
        angles="xy",
        scale_units="xy",
        scale=1.0 / 45,
        width=0.0028,
        headwidth=3.2,
        minlength=0.1,
    )
    flags = np.zeros((*bg.shape, 3), np.float32)
    flags[tissue[small]] = [0.67, 0.25, 0.11]
    flags[valid[small]] = [0.01, 0.46, 0.42]
    panel(j, "F    Local support", np.clip(flags + bg[:, :, None] * 0.6, 0, 1))
    for idx, (ax, (tag, grid, u, v)) in enumerate(zip([h, i, l], native, strict=True)):
        title = chr(71 + idx) + "    Native DAPI · " + str(idx + 1)
        cut = int(round(32 / grid.pitch))
        mid = np.array(u.shape) // 2
        t = mid - cut
        sl = np.s_[t[0] : t[0] + cut * 2, t[1] : t[1] + cut * 2]
        span = 2 * cut * grid.pitch
        panel(ax, title, rgb_overlay(u[sl], v[sl]), [0, span, span, 0], 10)
    fig.subplots_adjust(left=0.025, right=0.98, top=0.912, bottom=0.077, hspace=0.19, wspace=0.09)
    fig.text(
        0.028,
        0.969,
        f"{m['section']}     /     {m['scan']}      ·      DAPI correspondence",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.028,
        0.942,
        f"Audit n = {len(q):,} in {q.block.nunique()} blocks     ·     Median {stats['tre_median_um']:.2f} µm     ·     P90 {stats['tre_p90_um']:.2f} µm     ·     Tissue retained {stats['valid_fraction']:.1%}",
        fontsize=10,
    )
    fig.text(
        0.028,
        0.038,
        "Green is Xenium and magenta is Akoya. White indicates overlap. D shows fit in grey, development in purple and audit in amber.",
        fontsize=8.4,
    )
    fig.text(
        0.028,
        0.018,
        "F shows retained tissue in teal and excluded tissue in rust. Native panels use the 0.2125 µm Xenium grid and level-0 Akoya tiles.",
        fontsize=8.4,
    )
    return save(fig, dst, dpi=160)


def plot_rejections(images, tab, dst):
    from .plotting import bar, plt, save

    _, _, g, x, _, a, ag, m0 = images
    warped = Warp(m0).sample(a, ag, g)
    x1 = tab[~tab.accepted].sort_values(["reason", "fixed_id"]).groupby("reason").head(1)
    fig, axes = plt.subplots(2, 3, figsize=(8, 5.6))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), x1.itertuples()):
        sl = np.s_[r.iy - 35 : r.iy + 35, r.ix - 35 : r.ix + 35]
        ax.imshow(rgb_overlay(x[sl], warped[sl]))
        ax.scatter([35], [35], s=70, edgecolors="white", facecolors="none", lw=0.9)
        ax.set_title(r.reason.replace("_", " ").capitalize(), fontsize=9)
        bar(ax, 10)
    fig.tight_layout()
    return save(fig, dst, dpi=130)


def process(s, mode, c, lock, force=False):
    import tempfile

    from .runner import validate

    start = time.monotonic()
    require(s in set(roster(mode).section), "Section not authorized")
    paths_in = registration_paths(s)
    rec = validate(1, mode, False)
    require(
        all(rec["output_hashes"].get(k) == h for k, h in hash_files(paths_in).items()),
        "Stale DAPI inputs",
    )
    key = digest(
        [
            hash_files(paths_in + [Path(warp.__file__), Path(landmarks.__file__), Path(__file__)]),
            lock["fingerprint"],
            readj(DER / "audit" / "sections" / s / "pair.json"),
        ]
    )
    dst = BASE / s
    manifest = dst / "registration.json"
    if manifest.exists() and not force:
        previous = readj(manifest)
        if previous["key"] == key:
            verify(previous["artifacts"])
            print(s, "cached", flush=True)
            return previous["record"]
    images = read_pair(s)
    m, r, g, img, tissue, ak, ag, initial = images
    tab = landmark_cache(s, images, c, force)
    landmarks.disjoint(tab)
    fit = tab.loc[tab.accepted & tab.role.eq("fit")]
    dev = tab.loc[tab.accepted & tab.role.eq("development")]
    held = tab.loc[tab.accepted & tab.role.eq("audit")]
    print(s, "automatic landmarks", len(fit), len(dev), len(held), flush=True)
    models, k, development = select_model(fit, dev, initial, g, c)
    model = models[k]
    cv = crossfit(fit, k, initial, g, c)
    # Raw crop origin aligned to the raw Xenium ROI origin, no rotation repair.
    no_warp = Warp(np.c_[np.eye(2), -ag.origin])
    pre = quant(errors(no_warp, held))
    ex = model.forward(moving_xy(tab)) - xy(tab)
    tab["ex_um"] = ex[:, 0]
    tab["ey_um"] = ex[:, 1]
    tab["tre_um"] = np.linalg.norm(ex, axis=1)
    tab["cv_fold"] = -1
    tab["cv_um"] = np.nan
    tab.loc[cv.index, ["cv_fold", "cv_um"]] = cv[["cv_fold", "cv_um"]]
    for method, w in models.items():
        tab[method + "_um"] = errors(w, tab)
    tab["origin_only_um"] = errors(no_warp, tab)
    held = tab.loc[tab.accepted & tab.role.eq("audit")]
    require(len(held) > 0, "No independent landmarks")
    q = quant(held.tre_um)
    diag = model.diagnostics(xy(held))
    require(regular(diag, c), "Failed geometric check")
    calibrated = len(held) >= c["min_audit_landmarks"] and held.block.nunique() >= c["min_audit_blocks"]
    aligned, inside = model.sample(ak, ag, g, coverage=True)
    corr, pass_texture = texture(img, aligned, c)
    valid, weights, local = quality_maps(g, tissue, inside, pass_texture, held, cv, lock, c)
    if not calibrated or valid.sum() < c["min_supported_area_um2"]:
        valid[:] = False
        weights[:] = 0
    masks = np.load(section_dir(s) / "support.npz")
    dermis = masks["dermis"]
    require(
        not (valid & masks["forbidden"]).any() and not (valid & ~tissue).any(), "Competing tissue leaked"
    )
    require(np.isfinite(weights).all() and (weights[~valid] == 0).all(), "Unsupported supervision")
    record = dict(
        section=s,
        donor=m["donor"],
        scan=m["scan"],
        akoya_roi=m["akoya_roi"],
        condition=m["condition"],
        time=m["time"],
        role="development" if m["donor"] == "BK22" else "outer",
        n_candidates=len(tab),
        n_rejected=int((~tab.accepted).sum()),
        n_fit=len(fit),
        n_dev=len(dev),
        n_audit=len(held),
        n_audit_blocks=held.block.nunique(),
        audit_edge=int(held.stratum.eq("edge").sum()),
        audit_coverage=len(held) / tab.role.eq("audit").sum(),
        method=k,
        mirror=r["mirrored"],
        angle_deg=r["coarse_angle_deg"],
        native_pitch_um=ag.pitch / 2,
        source_pitch_um=ag.pitch,
        analysis_pitch_um=g.pitch,
        no_warp_p90_um=pre["p90"],
        coarse_p90_um=quant(held.coarse_um)["p90"],
        affine_p90_um=quant(held.affine_um)["p90"],
        local_p90_um=quant(held.local_um)["p90"],
        cv_p90_um=quant(cv.cv_um)["p90"],
        dev_affine_p90_um=development["affine"]["p90"],
        dev_local_p90_um=development["local"]["p90"],
        **{"tre_" + key_ + "_um": v for key_, v in q.items()},
        **diag,
        tissue_um2=int(tissue.sum()),
        outside_crop_um2=int((tissue & ~inside).sum()),
        texture_excluded_um2=int((tissue & inside & ~pass_texture).sum()),
        support_excluded_um2=int((tissue & inside & pass_texture & ~valid).sum()),
        dermis_um2=int(dermis.sum()),
        valid_dermis_um2=int((dermis & valid).sum()),
        valid_um2=int(valid.sum()),
        valid_fraction=float(valid.sum() / tissue.sum()),
        status="local_support" if valid.any() else "coarse_only",
        n_manual=0,
        weight_sum=float(weights.sum(dtype=float)),
    )
    print(s, k, "TRE", q, "valid", record["valid_fraction"], flush=True)
    top = output_dir(BASE)
    figs = output_dir(RES / "registration")
    with tempfile.TemporaryDirectory(dir=top, prefix=".build_" + s) as temp:
        folder = Path(temp)
        tab.to_parquet(folder / "landmarks.parquet", index=False, compression="zstd")
        model.save(folder / "transform.npz")
        np.savez_compressed(folder / "deformation.npz", **deformation_map(model, g, c["local_tile_um"]))
        native = native_frames(s, mode, model, m, folder)
        np.savez_compressed(
            folder / "support.npz",
            valid=valid,
            weight=weights.astype(np.float16),
            inside=inside,
            pass_texture=pass_texture,
            **local,
        )
        forbidden = masks["forbidden"]
        for name in MARKERS:
            if name == "DAPI":
                a = aligned.copy()
            else:
                channel, origin, pitch = crop(m["scan"], name, r["akoya_box_px"])
                require(ag.to_dict() == Grid(channel.shape, pitch, *origin).to_dict(), "Channel gap")
                a = model.sample(channel, ag, g)
            # Original-scale intensities for QA. Hard support is mandatory for reference construction.
            a[forbidden | ~tissue] = 0
            np.save(folder / (CHANNELS[name] + ".npy"), a, allow_pickle=False)
        writej(
            folder / "transform.json",
            dict(
                method=k,
                grid_fixed=g.to_dict(),
                grid_moving=ag.to_dict(),
                source_akoya_level=1,
                source_xenium_level=2,
                akoya_box_level0_px=r["akoya_box_px"],
                xenium_pitch_native_um=masks_pitch(s),
                akoya_pitch_native_um=ag.pitch / 2,
                moving_to_fixed_affine=model.M,
                initial_um=initial,
                origin_only_um=no_warp.M,
                xy_formula="fixed x solves x + d(x) = M(a) in um. Array indexing YX. Pixel centres start at 0.5",
                sampling="a = inverse(M)(x + d(x)). Bilinear original intensities, nearest for label rasters.",
                local_lattice=model.lattice.to_dict() if model.lattice else None,
                diagnostics=diag,
                provenance="automated DAPI peaks, no manual landmarks",
                channel_keys=CHANNELS,
                development=development,
                rule_hash=lock["fingerprint"],
            ),
        )
        plot_region(
            images,
            aligned,
            no_warp.sample(ak, ag, g),
            valid,
            tab,
            native,
            k,
            record,
            folder / "diagnostic.png",
        )
        plot_rejections(images, tab, folder / "rejected.png")
        written = []
        output_dir(dst)
        for p in sorted(folder.iterdir()):
            target = figs / (s + "_" + p.name) if p.suffix == ".png" else dst / p.name
            p.replace(target)
            written.append(target)
    record["worker_s"] = round(time.monotonic() - start, 4)
    record["peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    record["job_id"] = os.getenv("SLURM_JOB_ID", "foreground")
    writej(manifest, dict(record=record, key=key, artifacts=hash_files(written)))
    return record


def deformation_map(model, grid, step):
    """Forward determinant sampled in the fixed coordinate system at tile centres."""
    h, w = np.ceil(np.array(grid.shape) / step).astype(int)
    j, i = np.indices((h, w))
    x = grid.origin + (np.c_[i.ravel(), j.ravel()] + 0.5) * step
    eps = 0.01
    u = (model.residual(x + [eps, 0]) - model.residual(x - [eps, 0])) / (2 * eps)
    v = (model.residual(x + [0, eps]) - model.residual(x - [0, eps])) / (2 * eps)
    det = (1 + u[:, 0]) * (1 + v[:, 1]) - u[:, 1] * v[:, 0]
    require(np.min(det) > 0, "Fold in sampled warp")
    jac = abs(np.linalg.det(model.M[:, :2])) / det
    return dict(
        forward_jacobian=jac.reshape(h, w).astype("float32"),
        local_xy_um=model.residual(x).reshape(h, w, 2).astype("float32"),
        tile_um=step,
        origin_um=grid.origin,
    )


def masks_pitch(s):
    return readj(section_dir(s) / "grid.json")["source_pitch_um"]


def worker(args):
    require(args.phase == "align", "Expected --phase align")
    lock = lock_support()
    if args.mode == "full":
        from .runner import validate

        validate(2, "pilot", False)
    t = roster(args.mode)
    if args.index is not None:
        t = t.iloc[[args.index]]
    for s in t.section:
        process(s, args.mode, load_yaml(CONFIG), lock, args.force)


def coverage(q, by):
    return (
        q.groupby(by)
        .agg(
            components=("section", "size"),
            localized=("passing", "sum"),
            audit_n=("n_audit", "sum"),
            tissue_um2=("tissue_um2", "sum"),
            retained_um2=("valid_um2", "sum"),
            dermis_um2=("dermis_um2", "sum"),
            supported_dermis_um2=("valid_dermis_um2", "sum"),
            median_p90_um=("tre_p90_um", "median"),
        )
        .reset_index()
        .assign(
            retained=lambda t: t.retained_um2 / t.tissue_um2,
            pass_rate=lambda t: t.localized / t.components,
        )
    )


def reg_summary(q, folder):
    from .plotting import BLUE, GREY, RUST, TEAL, plt, save

    fig, ax = plt.subplots(1, 2, figsize=(10.3, max(2.5, len(q) * 0.25 + 1.5)), sharey=True)
    order = q.sort_values(["donor", "section"]).reset_index(drop=True)
    y = np.arange(len(order))
    ax[0].plot(order.tre_p90_um, y, "o", color=TEAL, ms=4, label="Selected")
    ax[0].plot(order.coarse_p90_um, y, ".", color=GREY, ms=5, label="Coarse")
    ax[0].axvline(2.5, c=RUST, linestyle="--", lw=1)
    ax[0].legend(frameon=False, ncol=2, fontsize=8, loc="lower right", bbox_to_anchor=(1, 1))
    ax[0].set(
        yticks=y,
        yticklabels=order.donor + "   " + order.section,
        xlim=(0, max(3, order.coarse_p90_um.max() + 0.2)),
        xlabel="90th percentile of held-out error (µm)",
    )
    ax[0].tick_params(labelsize=8)
    for i, r in enumerate(order.itertuples()):
        ax[1].barh(i, r.valid_fraction * 100, height=0.65, color=BLUE if r.role == "outer" else GREY)
    ax[1].set(xlabel="Supported tissue (%)", xlim=(0, 100))
    ax[0].set_title("A   DAPI", loc="left")
    ax[1].set_title("B   Local coverage")
    ax[0].invert_yaxis()
    fig.tight_layout()
    return save(fig, folder / "registration_summary.png")


def execute(args):
    from .runner import validate

    c = load_yaml(CONFIG)
    mode = args.mode
    root, docs, out = paths(mode)
    if mode == "full":
        validate(2, "pilot", False)
    lock = lock_support()
    verify(lock["selection_inputs"])
    t = roster(mode)
    records = []
    inputs = [root / "physical_sections.tsv", root / "native_windows.json", MAN / "akoya_channels.tsv"]
    outputs = []
    counts = []
    for s in t.section:
        records.append(process(s, mode, c, lock, args.force))
        src = BASE / s / "registration.json"
        outputs += [src, *map(resolve, readj(src)["artifacts"])]
        aux = DER / "audit" / "landmarks" / s
        outputs.extend([aux / "manifest.json", aux / "candidates.parquet"])
        inputs.extend(registration_paths(s))
        w = pd.read_parquet(BASE / s / "landmarks.parquet")
        landmarks.disjoint(w)
        counts.append(
            w.groupby(["role", "stratum", "reason"], dropna=False)
            .size()
            .reset_index(name="n")
            .assign(section=s)
        )
        meta = readj(BASE / s / "transform.json")
        reg = Warp.load(BASE / s / "transform.npz")
        test = w.loc[w.accepted & w.role.eq("audit")]
        require(np.allclose(errors(reg, test), test.tre_um, atol=1e-5), "Transform reload mismatch")
        require(regular(meta["diagnostics"], c), "Geometric failure")
    q = pd.DataFrame(records)
    q["passing"] = q.status.eq("local_support")
    require(
        (
            q.tissue_um2
            == q.outside_crop_um2 + q.texture_excluded_um2 + q.support_excluded_um2 + q.valid_um2
        ).all(),
        "Tissue budget",
    )
    tabs = {
        "registration_qc": q,
        "registration_by_donor": coverage(q, "donor"),
        "registration_by_condition": coverage(q, "condition"),
        "landmark_attrition": pd.concat(counts, ignore_index=True),
    }
    for label, data in tabs.items():
        p = out / (label + ".tsv")
        tsv(data, p)
        outputs.append(p)
    outputs.append(reg_summary(q, out / "figures"))
    pooled = pd.concat(
        [
            pd.read_parquet(BASE / s / "landmarks.parquet")
            .query("accepted and role=='audit'")
            .assign(section=s)
            for s in t.section
        ]
    )
    z = dict(
        sections=len(q),
        local_support=int(q.passing.sum()),
        n_donors=int(q.donor.nunique()),
        n_automated=len(pooled),
        n_manual=0,
        pooled_um=quant(pooled.tre_um),
        donors_with_support=int(q.loc[q.passing, "donor"].nunique()),
        tissue_um2=int(q.tissue_um2.sum()),
        valid_um2=int(q.valid_um2.sum()),
        valid_dermis_um2=int(q.valid_dermis_um2.sum()),
        retained=float(q.valid_um2.sum() / q.tissue_um2.sum()),
        methods=q.method.value_counts().to_dict(),
        radius_um=lock["radius_um"],
        minimum=lock["minimum"],
        coarse_only=q.loc[~q.passing, "section"].tolist(),
        worst_p90_um=float(q.tre_p90_um.max()),
        max_inverse_um=float(q.max_roundtrip_um.max()),
        jacobian_bounds=[float(q.min_jac.min()), float(q.max_jac.max())],
    )
    sample = q[q.section == PILOT_ID].iloc[0]
    report = docs / "registration.md"
    hdr = f"""# 02 · Same-section registration · {mode}

## Geometric evidence

{z["local_support"]} of {z["sections"]} components from {z["n_donors"]} donors have local support. Across {z["n_automated"]:,} accepted held-out automated peak pairs, median, 90th and 95th percentile errors were {z["pooled_um"]["median"]:.3f}, {z["pooled_um"]["p90"]:.3f} and {z["pooled_um"]["p95"]:.3f} µm. These are pooled landmarks. They are not independent patient measurements. The worst component p90 was {z["worst_p90_um"]:.3f} µm. {z["retained"]:.1%} of {z["tissue_um2"] / 1e6:.2f} mm² of tissue and {z["valid_dermis_um2"] / 1e6:.2f} mm² of provisional dermis remain. Coarse only or failed components include {", ".join(z["coarse_only"]) or "none"}. The disputed donor section was excluded upstream.

The BK22 pilot has {sample.n_audit} audit pairs in {sample.n_audit_blocks} blocks. The p90 was {sample.no_warp_p90_um:.2f} µm at matched crop origins, {sample.coarse_p90_um:.3f} µm after orientation and {sample.tre_p90_um:.3f} µm for the selected {sample.method}. No existing author transform or aligned crop was available to test. The unrotated raw origin placement is a diagnostic lower baseline only. No reader verified the point pairs. Accuracy is conditional on visible, uniquely recoverable peaks and may be optimistic for badly damaged tissue.

## Estimation

Xenium is fixed. Release GeoJSON bounds refer to the original upper-left Akoya corner. The pitch is measured for each source image. A local pixel index i in either image represents corner + (i + 0.5) × pitch in µm. The Xenium focused C0 level 2 image is sampled onto the 1 µm analysis lattice. Akoya level 1 is the original intensity source for analysis. Native tiles are reserved for visual checks. No serial registration is performed.

Spatial blocks are 192 µm squares in absolute Xenium coordinates. For column i and row j, (i + 2j) modulo 5 assigns 0 to final audit, 1 to development and the remaining values to fitting. The fitting subset of scale-limited RootSIFT correspondences supplies the orientation and similarity initialization with reflection considered on failed orientation consensus. Fixed nuclear candidates require a unique nearest high-contrast DAPI peak within 3.5 µm of a nuclear centroid. Detect peaks independently on the two original grids. Select distributed candidates at least 48 µm inside each block. A 25 µm square template searches ±16 µm about the initial placement. Reject edge maxima, correlation under 0.52, competing maxima within 0.08, reverse inconsistency above 1.6 µm, lack of a moving peak within 2.8 µm of the patch estimate and shared moving peaks. The 2.8 µm criterion compares two independent peak-localization cues. It does not censor final errors. Rejected candidates and their reasons remain in landmarks.parquet. One example of each of up to six rejection types is shown for visual inspection with no manual promotion. Margin labels mark points within 60 µm of the tissue edge.

Fit an affine map M from Akoya to Xenium using Huber weights and a 2 µm transition. Also estimate local patch translations deposited on a 32 µm lattice, smoothed at 150 µm with shrinkage toward zero. For moving point a the forward map solves x + d(x) = M(a) by iteration. Resampling uses a = inverse(M)(x + d(x)) directly. The stored lattice is bilinear. Check all corner derivatives for folds and strain, then verify numerical inverses. The Jacobian range relative to orientation was {q.min_jac.min():.4f} to {q.max_jac.max():.4f} and worst round trip {q.max_roundtrip_um.max():.3g} µm. A local correction must improve development p90 by at least 0.05 µm with at most 0.02 µm p95 deterioration. The simpler initial map is retained if affine development p90 deteriorates by more than 0.02 µm. Selection counts are {z["methods"]}. Final audit landmarks are never used to choose the transform.

## Confidence and exclusions

The BK22 development grid selected radius {z["radius_um"]} µm and minimum {z["minimum"]} unique matches using the first candidate reaching 70% development tissue coverage. The frozen rule is in configs/registration_lock.json. Each 8 µm tile needs at least two distinct audit blocks, the nearest match within 235 µm, enough matches and the conservative empirical p90 at most 2.5 µm among at most 64 nearest matches in radius. The distance guard covers a tile half-diagonal. Insufficient crop support, DAPI patch SD below 7 on either normalized image, correlation below 0.28 in a 49 µm window, or insufficient cross-fit evidence also exclude a pixel. Hard support is separate from continuous supervision weights. Four spatial fits within fitting blocks produce out-of-fold displacement errors. Weight equals exp(−0.5 × (local cross-fit p90 / 2.5)²) times the count divided by twice the minimum, capped at one. It is zero off support. The floor for a locally usable section is 40 audit matches in five blocks and 73,728 supported µm². A pass means local support only. Do not extend measured accuracy into the red regions.

{md_table(tabs["registration_by_donor"].round(3))}

{md_table(tabs["registration_by_condition"].round(3))}

## Handoff

The results directory contains registration_qc.tsv, attrition by stratum and per-section diagnostics and rejection galleries in registration/. The data root contains derived/registration per section. Read support.npz before using any channel. Intensities were resampled once with bilinear interpolation. The mask sampler uses nearest neighbor. Irrelevant or competing tissue is blanked. The three native pilot files include reprojected channels, Xenium DAPI, origin and pitch. Full-resolution panels show original level-0 tiles sampled directly onto the native Xenium grid. The next step separates protein-only training targets from independent reader files.
"""
    atomic(report, hdr)
    outputs.append(report)
    return Result(
        inputs,
        outputs,
        z,
        exclusions=z["coarse_only"] + ["Disputed BK22 S29", "Unsupported areas"],
        deviations=["Automated correspondence audit only", "No released palom transform found"],
        needs=["Human verification of landmark quality remains unavailable"],
        configs=[CONFIG, LOCK],
        next_task="Build protein-only weak references and blinded reader packets.",
        commands=["python -m arborst.cli register --mode " + mode + " --phase align"],
    )
