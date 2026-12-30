"""DAPI-only, block-separated nuclear correspondences on the original two grids."""

from __future__ import annotations
import cv2
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from .common import require
from .pairing import robust_u8, block_ids, STRATA, BLOCK_UM
from .warp import Warp, apply


def peaks(u8, grid):
    """Independent subpixel high-contrast DAPI maxima, localized before registration."""
    smooth = cv2.GaussianBlur(u8, (0, 0), sigmaX=1.45 / grid.pitch)
    bg = cv2.GaussianBlur(smooth, (0, 0), sigmaX=5 / grid.pitch)
    score = cv2.subtract(smooth, bg)
    # Use local maxima and positive contrast. Reject a flat or empty plate.
    maxed = (score == cv2.dilate(score, np.ones((5, 5), np.uint8))) & (score >= 12) & (smooth >= 40)
    maxed[:4] = False
    maxed[-4:] = False
    maxed[:, :4] = False
    maxed[:, -4:] = False
    y, x = np.nonzero(maxed)
    if not len(x):
        return np.zeros((0, 2)), np.zeros(0)
    # A quantized plateau is a single candidate.
    _, component = cv2.connectedComponents(maxed.astype("uint8"))
    _, take = np.unique(component[y, x], return_index=True)
    x, y = x[take], y[take]
    num = np.zeros((len(x), 2))
    den = np.zeros(len(x))
    for i in range(-3, 4):
        for j in range(-3, 4):
            if i * i + j * j > 10:
                continue
            weight = score[y + j, x + i].astype(float) ** 1.5
            num[:, 0] += i * weight
            num[:, 1] += j * weight
            den += weight
    xy = grid.physical(np.c_[x, y] + num / den[:, None])
    return xy, score[y, x]


def draw_candidates(u8, grid, nuclei, tissue, config):
    require(grid.pitch == 1 and config["fixed_block_um"] == BLOCK_UM, "Unexpected registration scale")
    coords, strength = peaks(u8, grid)
    require(len(coords) > 0, "No nuclear maxima")
    nuc = nuclei[["x_um", "y_um"]].to_numpy()
    dist, j = cKDTree(coords).query(nuc)
    inverse = cKDTree(nuc).query(coords)[1]
    role, edge, ij = block_ids(coords[j])
    px = np.rint(grid.pixel(coords[j])).astype(int)
    x, y = px.T
    margin = config["block_margin_um"]
    inside = (x >= margin) & (y >= margin) & (x < grid.shape[1] - margin) & (y < grid.shape[0] - margin)
    use = (inverse[j] == np.arange(len(nuc))) & (dist <= 3.5) & (edge >= margin) & inside & tissue[y, x]
    # Spread selections across each block first, then by DAPI contrast only.
    sel = np.flatnonzero(use)
    pts = coords[j[sel]]
    bins = np.floor(pts / 24).astype(int)
    tab = pd.DataFrame(
        dict(
            x_um=pts[:, 0],
            y_um=pts[:, 1],
            fixed_id=j[sel],
            ix=x[sel],
            iy=y[sel],
            nucleus_label=nuclei.label_id.to_numpy()[sel],
            block_x=ij[sel, 0],
            block_y=ij[sel, 1],
            role=np.array(STRATA)[role[sel]],
            amplitude=strength[j[sel]],
            sub_x=bins[:, 0],
            sub_y=bins[:, 1],
            edge_um=edge[sel],
        )
    )
    tab = tab.sort_values(["amplitude", "fixed_id"], ascending=[False, True])
    tab["order"] = tab.groupby(["sub_x", "sub_y"]).cumcount()
    tab = tab.sort_values(["order", "amplitude", "fixed_id"], ascending=[True, False, True])
    tab = tab.groupby(["block_x", "block_y"]).head(config["max_nuclei_per_block"]).reset_index(drop=True)
    dist = cv2.distanceTransform(tissue.astype("uint8"), cv2.DIST_L2, 5)
    tab["margin_um"] = dist[tab.iy, tab.ix]
    tab["stratum"] = np.where(tab.margin_um <= 60, "edge", "interior")
    tab["block"] = tab.block_x.astype(str) + "_" + tab.block_y.astype(str)
    return tab


def correlation_shift(fixed, moving, x, y, radius, search):
    """Match a square patch and check the runner-up away from the central peak."""
    w = radius + search
    a = fixed[y - radius : y + radius + 1, x - radius : x + radius + 1]
    b = moving[y - w : y + w + 1, x - w : x + w + 1]
    if b.shape != (2 * w + 1, 2 * w + 1) or a.shape != (2 * radius + 1, 2 * radius + 1):
        return np.zeros(2), -1.0, 0.0, True
    m = cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)
    _, maximum, _, (i, j) = cv2.minMaxLoc(m)
    if not (0 < i < m.shape[1] - 1 and 0 < j < m.shape[0] - 1):
        return np.array([i - search, j - search]), maximum, 0.0, True

    def delta(l, c, h):
        return float(np.clip(0.5 * (l - h) / min(l - 2 * c + h, -1.0e-8), -0.5, 0.5))

    d = (
        np.array(
            [
                i + delta(*m[j, i - 1 : i + 2].astype(float)),
                j + delta(*m[j - 1 : j + 2, i].astype(float)),
            ]
        )
        - search
    )
    m[max(j - 3, 0) : j + 4, max(i - 3, 0) : i + 4] = -1
    return d, maximum, maximum - float(m.max()), False


def disjoint(tab):
    ok = tab.loc[tab.accepted]
    require(ok.fixed_id.is_unique and ok.moving_id.is_unique, "Nonunique landmarks")
    require(tab.groupby("block").role.nunique().max() == 1, "Split blocks")
    require(set(ok.role) <= set(STRATA), "Unknown partition")
    for a in ["x_um", "y_um", "a_x_um", "a_y_um"]:
        require(np.isfinite(ok[a]).all(), "Nonfinite landmarks")
    role, edge, _ = block_ids(tab[["x_um", "y_um"]].to_numpy())
    require((np.array(STRATA)[role] == tab.role.to_numpy()).all(), "Incorrect block assignment")
    require(np.allclose(edge, tab.edge_um), "Missing physical edge buffer")


def correspondences(ximg, xgrid, ak, agrid, initial, nuclei, tissue, config):
    """Neither vascular intensity nor biological labels enter this function."""
    require(
        config["block_margin_um"] > config["template_radius_um"] + 2 * config["search_radius_um"] + 1,
        "Matching window could cross blocks",
    )
    fixed = robust_u8(ximg)
    original = robust_u8(ak)
    candidates = draw_candidates(fixed, xgrid, nuclei, tissue, config)
    a, strength = peaks(original, agrid)
    require(len(a) > 0, "No moving DAPI peaks")
    orient = Warp(initial)
    moving = orient.sample(original, agrid, xgrid)
    fixed = cv2.GaussianBlur(fixed, (3, 3), 0.65)
    moving = cv2.GaussianBlur(moving, (3, 3), 0.65)
    radius = int(config["template_radius_um"])
    search = int(config["search_radius_um"])
    offsets = []
    for x, y in zip(candidates.ix, candidates.iy, strict=True):
        d, score, gap, edge = correlation_shift(fixed, moving, x, y, radius, search)
        cycle = 999.0
        if not edge and score >= config["min_ncc"] and gap >= config["min_gap"]:
            i, j = np.rint(d).astype(int)
            rev, rs, rg, re = correlation_shift(moving, fixed, x + i, y + j, radius, search)
            if not re and rs >= config["min_ncc"] and rg >= config["min_gap"]:
                cycle = float(np.linalg.norm(d + rev))
        offsets.append((float(d[0]), float(d[1]), score, gap, edge, cycle))
    out = candidates.join(
        pd.DataFrame(
            offsets, columns=["dx_patch_um", "dy_patch_um", "ncc", "gap", "search_edge", "cycle_um"]
        )
    )
    x = out[["x_um", "y_um"]].to_numpy()
    d = out[["dx_patch_um", "dy_patch_um"]].to_numpy()
    initial_xy = apply(initial, a)
    delta, index = cKDTree(initial_xy).query(x + d)
    out["moving_id"] = index
    out["a_x_um"] = a[index, 0]
    out["a_y_um"] = a[index, 1]
    out["peak_delta_um"] = delta
    out["coarse_um"] = np.linalg.norm(initial_xy[index] - x, axis=1)
    _, _, bins = block_ids(initial_xy[index])
    out["reason"] = np.select(
        [
            out.search_edge,
            out.ncc < config["min_ncc"],
            out.gap < config["min_gap"],
            out.cycle_um > config["max_cycle_um"],
            delta > config["max_peak_delta_um"],
            np.any(bins != out[["block_x", "block_y"]].to_numpy(), axis=1),
        ],
        ["search_edge", "correlation", "ambiguous", "nonreciprocal", "unpaired_peak", "block_crossing"],
        default="",
    )
    eligible = out.reason.eq("")
    repeated = out.loc[eligible, "moving_id"].duplicated(keep=False)
    out.loc[repeated.index[repeated], "reason"] = "nonunique_peak"
    out["accepted"] = out.reason.eq("")
    out["provenance"] = "automated_DAPI_bidirectional_peak_v1"
    disjoint(out)
    return out
