"""DAPI-only correspondence checks. Never use disease, protein signal or predictions.

The section audit uses fixed spatial training blocks. Held-out blocks are reserved
for the subsequent registration audit. A match here is not a registration pass.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .common import SEED

BLOCK_UM = 192.0
STRATA = ["fit", "development", "audit"]


def block_ids(xy):
    a = np.floor(np.asarray(xy) / BLOCK_UM).astype(np.int64)
    # A periodic layout distributes final and development blocks across the tissue.
    phase = (a[..., 0] + 2 * a[..., 1]) % 5
    role = np.where(phase == 0, 2, np.where(phase == 1, 1, 0))
    gap = np.minimum(np.mod(xy, BLOCK_UM), BLOCK_UM - np.mod(xy, BLOCK_UM)).min(axis=-1)
    return role, gap, a


def robust_u8(im):
    small = im[::4, ::4].astype(np.float32)
    lo, hi = np.percentile(small, [30, 99.7])
    t = np.maximum(im.astype(np.float32) - lo, 0)
    t = np.clip(np.log1p(10 * t / (max(hi - lo, 1))) / np.log(11), 0, 1)
    return (255 * t).astype("uint8")


def sift(im, grid, mask=None, fit_only=False, mirror=False):
    scale = grid.pitch / 1.7
    image = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if mirror:
        image = cv2.flip(image, 1)
    image = robust_u8(image)
    if mask is not None:
        mask = cv2.resize(mask.astype("uint8"), image.shape[::-1], interpolation=cv2.INTER_NEAREST)
    detector = cv2.SIFT_create(nfeatures=30000, contrastThreshold=0.033)
    keys, desc = detector.detectAndCompute(image, mask)
    if desc is None:
        return np.empty((0, 2)), None
    px = np.array([k.pt for k in keys])
    if mirror:
        px[:, 0] = image.shape[1] - 1 - px[:, 0]
    spacing = grid.pitch * np.asarray(grid.shape[::-1]) / np.asarray(image.shape[::-1])
    xy = grid.origin + (px + 0.5) * spacing
    if fit_only:
        role, edge, _ = block_ids(xy)
        size = np.array([k.size for k in keys]) * max(spacing)
        use = (role == 0) & (edge > np.maximum(20, 3 * size)) & (size < 16)
        xy, desc = xy[use], desc[use]
    # RootSIFT
    return xy, np.sqrt(desc / np.maximum(desc.sum(1, keepdims=True), 1))


def inlier_pairs(fixed, moving, ratio=0.8):
    """Unique matches under scale-constrained, orientation-free similarity."""
    f, df = fixed
    m, dm = moving
    if len(f) < 6 or len(m) < 6:
        return np.empty((0, 4)), None
    cv2.setRNGSeed(SEED)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=100))
    pairs = matcher.knnMatch(df, dm, k=2)
    used = set()
    links = []
    for a, b in sorted(pairs, key=lambda pair: pair[0].distance):
        if a.distance < ratio * b.distance and a.trainIdx not in used:
            used.add(a.trainIdx)
            links.append((a.queryIdx, a.trainIdx))
    if len(links) < 5:
        return np.empty((0, 4)), None
    ia, ib = np.array(links).T
    x, y = m[ib], f[ia]
    model, inliers = cv2.estimateAffinePartial2D(
        x, y, method=cv2.RANSAC, ransacReprojThreshold=16.0, maxIters=5000, confidence=0.999
    )
    if model is None:
        return np.empty((0, 4)), None
    return np.c_[x, y][inliers.ravel().astype(bool)], model


def check_pair(xen, xgrid, ak, agrid, mask=None):
    fixed = sift(xen, xgrid, mask, True)
    options = []
    for mirror in (False, True):
        mov = sift(ak, agrid, mirror=mirror)
        if mirror:
            mov[0][:, 0] *= -1
        pairs, m = inlier_pairs(fixed, mov)
        if m is None:
            continue
        if mirror:
            pairs[:, 0] *= -1
            m[:, 0] *= -1
        options.append((len(pairs), mirror, m, pairs))
        if len(pairs) > 60:
            break
    if not options:
        return dict(verified=False, inliers=0, reason="no_DAPI_consensus"), pd.DataFrame()
    n, mirrored, m, pairs = max(options, key=lambda x: x[0])
    span = np.ptp(pairs[:, 2:], axis=0)
    scale = np.sqrt(abs(np.linalg.det(m[:, :2])))
    angle = np.degrees(np.arctan2(m[1, 0], m[0, 0]))
    blocks = np.unique(block_ids(pairs[:, 2:])[2], axis=0)
    passed = n >= 12 and 0.92 < scale < 1.08 and len(blocks) >= 5 and min(span) > 400
    return dict(
        verified=bool(passed),
        inliers=n,
        reason="" if passed else "insufficient_DAPI_consensus",
        fit_blocks=len(blocks),
        coarse_scale=float(scale),
        coarse_angle_deg=float(angle),
        mirrored=mirrored,
        matrix_akoya_um_to_xenium_um=m.tolist(),
        span_x_um=float(span[0]),
        span_y_um=float(span[1]),
    ), pd.DataFrame(pairs, columns=["a_x_um", "a_y_um", "x_um", "y_um"])
