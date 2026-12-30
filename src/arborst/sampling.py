"""A registration-only sampling frame and a separately enriched case series."""

from __future__ import annotations

from itertools import combinations, product

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from .common import digest, readj, require
from .components import section_dir
from .weak import REGISTERED, root
from .xenium import Grid

DEPTH = ("shallow", "middle", "deep")
KEYS = ["section", "y_px", "x_px"]


def rng_for(seed, donor, purpose):
    value = int(digest([seed, donor, purpose])[:16], 16)
    return np.random.default_rng(value)


def frame(dermis, tissue, epithelial, forbidden, registered, g, c):
    """Enumerate complete fixed squares, without looking at target or predictor values."""
    w = c["field_um"]
    require(g.pitch == 1 and w == int(w), "Field sampling expects a 1 µm grid")
    require(
        all(
            a.shape == tuple(g.shape) and a.dtype == bool
            for a in (dermis, tissue, epithelial, forbidden, registered)
        ),
        "Bad sampling masks",
    )
    require(not (dermis & (~tissue | epithelial | forbidden)).any(), "Contradictory tissue mask")
    support = registered & dermis
    if epithelial.any():
        depth = cv2.distanceTransform((~epithelial).astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        basis = "epithelial"
    else:
        depth = cv2.distanceTransform(
            np.pad(tissue.astype("uint8"), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )[1:-1, 1:-1]
        basis = "tissue_edge"
    rows = []
    h, n = support.shape
    for y, x in product(range(0, h - w + 1, w), range(0, n - w + 1, w)):
        sl = np.s_[y : y + w, x : x + w]
        m = support[sl]
        count = int(m.sum())
        frac = count / (w * w)
        if frac < c["challenge_min_fraction"] or forbidden[sl].any():
            continue
        rows.append(
            {
                "x_px": x,
                "y_px": y,
                "x_um": g.x0 + x,
                "y_um": g.y0 + y,
                "width_um": w,
                "valid_um2": count,
                "registered_dermal_fraction": frac,
                "dermis_um2": int(dermis[sl].sum()),
                "depth_um": float(np.median(depth[sl][m])),
                "depth_basis": basis,
                "primary_eligible": frac >= c["dermal_min_fraction"],
            }
        )
    table = pd.DataFrame(rows)
    require(
        len(table) > 0 and table.primary_eligible.sum() >= 3,
        "Too few eligible fields for depth sampling",
    )
    ranks = table[table.primary_eligible].sort_values(["depth_um", "y_px", "x_px"])
    groups = np.minimum(2, np.arange(len(ranks)) * 3 // len(ranks))
    limits = ranks.depth_um.to_numpy()[[np.flatnonzero(groups == i)[0] for i in (1, 2)]]
    table["depth"] = np.asarray(DEPTH)[np.searchsorted(limits, table.depth_um, side="right")]
    table.loc[ranks.index, "depth"] = np.asarray(DEPTH)[groups]
    return table


def case_scores(ids, state, domain, dapi, collagen, cd31, pdpn):
    """Heuristics for challenge sampling only. All names describe candidates."""
    blood = ids[0]
    small = long = apposed = partial = 0.0
    count, area = np.unique(blood[blood > 0], return_counts=True)
    centers = []
    for k, a in zip(count, area, strict=True):
        y, x = np.nonzero(blood == k)
        centers.append([x.mean(), y.mean()])
        if a > 5:
            ev = np.linalg.eigvalsh(np.cov([x, y]))
            long = max(long, np.sqrt((ev[1] + 1) / (ev[0] + 1)) * min(1, np.sqrt(ev[1]) / 12))
        box = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
        if (state[1][box] == 1).any() and a < 450:
            small = max(small, 1 / (1 + a / 200))
        border = (x == 0) | (x == blood.shape[1] - 1) | (y == 0) | (y == blood.shape[0] - 1)
        partial = max(partial, float(border.sum()))
    if len(centers) > 1:
        apposed = 1 / (1 + pdist(centers).min() / 10)
    # Context is only an enrichment signal. Do not assert a negative, a tear or a gland.
    low = dapi < np.percentile(dapi[domain], 35)
    low = cv2.morphologyEx(
        (low & domain).astype(np.uint8),
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )
    m = (collagen > np.percentile(collagen[domain], 80)) & (pdpn > np.percentile(pdpn[domain], 70))
    gland = int((m & domain & (cd31 < np.percentile(cd31[domain], 60))).sum())
    return {
        "small_ring": float(small),
        "longitudinal": float(long),
        "apposed": float(apposed),
        "partial": float(partial),
        "gland_like": gland,
        "tear_like": int(low.sum()),
        "lymphatic": int((state[2] == 1).sum()),
        "low_signal": 1 / (1 + float(np.percentile(cd31[domain], 99))),
    }


def section_frame(record, c):
    s = record.section
    d = section_dir(s)
    g = Grid(**readj(d / "grid.json")["grid"])
    with np.load(d / "support.npz") as z, np.load(REGISTERED / s / "support.npz") as r:
        table = frame(z["dermis"], z["tissue"], z["epithelial"], z["forbidden"], r["valid"], g, c)
        domain = z["dermis"] & r["valid"]
    table["section"] = s
    table["donor"] = record.donor
    with np.load(root(s) / "weak.npz") as z:
        state = z["state"]
        ids = z["ids"]
        require(np.array_equal(domain, z["domain"]), "Unexpected registration or class support")
        require((state[:, ~domain] == -1).all(), "A target lies outside the eligible area")
        require(np.array_equal(ids > 0, state[[0, 2]] == 1), "Inconsistent reference objects")
        require((np.sum(state > 0, axis=0) <= 1).all(), "Conflicting class labels")
    channels = [
        np.load(REGISTERED / s / (k + ".npy"), mmap_mode="r")
        for k in ("dapi", "collagen_iv", "cd31", "podoplanin")
    ]
    hints = []
    for f in table.itertuples():
        sl = np.s_[f.y_px : f.y_px + f.width_um, f.x_px : f.x_px + f.width_um]
        hints.append(
            case_scores(
                ids[:, sl[0], sl[1]], state[:, sl[0], sl[1]], domain[sl], *(a[sl] for a in channels)
            )
        )
    return pd.concat([table, pd.DataFrame(hints).add_prefix("hint_")], axis=1)


def allocation(counts, n):
    """At least one per nonempty stratum, then Hamilton apportionment to unused capacity."""
    counts = np.asarray(counts, dtype=int)
    require(
        (counts > 0).all() and len(counts) <= n <= sum(counts), "Insufficient primary sample capacity"
    )
    if n == sum(counts):
        return counts.copy()
    share = (n - len(counts)) * (counts - 1) / (sum(counts) - len(counts))
    quota = 1 + np.floor(share).astype(int)
    order = np.argsort(-(share - np.floor(share)), kind="stable")
    quota[order[: n - quota.sum()]] += 1
    require(quota.sum() == n and (quota <= counts).all(), "Field allocation overflow")
    return quota


def sample_donor(table, c, calibration=False):
    """Select primary fields, then challenges from remaining fields. Label only after sampling."""
    require(table.donor.nunique() == 1, "Draw one donor at a time")
    table = table.sort_values(KEYS).reset_index(drop=True).copy()
    donor = table.donor.iloc[0]
    seed = c["seed"]
    n = c["n_pilot_primary"] if calibration else c["n_primary_per_donor"]
    strata = table.loc[table.primary_eligible].groupby(["section", "depth"], sort=True).groups
    quota = allocation([len(k) for k in strata.values()], n)
    table["primary_pi"] = 0.0
    table["primary_n"] = 0
    table["primary_N"] = 0
    table["selected"] = False
    table["draw_pi"] = np.nan
    table["sample"] = ""
    table["challenge"] = ""
    table["double_read"] = False
    table["double_read_pi"] = 0.0
    table["review_use"] = "calibration" if calibration else "evaluation"
    primary_rng = rng_for(seed, donor, "primary")
    for i, take in zip(strata.values(), quota, strict=True):
        table.loc[i, ["primary_pi", "primary_n", "primary_N"]] = [take / len(i), int(take), len(i)]
        selected = primary_rng.choice(i, size=int(take), replace=False)
        table.loc[selected, "selected"] = True
        table.loc[selected, "sample"] = "primary"
        table.loc[selected, "draw_pi"] = take / len(i)
    challenge_rng = rng_for(seed, donor, "challenge")
    for label in c["challenge"]:
        col = "hint_" + label
        candidates = table.loc[~table.selected].sort_values(
            [col, *KEYS], ascending=[False, True, True, True]
        )
        best = candidates.head(3)
        require(len(best) > 0, "Insufficient challenge fields")
        key = challenge_rng.choice(best.index.to_numpy())
        table.loc[key, "selected"] = True
        table.loc[key, "sample"] = "challenge"
        table.loc[key, "challenge"] = label
        table.loc[key, "draw_pi"] = 1 / len(best)
    reader_rng = rng_for(seed, donor, "double")
    if calibration:
        table.loc[table.selected, "double_read"] = True
        table.loc[table.selected, "double_read_pi"] = 1.0
    else:
        sets = [table["sample"].eq("primary") & table.depth.eq(v) for v in DEPTH]
        for mask in sets + [table["sample"].eq("challenge")]:
            idx = table.index[mask]
            require(len(idx) >= 2, "Insufficient depth for reader allocation")
            table.loc[idx, "double_read_pi"] = 2 / len(idx)
            table.loc[reader_rng.choice(idx, size=2, replace=False), "double_read"] = True
    table["seed"] = seed
    table["field_id"] = [
        "f" + digest([seed, "opaque-v1", s, int(y), int(x)])[:18]
        for s, y, x in table[KEYS].itertuples(index=False, name=None)
    ]
    table["weight"] = np.where(
        table["sample"].eq("primary"), 1 / table.primary_pi.where(table.primary_pi > 0), np.nan
    )
    return table


def check_coverage(fields):
    """Reject shared XY even when different section keys use a common raw region."""
    require(fields.field_id.is_unique and not fields.duplicated(KEYS).any(), "Duplicate field")
    require((fields.valid_um2 > 0).all(), "No valid pixels")
    for _, a in fields.groupby("bundle"):
        for p, q in combinations(a.itertuples(), 2):
            require(
                p.x_um + p.width_um <= q.x_um
                or q.x_um + q.width_um <= p.x_um
                or p.y_um + p.width_um <= q.y_um
                or q.y_um + q.width_um <= p.y_um,
                "Duplicated source pixels",
            )
    primary = fields["sample"].eq("primary")
    require(
        (fields.loc[primary, "weight"] >= 1).all() and fields.loc[~primary, "weight"].isna().all(),
        "Invalid design weight",
    )


def precision(c, n_donors):
    """Illustrative design calculations. Parameters are scenarios, never observations."""
    rows = []
    p = c["precision_scenarios"]
    n = c["n_primary_per_donor"]
    for sd, rho in product(p["reader_sd"], p["field_icc"]):
        a = (p["target_half_width"] / (p["multiplier"] * sd)) ** 2 * n_donors
        size = np.ceil((1 - rho) / (a - rho)) if a > rho else np.nan
        rows.append(
            {
                "donors": n_donors,
                "assumed_sd": sd,
                "assumed_icc": rho,
                "fields_per_donor": n,
                "approximate_half_width": p["multiplier"]
                * sd
                * np.sqrt((rho + (1 - rho) / n) / n_donors),
                "limiting_half_width": p["multiplier"] * sd * np.sqrt(rho / n_donors),
                "target": p["target_half_width"],
                "required_per_donor": max(1, int(size)) if np.isfinite(size) else None,
                "attainable": bool(np.isfinite(size)),
                "basis": "planning_only",
            }
        )
    return pd.DataFrame(rows)
