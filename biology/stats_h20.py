"""Conditional concentration nulls for allocated cells, with synchronized donor draws."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .stats import check_table, donor_hierarchy, donor_summary, require, rng


def h20(counts):
    """Share on the highest-count ceil(m/5) profiles. Empty profiles remain in m."""
    counts = np.asarray(counts)
    require(counts.ndim and counts.shape[-1] > 0, "No profiles")
    require(
        np.isfinite(counts).all() and (counts >= 0).all() and np.equal(counts, np.floor(counts)).all(),
        "Invalid profile counts",
    )
    k = (counts.shape[-1] + 4) // 5
    top = np.partition(counts, -k, axis=-1)[..., -k:].sum(axis=-1)
    n = counts.sum(axis=-1)
    return np.divide(top, n, out=np.full(n.shape, np.nan), where=n > 0)


def upper_tail(observed, null):
    """Upper-tail Monte Carlo randomization p-values, including all ties."""
    null = np.asarray(null, float)
    obs = np.asarray(observed, float)
    require(null.shape[:-1] == obs.shape and null.shape[-1] > 0, "Unaligned draws")
    require(np.isfinite(null).all() and np.isfinite(obs).all(), "Nonfinite statistic")
    return (1 + (null >= obs[..., None] - 1e-14).sum(axis=-1)) / (1 + null.shape[-1])


def draw_counts(capacity, n, draws, generator):
    """Uniform cell-level sampling without replacement, aggregated by profile."""
    availability = np.asarray(capacity, dtype=np.int64)
    require(
        np.array_equal(availability, capacity)
        and availability.ndim == 1
        and np.all(availability >= 0)
        and 0 <= n <= availability.sum(),
        "Bad stratum counts",
    )
    idx = np.flatnonzero(availability)
    result = np.zeros((draws, len(availability)), np.int64)
    if n and len(idx):
        result[:, idx] = generator.multivariate_hypergeometric(availability[idx], n, size=draws)
    return result


def _block_draw(cells, widths, labels, owners, draws, generator):
    """Permute entire spatial packets with equal capacity inside one matched stratum.

    Coordinate ranks within each packet remain in order. Irregular tissue need
    not admit a distance-preserving translation, so this is a robustness check.
    """
    points = cells[["x_um", "y_um"]].to_numpy()
    location = np.floor(points / widths).astype(int)
    buckets = defaultdict(list)
    for i, xy in enumerate(location):
        buckets[tuple(xy)].append(i)
    by_size = defaultdict(list)
    for bucket in buckets.values():
        by_size[len(bucket)].append(sorted(bucket, key=lambda i: (points[i, 1], points[i, 0], i)))
    count = len(labels)
    perm = np.broadcast_to(labels, (draws, count)).copy()
    movable = np.zeros(count, bool)
    for size, groups in by_size.items():
        if size < 2 or len(groups) < 2:
            continue
        idx = np.asarray(groups)
        stack = labels[idx]
        active = (stack.max(axis=0) != stack.min(axis=0)) & (np.ptp(owners[idx], axis=0) > 0)
        if not active.any():
            continue
        movable[idx[:, active]] = True
        order = generator.permuted(np.broadcast_to(np.arange(len(idx)), (draws, len(idx))), axis=1)
        perm[:, idx] = stack[order]
    return perm, int(movable.sum())


def shuffled_counts(cells, owners, labels, n_profiles, keys, draws, generator, block_um=None):
    """Condition on each stratum total, including the membership of the near band."""
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[tuple(key)].append(i)
    result = np.zeros((draws, n_profiles), np.int64)
    movable = changing = 0
    for idx in groups.values():
        target = labels[idx]
        ids = owners[idx]
        weights = np.bincount(ids, minlength=n_profiles)
        n = int(target.sum())
        if n == 0 or n == len(idx) or np.count_nonzero(weights) < 2:
            result += np.bincount(ids[target], minlength=n_profiles)
            continue
        if block_um is None:
            result += draw_counts(weights, n, draws, generator)
            move = len(idx)
        else:
            moved, move = _block_draw(cells.iloc[idx], block_um, target, ids, draws, generator)
            require(np.all(moved.sum(axis=1) == n), "Block totals changed")
            for k in np.unique(ids):
                result[:, k] += moved[:, ids == k].sum(axis=1)
        movable += move
        changing += int(move > 0)
    require(np.all(result.sum(axis=1) == labels.sum()), "Near-band totals changed")
    require(np.all(result <= np.bincount(owners, minlength=n_profiles)), "Excess cell assignments")
    return result, {
        "strata": len(groups),
        "movable_strata": changing,
        "movable_cells": movable,
        "movable_fraction": movable / max(1, len(cells)),
    }


def strata(cells, settings, controls=True):
    """Freeze matching strata before the label shuffle. Missing background gets its own bin."""
    positions = cells[["x_um", "y_um"]].to_numpy(float)
    parts = [
        cells.support_component.to_numpy(),
        np.floor(positions / settings["block_um"]),
        np.floor(cells.depth_um.to_numpy() / settings["depth_um"]),
        cells.appendage_um.to_numpy() < settings["appendage_cut_um"],
    ]
    if controls:
        local = cells["inflammation"].to_numpy(float)
        ok = np.isfinite(local)
        require(((local[ok] >= 0).all() and not np.isinf(local).any()), "Invalid inflammation")
        ranks = np.full(len(local), -1)
        if ok.any():
            cut = np.quantile(local[ok], [1 / 3, 2 / 3])
            ranks[ok] = np.searchsorted(cut, local[ok], side="left")
        parts.append(ranks)
    return np.column_stack(parts).astype(np.int64)


@dataclass
class Section:
    details: dict
    shares: np.ndarray | None = None
    curve: np.ndarray | None = None


def section_test(
    profiles,
    cells,
    cutoffs,
    plan,
    *,
    kind="composition",
    radius=40,
    draws=None,
    matched=False,
    curve=False,
    seed=None,
):
    """One allocated section. Counts outside the requested band are held fixed."""
    require(kind in {"composition", "immune", "block", "dendritic"}, "Unknown null")
    settings = plan["direction1"]
    draws = settings["permutations"] if draws is None else draws
    flags = ["immune", "t_cell"] + (["dendritic"] if kind == "dendritic" else [])
    check_table(
        cells,
        ["cell_id"],
        labels=["section", "profile_id", "support_component"],
        numeric=["distance_um", "x_um", "y_um", "depth_um", "appendage_um"],
        flags=flags,
    )
    check_table(
        profiles,
        ["profile_id"],
        labels=["section", "biopsy", "donor", "fold"],
        numeric=["area_um2", "length_um"],
    )
    require(
        (cells.distance_um >= 0).all()
        and (profiles.area_um2 >= 0).all()
        and (profiles.length_um >= 0).all(),
        "Negative physical measurement",
    )
    require(
        len(profiles)
        and all(profiles[k].nunique() == 1 for k in ("section", "donor", "biopsy", "fold")),
        "Mixed or missing section identities",
    )
    require(
        set(cells.section) <= set(profiles.section)
        and set(cells.profile_id) <= set(profiles.profile_id),
        "Cell assignment mismatch",
    )
    require(not (cells.t_cell & ~cells.immune).any(), "T cell outside immune denominator")
    if kind == "dendritic":
        require(not (cells.dendritic & ~cells.immune).any(), "Dendritic cell outside immune denominator")
    require(
        draws > 0
        and radius in [plan["allocation"]["primary_um"], *plan["allocation"]["alternative_radii_um"]],
        "Invalid radius or shuffle count",
    )
    metadata = {k: profiles[k].iloc[0] for k in ["section", "biopsy", "donor", "fold"]}
    profiles = profiles[(profiles.area_um2 > 0) & (profiles.length_um > 0)].sort_values("profile_id")
    if matched:
        profiles = profiles[profiles.background_t_mm2.notna()]
    near = cells[(cells.distance_um <= radius) & cells.profile_id.isin(profiles.profile_id)]
    if kind != "immune":
        near = near[near.immune]
    near = near.sort_values("cell_id").reset_index(drop=True)
    target = {"immune": "immune", "dendritic": "dendritic"}.get(kind, "t_cell")
    labels = near[target].to_numpy(bool)
    m = len(profiles)
    order = pd.Index(profiles.profile_id)
    owner = order.get_indexer(near.profile_id)
    obs = np.bincount(owner[labels], minlength=m)
    data = dict(
        metadata,
        profiles=m,
        target_count=int(obs.sum()),
        eligible_cells=len(near),
        missing_background_cells=int(near.inflammation.isna().sum()) if "inflammation" in near else None,
        profiles_with_zero=int((obs == 0).sum()),
        observed=None,
        null_mean=None,
        excess=None,
        included=False,
        reason=None,
    )
    if not m or not obs.sum():
        return Section(dict(data, reason="no_profiles" if not m else "no_target_cells"))
    data.update(observed=float(h20(obs)))
    if cutoffs is None:
        return Section(dict(data, reason="calibration_failed"))
    if m < cutoffs["min_profiles"] or obs.sum() < cutoffs["min_t"]:
        return Section(dict(data, reason="sparse_profiles_or_targets"))
    generator = rng(
        seed if seed is not None else plan["primary"]["seed"], data["section"], kind, radius, matched
    )
    keys = strata(near, settings["strata"], controls=kind != "immune")
    counts, diag = shuffled_counts(
        near,
        owner,
        labels,
        m,
        keys,
        draws,
        generator,
        settings["strata"]["microblock_um"] if kind == "block" else None,
    )
    data.update(diag)
    if (
        diag["movable_cells"] < settings["minimum_movable_cells"]
        or diag["movable_fraction"] < settings["minimum_movable_fraction"]
    ):
        return Section(dict(data, reason="limited_exchangeability"))
    null = h20(counts)
    data.update(
        null_mean=float(null.mean()),
        excess=data["observed"] - float(null.mean()),
        constant_null=bool(np.ptp(null) == 0),
        included=True,
    )
    # The first column is the observation. Further columns use synchronized draw indices.
    shares = np.r_[data["observed"], null]
    curves = None
    if curve:
        top = np.cumsum(np.sort(np.vstack([obs, counts]), axis=1)[:, ::-1], axis=1)
        steps = (np.arange(21) * m + 19) // 20
        curves = np.column_stack([np.zeros(len(top)), top[:, steps[1:] - 1]]) / obs.sum()
        require(np.allclose(curves[:, 4], shares), "H20 curve disagreement")
    return Section(data, shares, curves)


def aggregate(sections, plan, key):
    """Synchronized section draws, pooled inside biopsy, then donor."""
    retained = [s for s in sections if s.shares is not None]
    result = {
        "sections": [s.details for s in sections],
        "n_sections": len(retained),
        "n_excluded": len(sections) - len(retained),
        "donors": [],
        "n_donors": 0,
        "p": None,
        "status": "insufficient_support",
        "mean_excess": None,
        "curve": None,
    }
    if not retained:
        return result
    info = pd.DataFrame([s.details for s in retained])
    require(info.groupby("donor").fold.nunique().eq(1).all(), "Donor fold changed")
    by_donor = donor_hierarchy(info, [s.shares for s in retained])
    excess = {}
    for name, values in by_donor.items():
        excess[name] = float(values[0] - values[1:].mean())
        g = info.loc[info.donor == name]
        result["donors"].append(
            {
                "donor": name,
                "n_sections": len(g),
                "n_biopsies": g.biopsy.nunique(),
                "observed": float(values[0]),
                "null_mean": float(values[1:].mean()),
                "excess": excess[name],
            }
        )
    group = np.mean(list(by_donor.values()), axis=0)
    summary = donor_summary(excess, plan, key, statistic="mean", sign=False)
    null = group[1:]
    require(np.isclose(summary["estimate"], group[0] - null.mean()), "Donor weighting failed")
    result.update(
        n_donors=summary["n"],
        observed=float(group[0]),
        null_mean=float(null.mean()),
        mean_excess=summary["estimate"],
        interval=summary["interval"],
        delete_one=summary["delete_one"],
        upper_tail_ties=int(np.isclose(null, group[0], atol=1e-14, rtol=0).sum()),
        draws=len(null),
        null_quantiles=np.quantile(null, [0.025, 0.5, 0.975]).tolist(),
    )
    if summary["sufficient_donors"] and len(null) >= 999:
        result.update(status="tested", p=float(upper_tail(group[0], null)))
        if np.ptp(null) == 0:
            result.update(status="invariant_null", p=None)
    if all(s.curve is not None for s in retained):
        curves = donor_hierarchy(info, [s.curve for s in retained])
        avg = np.mean(list(curves.values()), axis=0)
        result["curve"] = {
            "profile_percent": np.arange(0, 101, 5).tolist(),
            "observed": avg[0].tolist(),
            "null_mean": avg[1:].mean(axis=0).tolist(),
            "pointwise_95": np.quantile(avg[1:], [0.025, 0.975], axis=0).tolist(),
        }
    return result
