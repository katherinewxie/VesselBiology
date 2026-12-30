"""Distinguish proximity to isolated profiles from a change in the remote denominator."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from arborst.common import require

from ..core import OUT, SAMPLES
from ..perivascular.base import load_dist
from ..tumor.measure import load_wall
from .base import DRAW, HERE, SEED, before, div, finish, get_spatial, loadtab, tab
from .nearness import design, match
from .spatial import blocks, group_reduce, programs

KEYS = ["Rhoj", "Cdc42", "Efnb2", "Cdc42ep4", "Ccl2", "division", "glycolysis_hypoxia", "IFN", "Mki67"]


def compare(side, rule, near, far, c, values, field, mode="Q20", bootstrap=True):
    a, w, s = match(near, far, field, "local depth area")
    use = near[a]
    lib = c[mode].to_numpy()
    den = np.column_stack([lib[a], values[a]]) * w[:, None]
    ids, arm = group_reduce(blocks(c)[a], np.hstack([den * use[:, None], den * (~use)[:, None]]))
    n = len(ids)
    samples = [np.ones((1, n)), np.ones((n, n)) - np.eye(n)]
    if bootstrap:
        samples.append(np.random.default_rng(SEED + ord(side)).multinomial(n, np.full(n, 1 / n), DRAW))
    d = (np.vstack(samples) @ arm).reshape(-1, 2, 1 + len(KEYS))
    rate = div(d[:, :, 1:], d[:, :, :1], 1e4)
    effect = rate[:, 0] - rate[:, 1]
    fold = div(rate[:, 0], rate[:, 1])
    records = []
    for j, k in enumerate(KEYS):
        item = {
            "side": side,
            "rule": rule,
            "mode": mode,
            "gene": k,
            "n_near": near.sum(),
            "n_far": far.sum(),
            "used_near": use.sum(),
            "used_far": (~use).sum(),
            "strata": s,
            "blocks": n,
            "near": rate[0, 0, j],
            "far": rate[0, 1, j],
            "delta": effect[0, j],
            "ratio": fold[0, j],
            "omit_min": effect[1 : n + 1, j].min(),
            "omit_max": effect[1 : n + 1, j].max(),
        }
        if bootstrap:
            item["low"], item["high"] = np.quantile(effect[1 + n :, j], [0.025, 0.975])
            if np.isfinite(fold[1 + n :, j]).all():
                item["fold_low"], item["fold_high"] = np.quantile(fold[1 + n :, j], [0.025, 0.975])
        records.append(item)
    return records


def subset(c, sizes, d):
    wall = c.wall_um.to_numpy()
    multi = c.multi_um.to_numpy()
    near = wall <= 25
    far = (wall > 50) & (wall <= 100)
    close = multi <= 25
    outer = (multi > 50) & (multi <= 100)
    single = sizes[d["id"]] == 1
    require(
        (wall <= multi + 1e-5).all() and not np.any((~single) & (np.abs(wall - multi) > 1e-6)),
        "Wrong nearest label",
    )
    yield "all", near, far
    yield "one", near & single, far
    yield "one_only", near & ~close, far
    yield "two_plus", near & ~single, far
    yield "two_any", close, far
    yield "two_unrestricted", close, outer
    yield "two_clear", close, outer & far
    yield "two_four", d["four"] <= 25, far
    yield "raw", d["direct"] <= 25, far
    yield "between", near & ~close, close
    yield "outside_multi", near & (multi > 50), far & (multi > 50)


def shifts(side, main, c, field, values, base):
    # Negative geography controls. Interpolate nothing and discard off-mask
    # positions. Compare both distances on the same tissue support for each slide.
    y, x = c.y_um.to_numpy(int), c.x_um.to_numpy(int)
    dist = distance_transform_edt(base == 0)
    require(np.allclose(dist[y, x], c.wall_um), "Distance check")
    # A 100 um local occupancy mask limits shifts to tumor-rich areas.
    xx = x // 100
    yy = y // 100
    allowed = np.zeros((yy.max() + 1, xx.max() + 1), bool)
    allowed[yy[main], xx[main]] = True
    h, w = dist.shape
    rows = []
    for length in [100, 200, 400]:
        for i, t in enumerate(np.arange(8) * np.pi / 4):
            dx = round(length * np.cos(t))
            dy = round(length * np.sin(t))
            a, b = x + dx, y + dy
            ok = (
                main
                & (a >= 0)
                & (a < w)
                & (b >= 0)
                & (b < h)
                & (a // 100 < allowed.shape[1])
                & (b // 100 < allowed.shape[0])
            )
            idx = np.flatnonzero(ok)
            ok[idx] = allowed[b[idx] // 100, a[idx] // 100]
            dd = np.full(len(y), np.inf)
            dd[ok] = dist[b[ok], a[ok]]
            for label, d in [("shifted", dd), ("reference", c.wall_um.to_numpy())]:
                for row in compare(
                    side,
                    label,
                    ok & (d <= 25),
                    ok & (d > 50) & (d <= 100),
                    c,
                    values,
                    field,
                    bootstrap=False,
                ):
                    rows.append(row | {"dx": dx, "dy": dy, "length": length, "direction": i})
    return rows


def main():
    deps = [before("nearness")]
    rows = []
    checks = []
    null = []
    for name, side in zip(SAMPLES, "SR", strict=True):
        deps.append(before("native_" + side, True))
        c, g, z = get_spatial(side)
        d, p = load_dist(name, c)
        base, sizes, _, _, _, _ = load_wall(name, "base")
        deps.extend([p, OUT / name / "base/receipt.json"])
        sel, field, _ = design(c, g, z)
        for mode in ["Q20", "nuclear", "interior"]:
            keys, y, _ = programs(z, g, mode)
            panel = y[:, keys.get_indexer(KEYS)]
            for label, a, b in subset(c, sizes, d):
                rows.extend(compare(side, label, sel & a, sel & b, c, panel, field, mode))
            if mode != "Q20":
                continue
            for k in [25, 50]:
                for tag, mask in [
                    ("near", c.wall_um <= 25),
                    ("far_multi", (c.multi_um > 50) & (c.multi_um <= 100)),
                ]:
                    q = sel & mask.to_numpy()
                    r = q & (c.wall_um.to_numpy() <= k) & (sizes[d["id"]] == 1)
                    checks.append(
                        {
                            "side": side,
                            "group": tag,
                            "within": k,
                            "cells": q.sum(),
                            "single": r.sum(),
                            "pct": 100 * r.sum() / q.sum(),
                        }
                    )
            null.extend(shifts(side, sel, c, field, panel, base))
        del base
    a = pd.DataFrame(rows)
    ref = loadtab("near_sections")
    for original, new in [("main", "all"), ("multi", "two_unrestricted")]:
        tests = ref[ref.rule.eq(original) & ref.gene.isin(KEYS)]
        current = a[a.rule.eq(new) & a["mode"].eq("Q20")]
        keys = ["gene", "side"]
        require(
            np.allclose(
                tests.sort_values(keys)[["near", "far"]], current.sort_values(keys)[["near", "far"]]
            ),
            "Rate replay",
        )
    r = a.query("gene=='Rhoj' & mode=='Q20'")
    print(
        r[
            [
                "side",
                "rule",
                "n_near",
                "n_far",
                "used_near",
                "used_far",
                "near",
                "far",
                "delta",
                "low",
                "high",
                "ratio",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(pd.DataFrame(checks))
    print(
        pd.DataFrame(null)
        .query("gene=='Rhoj'")
        .groupby(["side", "rule"])
        .ratio.agg(["min", "median", "max"])
    )
    finish(
        "profiles",
        [tab("profile_contrasts", a), tab("profile_mix", checks), tab("profile_shifts", null)],
        [Path(__file__), HERE / "nearness.py", HERE / "spatial.py", *deps],
        timing="Exploratory after observing muted relative differences when distance uses only multicell profiles.",
    )


if __name__ == "__main__":
    main()
