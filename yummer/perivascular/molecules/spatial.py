"""Spatial omissions, whole-block resampling, and common radial composition."""

import numpy as np
import pandas as pd

from arborst.common import require, tsv

from ...core import SAMPLES, private
from . import HERE, PLAN, TMP
from .analysis import divide, finish, fold, rate, upstream
from .local import LOC, aggregate, blocks, origins, support, tile_arms

SP = PLAN["spatial"]
WIDTH = 800


def radial_standard(names, shells, labels):
    rows = []
    for band, keep in [("near", slice(0, 26)), ("far", slice(51, 101))]:
        sides = [v[keep] for v in shells]
        for endpoint, index, scale in (("per10k", 1, 1e4), ("mm2", 0, 1e6)):
            denominator = np.stack([v[:, index] for v in sides])
            require(np.all(denominator > 0), "Shell without common support")
            w = 2 / (1 / denominator).sum(0)
            w /= w.sum()
            for name, val in zip(names, sides, strict=True):
                pooled = val[:, 2:].sum(0) / val[:, index].sum() * scale
                mix = w @ (val[:, 2:] / val[:, index, None]) * scale
                rows.append(
                    pd.DataFrame(
                        {
                            "sample": name,
                            "marker": labels,
                            "band": band,
                            "normalization": endpoint,
                            "pooled": pooled,
                            "standardized": mix,
                        }
                    )
                )
    return pd.concat(rows, ignore_index=True)


def omissions(name, x, y, values, labels):
    """Omit each contributing block at all four offsets and summarize the range per size."""
    total = values.sum(0)
    rows = []
    for width in SP["blocks_um"]:
        subset = []
        for ox, oy in origins(width):
            grouped = aggregate(values, blocks(x, y, width, ox, oy))
            subset.append(grouped[grouped[:, :, 0].sum(1) > 0])
        omitted = np.concatenate(subset)
        table = {
            "sample": name,
            "marker": labels,
            "block_um": width,
            "origins": len(subset),
            "omissions": len(omitted),
            "blocks_min": min(map(len, subset)),
            "blocks_max": max(map(len, subset)),
        }
        for key, metric in zip(["fold", "fold_area"], rate(total - omitted), strict=True):
            arr = fold(metric)
            table[key + "_valid"] = np.isfinite(arr).sum(0)
            table[key + "_min"] = np.nanmin(arr, axis=0)
            table[key + "_max"] = np.nanmax(arr, axis=0)
        rows.append(pd.DataFrame(table))
    return pd.concat(rows, ignore_index=True)


def sufficient(obs, weights=None):
    """Pack separate numerators and denominators for genic and area rates per unit."""
    units = np.stack(
        [obs[:, :, [1, *range(2, obs.shape[-1])]], obs[:, :, [0, *range(2, obs.shape[-1])]]], axis=1
    ).astype("f8")
    if weights is not None:
        require((units[:, :, :, 0] > 0).all(), "Undefined local rate")
        units = units / units[:, :, :, :1] * weights[:, None, None, None]
    return units


def weighted_blocks(x, y, nearfar, mode, pair):
    ids = blocks(x, y, WIDTH)
    if mode == "matched":
        a, b = pair.T
        require(np.all(ids[a] == ids[b]), "Pair crosses resampling unit")
        obs = np.stack([nearfar[a, 0], nearfar[b, 1]], axis=1)
        by = ids[a]
        w = np.ones(len(a))
    elif mode == "field200":
        local = blocks(x, y, LOC["primary_um"])
        val = aggregate(nearfar, local)
        ok = support(val, LOC["min_area_um2"], LOC["min_genic"]).all(1)
        obs = val[ok]
        _, first = np.unique(local, return_index=True)
        require(np.array_equal(ids, ids[first][local]), "Field crosses unit")
        by = ids[first][ok]
        w = 2 / (1 / obs[:, :, 0]).sum(1)
    else:
        obs, by, w = nearfar, ids, None
    stats = sufficient(obs, w)
    result = np.zeros((by.max() + 1, *stats.shape[1:]), "f8")
    np.add.at(result, by, stats)
    return result[result[:, :, :, 0].sum((1, 2)) > 0]


def effect(terms):
    """Within-section near/far ratios and near-minus-far differences."""
    scaled = divide(terms[..., 1:], terms[..., :1]) * np.array([1e4, 1e6])[:, None, None]
    ratio = fold(scaled)
    diff = scaled[..., 0, :] - scaled[..., 1, :]
    return np.concatenate([ratio, diff], axis=-2)


def summarize(label, key, n, point, bootstrap, markers):
    tab = {"sample": label, "design": key, "marker": markers, "blocks": n, "draws": len(bootstrap)}
    for col, center, draw in zip(
        ["fold", "fold_area", "delta_per10k", "delta_mm2"],
        point,
        np.moveaxis(bootstrap, 1, 0),
        strict=True,
    ):
        tab[col] = center
        tab[col + "_finite"] = np.isfinite(draw).sum(0)
        tab[col + "_lo"], tab[col + "_hi"] = np.nanquantile(draw, [0.025, 0.975], axis=0)
    return pd.DataFrame(tab)


def contrast(s, r):
    """The first two endpoints are ratios, last two are differences of differences."""
    return np.concatenate([divide(r[..., :2, :], s[..., :2, :]), r[..., 2:, :] - s[..., 2:, :]], axis=-2)


def generate(name, idx, folder):
    _, meas = upstream(name, "followup", ["extended.npz"])
    _, matched = upstream(name, "local", ["pairs.npz"])
    with np.load(folder / "extended.npz") as z:
        labels, x, y, tiles, shells = (z[k] for k in ["labels", "x", "y", "tiles", "shells"])
    with np.load(folder / "pairs.npz") as z:
        pair = z["matched"]
    main = tile_arms(tiles)
    omit = omissions(name, x, y, main, labels)
    data, results = {}, []
    for model, key in enumerate(["primary", "ring", "field200", "matched"]):
        values = tile_arms(tiles, ring=True) if key == "ring" else main
        grouped = weighted_blocks(x, y, values, key, pair)
        n = len(grouped)
        counts = np.random.default_rng([SP["seed"], idx, model]).multinomial(
            n, np.full(n, 1 / n), size=SP["draws"]
        )
        point = effect(grouped.sum(0))
        resampled = effect((counts @ grouped.reshape(n, -1)).reshape(len(counts), *grouped.shape[1:]))
        results.append(summarize(name, key, n, point, resampled, labels))
        data[key] = (point, resampled)
    return omit, results, data, shells, labels, {**meas, **matched}


def main():
    folder = private(TMP / "pair")
    s, r = [generate(name, i, TMP / name) for i, name in enumerate(SAMPLES)]
    require(np.array_equal(s[4], r[4]), "Section mismatch")
    tab = radial_standard(SAMPLES, [s[3], r[3]], s[4])
    rows = s[1] + r[1]
    for key in s[2]:
        point, boot = [contrast(a, b) for a, b in zip(s[2][key], r[2][key], strict=True)]
        rows.append(summarize("R_over_S", key, None, point, boot, s[4]))
    uncertainty = pd.concat(rows, ignore_index=True)
    tsv(uncertainty, folder / "uncertainty.tsv")
    tsv(pd.concat([s[0], r[0]], ignore_index=True), folder / "omissions.tsv")
    tsv(tab, folder / "distance_mix.tsv")
    finish(
        "pair",
        "spatial",
        ["uncertainty.tsv", "omissions.tsv", "distance_mix.tsv"],
        {**s[5], **r[5]},
        extra_code=[HERE / "local.py"],
        draws=SP["draws"],
        width_um=WIDTH,
        seed=SP["seed"],
    )
    focus = [
        "Ccl3",
        "Ccl2",
        "Igfbp3",
        "Igf2bp1",
        "Cxcl9",
        "Cxcl10",
        "division",
        "IFN",
        "glycolysis_hypoxia",
        "mural",
        "T_core",
    ]
    print(
        uncertainty[
            (uncertainty["sample"] == "R_over_S")
            & uncertainty.marker.isin(focus)
            & uncertainty.design.isin(["primary", "matched"])
        ][
            [
                "marker",
                "design",
                "fold",
                "fold_lo",
                "fold_hi",
                "delta_per10k",
                "delta_per10k_lo",
                "delta_per10k_hi",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
