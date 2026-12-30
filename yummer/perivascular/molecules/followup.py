"""Post-screen checks of the two arms, exact distance mix and RNA composition."""

import cv2
import numpy as np
import pandas as pd

from arborst.common import readj, require, tsv

from ...core import OUT, SAMPLES, private, task
from ...tumor.domains import STEP
from . import HERE, MARKERS, MODULES, TMP, WALL_GENES
from .analysis import arms, bands, divide, finish, gradient, upstream
from .local import LOC, blocks, common, pairs, support, tile_arms

FOLLOW = readj(HERE / "followup.json")
CODE = [HERE / "local.py", HERE / "followup.json"]


def extras():
    _, cache = upstream("pair", "screen")
    table = pd.read_csv(TMP / "pair/screen.tsv", sep="\t")
    ranked = table.loc[table.consistent].sort_values("rank")
    hits = list(
        dict.fromkeys(
            [
                *ranked.head(FOLLOW["top"]).gene,
                *ranked.loc[ranked.primary > 1].head(FOLLOW["increasing"]).gene,
            ]
        )
    )
    extra = sorted((set(hits) | {g for key in FOLLOW["drivers"] for g in MODULES[key]}) - set(MARKERS))
    require(not set(extra) & WALL_GENES, "Post hoc panel overlaps landmark definition")
    return extra, hits, cache


def subset_points(folder, region, labels):
    symbols = sorted({g for group in labels.values() for g in group})
    with np.load(folder / "points.npz") as z:
        lookup = pd.Index(symbols).get_indexer(z["genes"]).astype("i2")
        gene = lookup[z["gene"]]
        pix = z["pos"]
    keep = (gene >= 0) & region.ravel()[pix]
    weights = np.zeros((len(symbols), len(labels)), "i8")
    for i, genes in enumerate(labels.values()):
        weights[[symbols.index(g) for g in genes], i] = 1
    return pix[keep], gene[keep], weights


def tally(code, size, region, lib, pix, gene, weights):
    """Count each endpoint directly. The extra code at size lies outside the design."""
    bins = code[region]
    area = np.bincount(bins, minlength=size + 1)[:size]
    depth = np.bincount(bins, weights=lib[region.ravel()], minlength=size + 1)[:size].astype("i8")
    key = code.ravel()[pix].astype("i4") * len(weights) + gene
    counts = np.bincount(key, minlength=(size + 1) * len(weights)).reshape(size + 1, -1)[:size]
    return np.column_stack([area, depth, counts @ weights])


def finer(region, base, lib, pix, gene, weights, unknown):
    """1 µm shells including a separate footprint and a common >100 µm tail."""
    d = cv2.distanceTransform((base != 0).astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    shell = np.minimum(101, np.ceil(d)).astype("u1")
    require(np.array_equal(base, np.searchsorted([0, 10, 25, 50, 100], shell)), "Shell assignment")
    uncertain = cv2.distanceTransform((~unknown).astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    native = tally(shell, 102, region, lib, pix, gene, weights)
    variants = {
        f"uncertain{r}": tally(np.where(uncertain <= r, 6, base), 6, region, lib, pix, gene, weights)
        for r in (10, 25)
    }
    return native, variants


def spatial_tiles(x, y, region, base, pix, gene, weights):
    """Recount selected genes directly on the existing 25 µm grid."""
    width = region.shape[1]
    ids = np.full(tuple((n + STEP - 1) // STEP for n in region.shape), -1, "i4")
    ids[y // STEP, x // STEP] = np.arange(len(x))
    tile = ids[(pix // width) // STEP, (pix % width) // STEP]
    require((tile >= 0).all(), "Unmapped tile")
    values = np.zeros((len(x) * 6, len(weights)), "i4")
    np.add.at(values, (tile * 6 + base.ravel()[pix], gene), 1)
    return (values @ weights).reshape(len(x), 6, -1)


def targets(name, labels, extra, x, y, tiles, variants, standard_pairs):
    eidx = [0, 1, *[labels.index(g) + 2 for g in extra]]
    full = tiles.sum(0)[:, eidx]
    stratified = [bands(name, "primary", full, extra), bands(name, "fine", full, extra, fine=True)]
    estimates = [
        gradient(name, "primary", arms(full), extra),
        gradient(name, "ring", arms(full, [2]), extra),
        gradient(name, "wall", arms(full, [0]), extra),
    ]
    for ring in [False, True]:
        key = "_ring" if ring else ""
        obs = tile_arms(tiles, ring)
        local, weights = common(obs, blocks(x, y, LOC["primary_um"]))
        a, b = standard_pairs["matched" + key].T
        selected = np.stack([obs[a, 0], obs[b, 1]], axis=1)
        estimates.append(gradient(name, "field200" + key, local[:, :, eidx], extra, weights))
        estimates.append(gradient(name, "matched" + key, selected[:, :, eidx], extra, np.ones(len(a))))
    for key, data in variants.items():
        estimates.append(gradient(name, key, arms(data), labels))
    return pd.concat(stratified, ignore_index=True), pd.concat(estimates, ignore_index=True)


def contextual(name, labels, x, y, tiles, standard):
    obs = tile_arms(tiles)
    valid = support(obs, LOC["min_tile_area_um2"], LOC["min_tile_genic"])
    caliper, z = {}, {}
    outcomes = FOLLOW["conditional_markers"]
    select = [0, 1, *[labels.index(g) + 2 for g in outcomes]]
    for key in FOLLOW["programs"]:
        endpoint = labels.index(key) + 2
        raw = np.sqrt(divide(obs[:, :, endpoint], obs[:, :, 1]) * 1e4)
        caliper[key] = float(np.std(raw[valid]) * FOLLOW["conditional_caliper_sd"])
        z[key] = raw / caliper[key]
        included = set(MODULES[key])
        require(not any(set(MARKERS.get(g, [g])) & included for g in outcomes), "Matched on outcome")
    results = []
    selected = {}
    for group in [[], *[[k] for k in z], list(z)]:
        design = "matched" + "".join("_" + k for k in group)
        pair, subset, ids, _ = pairs(x, y, obs, context=[z[k] for k in group])
        if not group:
            require(np.array_equal(pair, standard), "Pairing replay")
        selected[design] = pair
        df = gradient(name, design, subset[:, :, select], outcomes, np.ones(len(pair)))
        df["pairs"] = len(pair)
        df["blocks"] = len(np.unique(ids))
        a, b = pair.T
        for key in z:
            gap = np.abs(z[key][a, 0] - z[key][b, 1]) * FOLLOW["conditional_caliper_sd"]
            df[key + "_mean_abs_sd"] = gap.mean()
            df[key + "_max_abs_sd"] = gap.max()
            if key in group:
                require(gap.max() <= FOLLOW["conditional_caliper_sd"] + 1e-9, "Caliper violation")
        results.append(df)
    return pd.concat(results, ignore_index=True), selected, caliper


def main(name):
    cv2.setNumThreads(2)
    folder = private(TMP / name)
    _, source = upstream(name, "extract")
    _, measurement = upstream(name, "measure", ["tiles.npz", "native.npz", "panel.npz"])
    _, local = upstream(name, "local", ["pairs.npz"])
    extra, top, screen = extras()
    panel = {**MARKERS, **{g: [g] for g in extra}}
    labels = list(panel)
    with np.load(folder / "native.npz") as z:
        region, lib, base = (z[k] for k in ["main", "lib", "base"])
    with np.load(folder / "tiles.npz") as z:
        x, y, prior = (z[k] for k in ["x", "y", "counts"])
    with np.load(OUT / name / "base/maps.npz") as z:
        unknown = z["unknown"]
    with np.load(folder / "pairs.npz") as z:
        standard = {k: z[k] for k in z.files}
    pix, gene, weights = subset_points(folder, region, panel)
    counts = spatial_tiles(x, y, region, base, pix, gene, weights)
    tiles = np.concatenate([prior[:, :, :2], counts], axis=2)
    require(np.array_equal(tiles[:, :, : prior.shape[-1]], prior), "Tile ledger mismatch")
    with np.load(folder / "panel.npz") as z:
        extra_rows = z["primary"][:, pd.Index(z["genes"]).get_indexer(extra) + 2]
    require(np.array_equal(tiles[:, :, prior.shape[-1] :].sum(0), extra_rows), "Panel count mismatch")
    shells, variants = finer(region, base, lib, pix, gene, weights, unknown)
    groups = np.stack([v.sum(0) for v in np.split(shells, [1, 11, 26, 51, 101])])
    require(np.array_equal(groups, tiles.sum(0)), "Sub-band sums")
    fine, local_frame = targets(name, labels, extra, x, y, tiles, variants, standard)
    context, joined, caliper = contextual(name, labels, x, y, tiles, standard["matched"])
    np.savez_compressed(
        folder / "extended.npz", labels=labels, x=x, y=y, tiles=tiles, shells=shells, **variants
    )
    np.savez_compressed(folder / "context_pairs.npz", **joined)
    tsv(fine, folder / "posthoc_bands.tsv")
    tsv(local_frame, folder / "posthoc_gradients.tsv")
    tsv(context, folder / "context.tsv")
    finish(
        name,
        "followup",
        [
            "extended.npz",
            "context_pairs.npz",
            "posthoc_bands.tsv",
            "posthoc_gradients.tsv",
            "context.tsv",
        ],
        {**source, **measurement, **local, **screen},
        extra_code=CODE,
        top=top,
        extra=extra,
        caliper=caliper,
        pairs={k: len(v) for k, v in joined.items()},
    )
    print(
        name,
        local_frame[local_frame.marker.isin(top)]
        .pivot(index="marker", columns="design", values="fold")
        .round(3)
        .to_string(),
        context.pivot(index="marker", columns="design", values="fold").round(3).to_string(),
        sep="\n",
    )


if __name__ == "__main__":
    main(SAMPLES[task()])
