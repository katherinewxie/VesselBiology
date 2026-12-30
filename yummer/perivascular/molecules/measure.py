"""Count individual transcripts by metric distance, retaining all-gene audit matrices."""

import cv2
import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv

from ...core import CALL_GENES, OUT, ROOT, SAMPLES, hashes, private, task
from ...tumor.domains import STEP, expand, read_masks, support
from ...tumor.measure import load_wall
from . import CONTROLS, MARKERS, PLAN, PREVIOUS, SUBSETS, SYMBOLS, TMP, projection, relative
from .analysis import arms, bands, finish, gradient, upstream


def band_map(wall):
    require(wall.dtype == bool and wall.any(), "Expected nonempty binary landmark")
    d = cv2.distanceTransform((~wall).astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return np.searchsorted(PLAN["bands_um"], d, side="left").astype("u1")


def sources(name):
    root = OUT / "tumor"
    old = readj(root / "verification.json")
    path = root / name / "measured.tsv"
    receipt = root / name / "measured.json"
    wall = OUT / name / "base/receipt.json"
    require(
        old["inputs"][f"{name}/measured.tsv"] == sha(path)
        and old["local"][f"{name}/measured.json"] == sha(receipt)
        and readj(receipt)["inputs"]["base"] == sha(wall),
        "Changed wall audit",
    )
    external = hashes(ROOT, relative([path]))
    cache = hashes(
        ROOT, relative([receipt, wall, wall.parent / "maps.npz", wall.parent / "profiles.parquet"])
    )
    old = pd.read_csv(path, sep="\t").set_index(["variant", "region"]).loc["base"]
    return old, external, cache


def binned(band, genes, size, valid=None):
    # One seventh, discarded bin for off-region or low-quality points.
    index = band.astype("i4") * size + genes
    if valid is not None:
        index[~valid] = 6 * size
    return np.bincount(index, minlength=7 * size).reshape(7, size)[:6]


def subsets(main, base, masks, tissue, unknown, wall, direct, sizes, old):
    """Each landmark is a full-section map. Only the counting domain changes by mask."""

    def mask(zone, distance=base):
        return np.where(zone, distance, 6).astype("u1")

    yield "primary", mask(main)
    yield "clean", mask(main & ~unknown & ~wall)
    for key in ("panel_b", "intersection", "inner100"):
        yield key, mask(expand(masks[key], tissue))
    y, x = np.indices(main.shape, sparse=True)
    parity = (
        (x // PLAN["discovery"]["checkerboard_um"] + y // PLAN["discovery"]["checkerboard_um"]) % 2
    ).astype(bool)
    yield "even", mask(main & ~parity)
    yield "odd", mask(main & parity)
    for key, ref in (
        ("multi", sizes >= 2),
        ("four", sizes >= 4),
        ("direct", wall & direct),
        ("clipped", wall & main),
    ):
        distances = band_map(ref)
        if key == "multi":
            require((main & (distances <= 3)).sum() == old.loc["main", "near_multi"], "Multi geometry")
        yield key, mask(main, distances)


def tile_counts(region, band, lib, pix, genes):
    """Compress the native six bands after counting at original pixel locations."""
    w = region.shape[1]
    n = (w + STEP - 1) // STEP
    inside = np.flatnonzero(region).astype("i4")

    def tile(p):
        return ((p // w) // STEP) * n + (p % w) // STEP

    ind, codes = np.unique(tile(inside), return_inverse=True)
    lookup = np.full(((region.shape[0] + STEP - 1) // STEP) * n, -1, "i4")
    lookup[ind] = np.arange(len(ind))
    group = codes * 6 + band.ravel()[inside]
    sel = lookup[tile(pix)] * 6 + band.ravel()[pix]
    require(sel.min() >= 0 and sel.max() < len(ind) * 6, "Invalid molecule tile")
    m = len(ind) * 6
    val = np.zeros((m, 2 + len(MARKERS)), "i8")
    val[:, 0] = np.bincount(group, minlength=m)
    val[:, 1] = np.bincount(group, weights=lib[inside], minlength=m)
    counts = np.bincount(sel * len(SYMBOLS) + genes, minlength=m * len(SYMBOLS)).reshape(m, len(SYMBOLS))
    val[:, 2:] = counts @ projection(SYMBOLS)
    return (ind % n) * STEP, (ind // n) * STEP, val.reshape(len(ind), 6, -1)


def main(name):
    folder = private(TMP / name)
    cv2.setNumThreads(2)
    previous, cache = upstream(name, "extract")
    old, inputs, geometry = sources(name)
    tissue = support(name)
    masks = read_masks(name)
    region = expand(masks["main"], tissue)
    ids, n, direct, unknown, frame, _ = load_wall(name, "base")
    wall = ids > 0
    sizes = np.minimum(n, 4).astype("u1")[ids]
    require(
        wall.shape == region.shape and not np.any(wall & ~tissue) and not np.any(wall & unknown),
        "Geometry",
    )
    base = band_map(wall)
    checks = {
        "area": region,
        "wall": region & wall,
        "direct": region & wall & direct,
        "multi_wall": region & (sizes >= 2),
        "four_wall": region & (sizes >= 4),
        "unknown": region & unknown,
        "near50": region & (base <= 3),
        "far100": region & (base == 5),
    }
    fixed = {col: int(z.sum()) for col, z in checks.items()}
    require(all(old.loc["main", k] == v for k, v in fixed.items()), "Area audit")
    print(name, "checked wall", fixed, flush=True)
    del ids, checks
    with np.load(folder / "points.npz") as z:
        pos, gene, flags, cp, cg = [
            z[k] for k in ("pos", "gene", "flags", "control_pos", "control_gene")
        ]
        genes = pd.Index(z["genes"])
    audit = pd.read_csv(PREVIOUS / name / "genes.tsv", sep="\t").set_index("gene").loc[genes]
    weights = projection(genes)
    tables, gradients, exposures = [], [], []
    all_counts, compact = {}, {}
    designs = subsets(region, base, masks, tissue, unknown, wall, direct, sizes, old)

    def collect(key, area, counts):
        lib = counts.sum(1)
        val = np.column_stack([area, lib, counts @ weights])
        compact[key] = val
        all_counts[key] = np.column_stack([area, lib, counts])
        gradients.append(gradient(name, key, arms(val)))
        if key in ("primary", "multi", "four", "direct", "Q30", "assigned", "nuclear"):
            tables.append(bands(name, key, val))
        if key == "primary":
            tables.append(bands(name, "fine", val, fine=True))
        if key in ("primary", "Q30", "assigned", "nuclear", "unassigned"):
            require(
                np.array_equal(counts.sum(0), audit["Q20" if key == "primary" else key]),
                "Disjoint gene counts",
            )

    for key, b in designs:
        area = np.bincount(b.ravel(), minlength=7)[:6]
        if key in ("primary", "panel_b", "intersection", "inner100"):
            row = old.loc["main" if key == "primary" else key]
            require(
                area.sum() == row.area
                and area[0] == row.wall
                and area[:4].sum() == row.near50
                and area[5] == row.far100,
                "Region audit",
            )
        zone = b.ravel()[pos]
        counts = binned(zone, gene, len(genes))
        collect(key, area, counts)
        if key == "primary":
            for design, near in [("no_wall", [1, 2]), ("ring", [2]), ("wall", [0]), ("inner", [1])]:
                gradients.append(gradient(name, design, arms(compact[key], near)))
            ctrl = binned(b.ravel()[cp], cg, len(CONTROLS))
            require(
                np.array_equal(ctrl.sum(0), [previous["controls"]["main"][k] for k in CONTROLS]),
                "Controls",
            )
            diag = np.column_stack([area, counts.sum(1), ctrl])
            tables.append(bands(name, "controls", diag, CONTROLS))
            gradients.append(gradient(name, "controls", arms(diag), CONTROLS))
            for group, flag in SUBSETS.items():
                part = binned(zone, gene, len(genes), (flags & flag) != 0)
                collect(group, area, part)
                if group == "assigned":
                    collect("unassigned", area, counts - part)
            called = genes.get_indexer(CALL_GENES)
            require((called >= 0).all(), "Unknown blood genes")
            drop = counts.copy()
            drop[:, called] = 0
            collect("exclude_calls", area, drop)
            dbg = (
                gradients[0]
                .set_index("marker")
                .loc[
                    [
                        "T_core",
                        "cytotoxic",
                        "myeloid",
                        "division",
                        "IFN",
                        "Cxcl9",
                        "Cxcl10",
                        "Igf2bp1",
                        "Ccl2",
                        "Ccr2",
                        "matrix",
                        "mural",
                    ],
                    ["near_count", "far_count", "near_per10k", "far_per10k", "fold", "fold_area"],
                ]
            )
            print(name, "first estimates\n", dbg.round(3).to_string(), flush=True)
        print(name, key, int(area.sum()), int(counts.sum()), flush=True)
    require(
        np.array_equal(all_counts["primary"], all_counts["even"] + all_counts["odd"]), "Checkerboard"
    )
    for key, val in compact.items():
        for i, row in enumerate(val):
            exposures.append(
                {"sample": name, "design": key, "band_index": i, "area_um2": row[0], "genic": row[1]}
            )
    np.savez_compressed(folder / "panel.npz", genes=genes.to_numpy(dtype="U"), **all_counts)
    lib = np.bincount(pos, minlength=region.size)
    require(lib.max() <= 65535, "Packed library overflow")
    lib = lib.astype("u2")
    sub = pd.Index(SYMBOLS).get_indexer(genes).astype("i2")[gene]
    select = (sub >= 0) & region.ravel()[pos]
    pix, chosen = pos[select], sub[select]
    np.savez(folder / "native.npz", base=base, lib=lib, pix=pix, gene=chosen, main=region)
    x, y, tiles = tile_counts(region, base, lib, pix, chosen)
    require(np.array_equal(tiles.sum(0), compact["primary"]), "Pixel and native tile sums")
    np.savez_compressed(folder / "tiles.npz", x=x, y=y, counts=tiles)
    tsv(pd.concat(tables, ignore_index=True), folder / "bands.tsv")
    tsv(pd.concat(gradients, ignore_index=True), folder / "gradients.tsv")
    tsv(pd.DataFrame(exposures), folder / "exposures.tsv")
    finish(
        name,
        "measure",
        ["panel.npz", "native.npz", "tiles.npz", "bands.tsv", "gradients.tsv", "exposures.tsv"],
        {**cache, **geometry},
        inputs,
        [ROOT / "yummer/tumor/measure.py"],
        area_check=fixed,
        profiles=len(frame),
        tiles=len(x),
        main_Q20=int(compact["primary"][:, 1].sum()),
        markers=len(MARKERS),
        genes_replayed=len(genes) * 5,
    )
    print(name, "native pixels equal tile totals for all six bands", len(x), flush=True)


if __name__ == "__main__":
    main(SAMPLES[task()])
