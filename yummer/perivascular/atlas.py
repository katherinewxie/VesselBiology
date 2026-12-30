"""Aggregate only display pixels and 100 µm counts for the private browser report."""

import base64

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from arborst.common import require, tsv, writej

from ..tumor.domains import expand, read_masks, support
from ..tumor.measure import load_wall
from .base import HERE, RESPONSE, RESULTS, WORK, bands, fields, prior, sample, save
from .data import load
from .geometry import preview, tiles

CODE = ["inside", "mural", "Aplnr", "CXCL", "Angpt2"]


def runs(a):
    # Upper three bits encode a distance class. Remaining five encode 1 to 32 copies.
    values = a.ravel()
    require(a.dtype == np.uint8 and a.max() <= 7, "Not 3-bit data")
    start = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    sizes = np.diff(np.r_[start, len(values)])
    n = (sizes + 31) // 32
    result = np.repeat(32 * values[start], n) + 31
    result[n.cumsum() - 1] -= ((32 - sizes % 32) % 32).astype(np.uint8)
    require(np.array_equal(np.repeat(result // 32, 1 + result % 32), values), "Run overlap")
    return base64.b64encode(result.tobytes()).decode("ascii")


def encoded_labels(base, f, region, display):
    # With more than one profile per 4 µm pixel show the largest by source count.
    m = len(f) + 1
    ix = np.arange(m, dtype="i4")
    rank = np.r_[0, f.n_cells.to_numpy()].astype("i4") * m + ix
    ids = tiles(rank[base] * region).max(axis=(1, 3)) % m
    code = np.zeros(m, np.uint8)
    for j, k in enumerate(CODE):
        code[1:] |= ((f[k].to_numpy() > 0) & f.inside.to_numpy() & (f.n_cells.to_numpy() >= 2)).astype(
            "u1"
        ) << j
    chosen = ids[display == 7]
    require(
        (chosen > 0).all() and (f.n_cells.to_numpy()[chosen - 1] >= 2).all(), "Multicell map mismatch"
    )
    marks = code[chosen]
    return base64.b64encode(marks.tobytes()).decode("ascii"), [
        int(((marks >> k) & 1).sum()) for k in range(len(CODE))
    ]


def field_table(a, f, region, base, dist):
    c = a.c
    y, x = np.nonzero(region)
    idx = fields(x, y, 100)
    loc, sid = np.unique(idx, return_inverse=True)
    sid = sid.reshape(-1)
    b = bands(dist[region])
    tab = pd.DataFrame(
        {
            "field": loc,
            "area": np.bincount(sid),
            "near_area": np.bincount(sid[b == 0], minlength=len(loc)),
            "outer_area": np.bincount(sid[b == 2], minlength=len(loc)),
            "wall": np.bincount(sid[base[region] > 0], minlength=len(loc)),
        }
    )
    use = c.region.to_numpy()
    key = pd.Index(loc)
    g = a.groups()
    cells = key.get_indexer(fields(c.x_um[use], c.y_um[use], 100))
    anchors = key.get_indexer(fields(f.anchor_x_um[f.inside], f.anchor_y_um[f.inside], 100))
    require(min(cells.min(), anchors.min()) >= 0, "Missing tile")
    near = a.d["base"] <= 25
    outer = (a.d["base"] > 50) & (a.d["base"] <= 100)
    tumor = g["tumor"]
    cycle = a.pos["division"] & tumor
    stress = a.reads["glycolysis_hypoxia"] * tumor
    d = tumor * c.depth.to_numpy()
    values = {
        "segment": g["all"],
        "tumor": tumor,
        "cycle": cycle,
        "near_n": tumor & near,
        "near_y": cycle & near,
        "outer_n": tumor & outer,
        "outer_y": cycle & outer,
        "stress": stress,
        "yield_tumor": d,
        "blood": c.source.to_numpy(),
        "T": g["has_T"],
        "CD8": g["CD8_T"],
        "myeloid": g["myeloid"],
        "CCR2": g["CCR2_M"],
        "joint": g["IFN_cycle"],
    }
    for k, v in values.items():
        tab[k] = np.bincount(cells, weights=v[use], minlength=len(loc)).astype("i8")
    tab["profiles"] = np.bincount(anchors, minlength=len(loc))
    multi = f.n_cells[f.inside].to_numpy() >= 2
    tab["multi"] = np.bincount(anchors[multi], minlength=len(loc))
    for mark in CODE[1:]:
        tab[mark] = np.bincount(
            anchors[multi & (f.loc[f.inside, mark].to_numpy() > 0)], minlength=len(loc)
        )
    require(
        np.all(tab.area <= 10000) and (tab.near_area + tab.outer_area <= tab.area).all(), "Area tally"
    )
    return tab


def validate(tab, name):
    folder = RESULTS / name
    main = (
        pd.read_csv(folder / "areas.tsv", sep="\t")
        .query("variant=='base' and region=='main'")
        .set_index("band")
    )
    require(
        tab.area.sum() == main.area_um2.sum()
        and tab.near_area.sum() == main.loc["near", "area_um2"]
        and tab.outer_area.sum() == main.loc["outer", "area_um2"],
        "Distance bins",
    )
    other = pd.read_csv(RESPONSE / name / "atlas.tsv", sep="\t")
    other["field"] = (other.row // 2) * 1000 + other.col // 2
    other = other.groupby("field").sum().reindex(tab.field)
    for k, v in {
        "area": "region",
        "tumor": "tumor",
        "cycle": "division_positive",
        "T": "T",
        "CCR2": "CCR2",
        "stress": "glycolysis_hypoxia",
        "yield_tumor": "tumor_genic",
    }.items():
        require(np.array_equal(tab[k], other[v]), "RNA map conflict " + k)
    old = (
        pd.read_csv(folder / "profile_summary.tsv", sep="\t")
        .query("size=='multi' and marker=='all'")
        .iloc[0]
    )
    require(
        tab.multi.sum() == old.profiles and all(tab[k].sum() == old[k + "_present"] for k in CODE[1:]),
        "Profile totals",
    )
    ledger = pd.read_csv(folder / "ledger.tsv", sep="\t").groupby("band").sum()
    for b in ("near", "outer"):
        require(
            tab[b + "_n"].sum() == ledger.loc[b, "tumor"]
            and tab[b + "_y"].sum() == ledger.loc[b, "tumor_division_positive"],
            "Division numerator or denominator",
        )


def run(name):
    a = load(name)
    j = prior("junction", name)
    m = prior("measure", name)
    base, sizes, _, _, _, _ = load_wall(name, "base")
    tissue = support(name)
    region = expand(read_masks(name)["main"], tissue)
    dist = ndi.distance_transform_edt(base == 0)
    p = WORK / name / "profile_states.parquet"
    f = pd.read_parquet(p)
    raster = WORK / name / "native.npz"
    with np.load(raster) as z:
        display = z["display"]
    require(np.array_equal(display, preview(tissue, region, base, sizes, dist)), "Distance picture")
    mask, counts = encoded_labels(base, f, region, display)
    tab = field_table(a, f, region, base, dist)
    validate(tab, name)
    im = {
        "pitch": 4,
        "height": display.shape[0],
        "width": display.shape[1],
        "rle": runs(display),
        "bits": CODE,
        "counts": counts,
        "hist": np.bincount(display.ravel(), minlength=8).tolist(),
        "states": mask,
    }
    vis = RESULTS / name / "pixels.json"
    output = RESULTS / name / "tiles.tsv"
    writej(vis, im)
    tsv(tab, output)
    print(name, len(tab), vis.stat().st_size, im["hist"], counts, tab.sum().to_dict())
    save(
        "atlas",
        [vis, output],
        [
            *a.sources,
            HERE / "geometry.py",
            j,
            m,
            RESPONSE / name / "atlas.tsv",
            RESULTS / name / "profile_summary.tsv",
        ],
        name,
        [*a.cache, raster, p],
    )


if __name__ == "__main__":
    run(sample())
