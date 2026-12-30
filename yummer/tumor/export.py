"""Check local pixel polygons and encode registered 25 µm tiles for offline display."""

import hashlib
import itertools
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from arborst.common import readj, require, sha, tsv, writej

from ..core import OUT, task
from ..outline import trace
from .domains import STEP, expand, read_masks, scores, support
from .matrices import MAIN, O, T
from .spatial import units


def scan(poly, expected):
    """Independent scan-line fill for axis-aligned polygons, including holes."""
    coords = poly["coordinates"]
    rings = [coords] if poly["type"] == "Polygon" else coords
    readback = np.zeros((expected.shape[0], expected.shape[1] + 1), dtype=np.uint8)
    for part in rings:
        for ring in part:
            require(ring[0] == ring[-1], "Unclosed file boundary")
            for (ax, ay), (bx, by) in itertools.pairwise(ring):
                require(
                    (ax == bx or ay == by) and all(float(k).is_integer() for k in [ax, ay, bx, by]),
                    "Pixel outline changed",
                )
                if ax == bx:
                    readback[int(min(ay, by)) : int(max(ay, by)), int(ax)] ^= 1
    # Prefix parity returns each pixel interval along the row.
    np.bitwise_xor.accumulate(readback, axis=1, out=readback)
    require(
        not readback[:, -1].any() and np.array_equal(readback[:, :-1], expected),
        "Polygon footprint mismatch",
    )


def dump(name):
    tissue = support(name)
    region = read_masks(name)
    folder = O / name
    main = expand(region["main"], tissue)
    info = readj(O / "boundary.json")
    poly = trace(main, 0, 0)
    labels = pd.read_csv(folder / "profile_membership.tsv", sep="\t")
    obj = {
        "type": "FeatureCollection",
        "name": name,
        "coordinates_note": "Xenium image µm, +x right, +y down. Local pixel boundaries. No geographic CRS.",
        "features": [
            {
                "type": "Feature",
                "geometry": shapely.geometry.mapping(poly),
                "properties": {
                    "sample": name,
                    "area_um2": int(main.sum()),
                    "label": "RNA-defined tumor-rich territory",
                    "step_um": STEP,
                    "threshold_per_10000": info["thresholds"]["disk"],
                },
            }
        ],
    }
    path = folder / "territory.geojson"
    path.write_text(json.dumps(obj, separators=(",", ":")) + "\n")
    feature = readj(path)["features"][0]
    shape = shapely.geometry.shape(feature["geometry"])
    require(shape.area == main.sum() and shape.is_valid, "Invalid territory shape")
    scan(feature["geometry"], main)
    check = shapely.contains_xy(shape, labels.anchor_x_um.to_numpy(), labels.anchor_y_um.to_numpy())
    require(np.array_equal(check, labels.anchor_inside), "Profiles in exported shape")
    z = scores(name)
    u = units(name)
    with np.load(T / name / "bright.npz") as zz:
        streak = zz["streak"]
    # First 4 bits encode membership in four distinct masks. Upper 4 are
    # 16-unit intervals from 0 to 224, 0 for insufficient expression support.
    quant = np.where(z["disk_ok"], 1 + np.minimum(14, np.floor(z["disk"] / 16).astype(int)), 0)
    plane = region["main"] + 2 * region["panel_b"] + 4 * region["inner100"] + 8 * streak + 16 * quant
    tissue_grid = u["area"] > 0
    qc = pd.DataFrame({"row25": np.nonzero(tissue_grid)[0], "col25": np.nonzero(tissue_grid)[1]})
    qc["x_um"] = STEP * qc.col25
    qc["y_um"] = STEP * qc.row25
    for k, v in {
        "area_um2": u["area"],
        "wall_um2": u["wall"],
        "profiles": u["profiles"],
        "multi_wall_um2": u["multi_wall"],
        "multi_profiles": u["multi"],
        "main": region["main"],
        "panel_b": region["panel_b"],
        "bright": streak,
        "eligible": z["disk_ok"],
        "tumor_score": z["disk"],
        "second_score": z["panel_b"],
        "bmp2_score": z["bmp"],
        "disk_cells": z["nc"],
        "disk_markers_denominator": z["nm"],
    }.items():
        qc[k] = v[tissue_grid]
    tsv(qc, folder / "territory_grid.tsv")
    fields = pd.read_csv(OUT / name / "tiles.tsv", sep="\t")
    # Align the rotation within each field independently from the field lattice.
    tiles = np.zeros((len(fields), 8, 8), np.uint8)
    for j, t in enumerate(fields.itertuples(index=False)):
        y, x = int(t.row) * 8, int(t.col) * 8
        hit = plane[y : y + 8, x : x + 8]
        tiles[j, : hit.shape[0], : hit.shape[1]] = hit
    if name == MAIN[1]:
        tiles = np.rot90(tiles, axes=(1, 2)).copy()
    data = tiles.tobytes()
    f = folder / "view.zlib"
    f.write_bytes(zlib.compress(data, 9))
    raw = (OUT / name / "viewer/codes.zlib").read_bytes()
    records = np.frombuffer(zlib.decompress(raw), "<u2").reshape(-1, 200, 200)
    checks = {}
    for k, ref in enumerate([region["main"], region["panel_b"], region["inner100"], streak]):
        decoded = np.repeat(np.repeat((tiles & (1 << k)) > 0, 25, axis=1), 25, axis=2)
        checks[str(1 << k)] = [int(((records > cut) & decoded).sum()) for cut in [0, 2]]
        require(
            checks[str(1 << k)] == [u[metric][ref].sum() for metric in ["area", "wall"]],
            "Overlay changed",
        )
    links = ["territory.geojson", "view.zlib", "territory_grid.tsv"]
    proof = {
        "program": sha(Path(__file__)),
        "mask": sha(O / "boundary.json"),
        "hash": hashlib.sha256(data).hexdigest(),
        "checks": checks,
        "fields": len(fields),
        "source": sha(OUT / name / "viewer/codes.zlib"),
        "files": {k: sha(folder / k) for k in links},
    }
    writej(folder / "export.json", proof)
    print(name, checks, shape.area, "bytes", f.stat().st_size)


if __name__ == "__main__":
    dump(MAIN[task()])
