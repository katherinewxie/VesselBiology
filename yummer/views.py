"""Offline blood-wall viewer. Preserve every 1 µm wall pixel and every local ID."""

import hashlib
import zlib

import numpy as np
import pandas as pd

from arborst.common import atomic, require, sha, writej

from .core import CACHE, OUT, ROOT, SAMPLES, hashes, private, task
from .tiles import anatomy, prediction

PATCH = 200
COARSE = 5
PRESETS = ["middle", "low", "high", "links", "weight"]


def showcase(data):
    selected = data[data.eligible]
    options = selected[selected["fill"] >= 0.99]
    idx = []
    for q in [0.5, 0.1, 0.9]:
        pick = (options.wall_pct - selected.wall_pct.quantile(q)).abs().idxmin()
        idx.append(int(pick))
    idx += [int((selected.wall - selected.direct).idxmax()), int(selected.density_weight.idxmax())]
    return idx


def pack(folder, key, values):
    data = values.tobytes()
    stream = zlib.compress(data, level=9)
    require(zlib.decompress(stream) == data, "Lossy display")
    atomic(folder / (key + ".zlib"), stream)
    return {
        "bytes": len(stream),
        "length": len(data),
        "shape": values.shape,
        "dtype": values.dtype.str,
        "sha256": hashlib.sha256(stream).hexdigest(),
        "unpacked": hashlib.sha256(data).hexdigest(),
    }


def view(sample):
    a = anatomy(sample)
    w = prediction(a, distances=False)
    folder = private(OUT / sample / "viewer")
    d = pd.read_csv(OUT / "fields.tsv", sep="\t")
    d = d[d["sample"] == sample].reset_index(drop=True)
    require((d.width_um == PATCH).all(), "Field pitch changed")
    showcase_ids = showcase(d)
    # Label codes 0 outside, 1 supported, 2 uncertain, 2*local_id+1 direct, +2 added.
    table = w.table
    require(len(table) < 32000, "Packed label range")
    group = np.where(table.n_cells == 1, 1, 2)
    info = np.column_stack(
        [
            table.area_um2,
            table.n_cells,
            np.rint(table.area_um2 * (1 - table.confidence)),
            np.floor(table.anchor_x_um),
            np.floor(table.anchor_y_um),
            table["flags"].str.contains("junction_uncertain").astype(int),
            table.visible_lumen,
            table.truncated,
        ]
    ).astype("<u4")
    dapi = np.load(CACHE / sample / "dapi.npy", mmap_mode="r")
    lo, hi = np.quantile(dapi[a.mask], [0.01, 0.995])
    require(hi > lo, "No DAPI range")

    def tone(im):
        return np.rint(15 * np.clip((im - lo) / (hi - lo), 0, 1) ** 0.65).astype(np.uint8)

    shape = (len(d), PATCH, PATCH)
    codes = np.zeros(shape, "<u2")
    coarse = np.zeros((len(d), PATCH // COARSE, PATCH // COARSE), np.uint8)
    detail = np.zeros((len(showcase_ids), PATCH, PATCH), np.uint8)
    rotated = sample == SAMPLES[1]
    h, wid = (np.array(a.mask.shape) + PATCH - 1) // PATCH
    lattice = []
    for i, t in enumerate(d.itertuples(index=False)):
        y, x = t.row * PATCH, t.col * PATCH
        sl = np.s_[y : y + PATCH, x : x + PATCH]
        ids = w.ids[sl]
        local = a.mask[sl].astype(np.uint16) * (1 + w.unknown[sl].astype(np.uint16))
        active = ids > 0
        local[active] = 2 * ids[active] + 1 + (~w.raw[sl][active]).astype(np.uint16)
        stage = np.zeros((PATCH, PATCH), np.uint16)
        stage[: len(local), : local.shape[1]] = local
        im = np.zeros_like(stage)
        im[: len(local), : local.shape[1]] = dapi[sl]
        im[stage == 0] = 0
        if rotated:
            im, stage = np.rot90(im), np.rot90(stage)
            row, col = wid - 1 - t.col, t.row
        else:
            row, col = t.row, t.col
        codes[i] = stage
        coarse[i] = tone(im.reshape(PATCH // COARSE, COARSE, PATCH // COARSE, COARSE).mean(axis=(1, 3)))
        for j, idx in enumerate(showcase_ids):
            if idx == i:
                detail[j] = tone(im)
        require(
            (stage > 0).sum() == t.area
            and (stage > 2).sum() == t.wall
            and ((stage > 2) & (stage % 2 == 1)).sum() == t.direct,
            "Tile raster mismatch",
        )
        lattice.append([int(col), int(row)])
    decoded = (codes[codes > 2].astype(int) - 1) // 2
    require(np.array_equal(np.bincount(decoded)[1:], info[:, 0]), "Viewer profile areas")
    require((group[decoded - 1] == 2).sum() == d.multi_wall.sum(), "Multi-source labels")

    def nibbles(img):
        vals = img.ravel()
        return vals[::2] | (vals[1::2] << 4)

    layers = {
        k: pack(folder, k, arr)
        for k, arr in [
            ("codes", codes),
            ("profiles", info),
            ("overview", nibbles(coarse)),
            ("detail", nibbles(detail)),
        ]
    }
    payload = {
        "sample": sample,
        "files": layers,
        "angle_ccw": 90 if rotated else 0,
        "base_um": COARSE,
        "bounds": [int(h if rotated else wid), int(wid if rotated else h)],
        "lattice": lattice,
        "presets": dict(zip(PRESETS, showcase_ids, strict=True)),
        "range": [lo, hi],
        "exponent": 0.65,
        "fields": sha(OUT / "fields.tsv"),
        "prediction": sha(OUT / sample / "base/receipt.json"),
        "code": hashes(ROOT, ["yummer/views.py", "yummer/tiles.py"]),
    }
    writej(folder / "views.json", payload)
    print(
        sample,
        showcase_ids,
        {k: v["bytes"] for k, v in layers.items()},
        sum(v["bytes"] for v in layers.values()),
    )


if __name__ == "__main__":
    view(SAMPLES[task()])
