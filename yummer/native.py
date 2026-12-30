"""Cross-check the polygon footprint against the actual mask used to assign RNA."""

import json
from itertools import product
from zipfile import ZipFile

import numpy as np
from numcodecs import get_codec

from arborst.common import readj, require, sha, writej

from .core import CACHE, OUT, ROOT, SAMPLES, hashes, private, raw, task
from .tiles import anatomy, prediction


def blocks(archive, key):
    """Stream regular 2-D chunks from this v2 ZipStore, including edge padding."""
    spec = json.loads(archive.read(key + "/.zarray"))
    require(
        spec["zarr_format"] == 2
        and not spec["filters"]
        and spec["order"] == "C"
        and spec.get("dimension_separator", ".") == "."
        and spec["dtype"] in ("<f4", "<u4")
        and spec["fill_value"] == 0,
        "Inspect segmentation encoding",
    )
    height, width = spec["shape"]
    rows, cols = spec["chunks"]
    codec = get_codec(spec["compressor"])
    for (i, y), (j, x) in product(enumerate(range(0, height, rows)), enumerate(range(0, width, cols))):
        name = f"{key}/{i}.{j}"
        try:
            buf = archive.read(name)
        except KeyError:
            continue
        chunk = np.frombuffer(codec.decode(buf), dtype=spec["dtype"]).reshape(rows, cols)
        yield y, x, chunk[: height - y, : width - x]


def audit(sample):
    meta = readj(CACHE / sample / "intake.json")
    path = raw(sample)[0] / "cells.zarr.zip"
    a = anatomy(sample, all_islands=True)
    cells = a.cells
    labels = cells.label_id.to_numpy().astype(int)
    n = len(cells)
    require(set(labels) == set(range(1, n + 1)), "Segmentation label set")
    areas = np.zeros(n + 1, np.int64)
    sampled = np.zeros(a.mask.shape, np.uint32)
    pitch = meta["experiment"]["pixel_size"]
    with ZipFile(path) as archive:
        spec = json.loads(archive.read("masks/1/.zarray"))
        require(spec["shape"] == meta["image_shape"], "Cell segmentation image shape")
        _, _, transform = next(blocks(archive, "masks/homogeneous_transform"))
        require(np.allclose(transform, np.diag([1 / pitch, 1 / pitch, 1, 1])), "Mask axes")
        key = np.zeros((n, 2), np.uint32)
        for y, x, chunk in blocks(archive, "cell_id"):
            key[y : y + chunk.shape[0], x : x + chunk.shape[1]] = chunk
        barcode = ["".join(chr(97 + int(c, 16)) for c in f"{v:08x}") + f"-{suffix}" for v, suffix in key]
        require(np.array_equal(np.asarray(barcode)[labels - 1], cells.cell_id), "Zarr labels or order")
        gx, gy = [
            np.floor((b + np.arange(s) + 0.5) / pitch).astype(int)
            for s, b in zip(a.mask.shape[::-1], a.grid.origin, strict=True)
        ]
        require(gx[-1] < spec["shape"][1] and gy[-1] < spec["shape"][0], "Field limits")
        for y, x, im in blocks(archive, "masks/1"):
            areas += np.bincount(im.ravel(), minlength=n + 1)
            yi, yj = np.searchsorted(gy, [y, y + im.shape[0]])
            xi, xj = np.searchsorted(gx, [x, x + im.shape[1]])
            sampled[yi:yj, xi:xj] = im[np.ix_(gy[yi:yj] - y, gx[xi:xj] - x)]
    err = np.abs(areas[labels] * pitch**2 - cells.area_um2)
    require(err.max() < 0.001, "Areas do not reproduce vendor segmentation")
    main = anatomy(sample)
    w = prediction(main, distances=False)
    active = main.cells.label_id.to_numpy()[w.calls].astype(int)
    lut = np.zeros(n + 1, bool)
    lut[active] = True
    selected = lut[sampled] & main.mask
    out = private(CACHE / sample / "native")
    np.savez_compressed(out / "direct.npz", direct=selected)
    record = {
        "sample": sample,
        "segmentation_sha256": sha(path),
        "input": sha(CACHE / sample / "intake.json"),
        "prediction": sha(OUT / sample / "base/receipt.json"),
        "script": hashes(ROOT, ["yummer/native.py"]),
        "matrix": transform,
        "max_area_error_um2": err.max(),
        "areas_verified": n,
        "labels_used": len(active),
        "native_um2": areas[active].sum() * pitch**2,
        "sampled_um2": int(selected.sum()),
        "direct_um2": int(w.raw.sum()),
        "common_um2": int((w.raw & selected).sum()),
        "dice": 2 * (w.raw & selected).sum() / (w.raw.sum() + selected.sum()),
        "direct_sha256": sha(out / "direct.npz"),
    }
    writej(out / "verification.json", record)
    print(record)


if __name__ == "__main__":
    audit(SAMPLES[task()])
