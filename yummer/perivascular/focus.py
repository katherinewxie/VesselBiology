"""Project registered Xenium morphology channels to the locked 1 µm blood grid.

The fourth image combines alphaSMA and vimentin. It cannot resolve individual
markers or validate endothelial identities. Preserve full native source hashes.
"""

import os
from xml.etree import ElementTree

import cv2
import numpy as np
import tifffile

from arborst.common import readj, require, sha, writej
from arborst.xenium import Grid, resample

from ..core import CACHE, OUT, ROOT, SAMPLES, raw, task
from ..response.base import sign
from .base import HERE, WORK, setup

P = readj(HERE / "stains.json")
NAMES = ["DAPI", "ATP1A1/CD45/E-Cadherin", "18S", "alphaSMA/Vimentin"]
LABELS = ["dapi", "boundary", "ribosomal", "mixed"]
FILES = [
    "ch0000_dapi.ome.tif",
    "ch0001_atp1a1_cd45_e-cadherin.ome.tif",
    "ch0002_18s.ome.tif",
    "ch0003_alphasma_vimentin.ome.tif",
]


def limits(size, length):
    # Pixel center (j + 0.5)*17/80 >= k. The numerator cannot land on an integer edge.
    starts = (160 * np.arange(size + 1) + 16) // 34
    require(starts[-1] <= length and (np.diff(starts) >= 4).all(), "Native extent")
    return starts


def native_mean(im, shape):
    rows, cols = (limits(n, m) for n, m in zip(shape, im.shape, strict=True))
    out = np.empty(shape, dtype="f4")
    for i in range(0, len(rows) - 1, 96):
        split = rows[i : i + 97]
        tile = im[split[0] : split[-1], : cols[-1]]
        local = np.add.reduceat(tile, split[:-1] - split[0], axis=0, dtype=np.uint32)
        summed = np.add.reduceat(local, cols[:-1], axis=1, dtype=np.uint32)
        out[i : i + len(split) - 1] = summed / (np.diff(split)[:, None] * np.diff(cols))
    return out


def verify_mean(im, avg, seed):
    # A separate forward integration for randomly located held-out 8x8 squares.
    rng = np.random.default_rng(seed)
    x, y = [np.floor((np.arange(n) + 0.5) * 0.2125).astype("i4") for n in im.shape[::-1]]
    errors = []
    for _ in range(96):
        dy, dx = rng.integers([0, 0], np.array(avg.shape) - 7)
        ix = np.flatnonzero((x >= dx) & (x < dx + 8))
        iy = np.flatnonzero((y >= dy) & (y < dy + 8))
        index = ((y[iy, None] - dy) * 8 + (x[ix] - dx)).ravel()
        sums = np.bincount(index, weights=im[np.ix_(iy, ix)].ravel())
        direct = (sums / np.bincount(index)).astype("f4")
        errors.append(float(np.max(np.abs(direct - avg[dy : dy + 8, dx : dx + 8].ravel()))))
    require(max(errors) == 0, "Native image aggregation")
    return 64 * len(errors)


def identify(page, index, qc):
    doc = ElementTree.fromstring(page.description)
    p = doc.find(".//{*}Pixels")
    grid = [float(p.attrib["PhysicalSize" + t]) for t in "XY"]
    files = p.findall("{*}TiffData")
    channels = [s.get("Name") for s in p.findall("{*}Channel")]
    require(
        channels == qc["channels"] == NAMES and len(files) == 4 and qc["orientation"]["pass_xy"],
        "Wrong channel list",
    )
    by_index = {int(z.get("FirstC")): z.find("{*}UUID") for z in files}
    require(
        [by_index[i].get("FileName") for i in range(4)] == FILES
        and by_index[index].text == doc.get("UUID"),
        "OME identity",
    )
    require(
        page.dtype == np.dtype("uint16")
        and page.tags.valueof(274, 1) == 1
        and grid == [0.2125, 0.2125]
        and all(p.get("PhysicalSize" + t + "Unit") == "µm" for t in "XY")
        and p.get("SizeZ") == p.get("SizeT") == "1"
        and (int(p.get("SizeY")), int(p.get("SizeX"))) == page.shape == tuple(qc["image_shape"]),
        "Unregistered focus image",
    )
    return [by_index[i].text for i in range(4)]


def run(name, ch):
    setup(name)
    cv2.setNumThreads(1)
    receipt = CACHE / name / "intake.json"
    require(readj(OUT / name / "evidence.json")["input_sha256"] == sha(receipt), "DAPI provenance")
    q = readj(receipt)
    target = Grid(tuple(q["grid"]["shape"]), 1)
    require(q["grid"]["pitch"] == 1 and q["grid"]["x0"] == q["grid"]["y0"] == 0, "Origin")
    folder = raw(name)[0]
    path = folder / "morphology_focus" / FILES[ch]
    pins = [receipt]
    digest = sha(path)
    nworkers = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    with tifffile.TiffFile(path) as f:
        page = f.pages[0]
        uuids = identify(page, ch, q)
        print(name, NAMES[ch], page.shape, flush=True)
        im = page.asarray(maxworkers=nworkers)
        intensity = native_mean(im, target.shape)
        tests = verify_mean(im, intensity, P["seed"] + ch)
        del im
        second = page.pages[1].asarray(maxworkers=nworkers)
        coarse = resample(second, Grid(second.shape, 0.85), target)
    if ch == 0:
        old = CACHE / name / "dapi.npy"
        require(
            digest == q["sources"]["morphology_focus/" + path.name]
            and sha(old) == q["files"][old.name]
            and np.array_equal(coarse, np.load(old, allow_pickle=False)),
            "Legacy DAPI roundtrip",
        )
        pins.append(old)
    require(
        sha(path) == digest and np.isfinite(intensity).all() and intensity.max() > intensity.min(),
        "Empty or mutated channel",
    )
    label = LABELS[ch]
    dest = WORK / name / ("focus_" + label + ".npz")
    np.savez(dest, native=intensity, coarse=coarse)
    checks = sign([HERE / "focus.py", HERE / "stains.json", ROOT / "src/arborst/xenium.py"])
    writej(
        dest.with_suffix(".json"),
        {
            "status": "verified",
            "study": P["study"],
            "sample": name,
            "channel": ch,
            "label": label,
            "job": os.getenv("SLURM_JOB_ID"),
            "image": path.name,
            "image_sha256": digest,
            "shape": q["image_shape"],
            "grid": list(target.shape),
            "uuids": uuids,
            "test_pixels": tests,
            "inputs": checks,
            "cache": sign([dest, *pins]),
        },
    )
    print("verified", name, label, tests, "pixels", digest)


if __name__ == "__main__":
    t = task()
    run(SAMPLES[t // 4], t % 4)
