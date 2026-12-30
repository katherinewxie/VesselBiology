"""Method H walls for every region.   python -m vessel_biology.maps <part> <parts>   (one GPU each, safe to restart)

A study donor gets the three networks of the fold that held this donor out, with that fold's threshold and views. Other donors get the final networks.
Output: runs/cache/vessel_biology/maps/<region>.<fold>.npz with wall, lumen, instance numbers, blood cells and the vessel probability. Pixels are 0.5 um from the region's origin.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

from method_h_morphology.metrics import masks
from method_h_morphology import predict as PR
from method_h_morphology import train as TR
from method_h_morphology.common import OUT as H_OUT
from method_h_morphology.common import T, folds

from .data import CACHE, ROOT, calls, folder, jobs


def setting(k):
    """(weights, threshold, views) of the networks that never saw the donor."""
    js = lambda p: json.loads((H_OUT / p).read_text())
    if k == 9:
        return sorted((H_OUT / "checkpoints/final").glob("seed*.pt")), js("checkpoints/final/threshold.json")["threshold"], 8
    v = js("selection.json")["selected"][str(k)]
    test = {f["fold"]: f["test"] for f in folds()}[k]
    return [H_OUT / f"checkpoints/{v}/fold{k}_seed{s}.pt" for s in T["seeds"]], js("comparison/thresholds.json")["selected"][test], js("selection_views.json")["selected"][str(k)]


def nuclear_image(f):
    """First page of the focus image as a temporary .npy. The torch environment has no TIFF reader, so the CPU one reads it."""
    dst = CACHE / "maps" / f"dapi.{os.getpid()}.npy"
    code = "import sys, numpy, tifffile; numpy.save(sys.argv[2], tifffile.TiffFile(sys.argv[1], is_ome=False).pages[0].asarray())"
    subprocess.run([str(ROOT / "runs/cache/vascular/env/bin/python"), "-I", "-c", code, str(f / "morphology_focus_0000.ome.tif"), str(dst)], check=True)
    return dst


def main(part, parts):
    dst = CACHE / "maps"
    dst.mkdir(parents=True, exist_ok=True)
    for b, k in sorted(jobs(), key=lambda j: (j[1], j[0]))[part::parts]:
        out = dst / f"{b}.{k}.npz"
        if out.exists():
            continue
        t, f = time.time(), folder(b)
        w, thr, views = setting(k)
        assert len(w) == 3
        image = nuclear_image(f)
        a = argparse.Namespace(dapi=str(image), um=0.2125, cells=str(f / "cell_boundaries.parquet"), nuclei=str(f / "nucleus_boundaries.parquet"), calls=str(calls(b)), x0=0.0, y0=0.0)
        data = object.__new__(TR.Data)
        data.s = {"new": PR.read_new(a)}
        image.unlink()
        data.restrict(["new"])
        p = PR.section(PR.load(w), data, "new", spread=True, views=views)
        wall, lumen, inst = masks(p[:4], thr)
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, wall=wall, lumen=lumen, instance=inst.astype(np.int32), cell=data.s["new"]["cell"], spread=p[4], threshold=thr)
        tmp.rename(out)
        print(b, k, "vessels", int(inst.max()), f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
