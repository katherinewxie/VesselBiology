"""Cells per area around an outline, not per length of wall. Added after the width result, exploratory.

python -m vessel_biology.density [workers]     writes outputs/vessel_biology/density.json

A narrow outline has more area within 15 um per um of wall than a wide one, so counts per wall length fall with width even if cells are spread evenly.
Here the exposure is the area (um2) outside all outlines, within 15 um, and closer to this outline than to any other. The difference between two cell groups hardly changes.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from . import analyze as AN
from .controls import CLEAR, DERMIS, REPEATS, centers, move, outlines, read
from .data import CACHE, OUT, calls, jobs
from .measure import UM

STEP = 2  # pixels, so 1 um


def ring(inst):
    a = inst[::STEP, ::STEP]
    d, lab = cv2.distanceTransformWithLabels((a == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    own = np.zeros(lab.max() + 1, np.int32)
    own[lab[a > 0]] = a[a > 0]
    near = (d > 0) & (d * STEP * UM <= AN.PLAN["near_um"])
    return np.bincount(own[lab[near]], minlength=inst.max() + 1) * (STEP * UM) ** 2


def one(j):
    b, k = j
    cv2.setNumThreads(1)
    stem = CACHE / "ring" / f"{b}.{k}.npz"
    if not stem.exists():
        inst = outlines(b, k)
        d = pd.read_parquet(CACHE / "tables" / f"{b}.{k}.cells.parquet", columns=["cell_id", "x", "y"])
        blood = d.cell_id.map(pd.read_csv(calls(b), index_col=0).blood).eq(True)
        stem.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(stem, walls=ring(inst), centers=ring(centers(inst.shape, d.loc[blood, ["x", "y"]].to_numpy())))
    more = stem.with_name(stem.stem + ".moved.npz")
    if not more.exists():  # the same placements as in controls.py, from the same seeds
        inst = outlines(b, k)
        d = pd.read_parquet(CACHE / "tables" / f"{b}.{k}.cells.parquet")
        v = pd.read_parquet(CACHE / "tables" / f"{b}.{k}.vessels.parquet")
        spots = d.loc[~d.type.isin(DERMIS) & ~(d.epidermis < CLEAR), ["x", "y"]].to_numpy()
        out = {}
        for n in range(REPEATS):
            m, _ = move(inst, v.vessel[v.arcs >= AN.PLAN["min_arcs"]].to_numpy(int), spots, np.random.default_rng([AN.PLAN["seed"], n, *b.encode()]))
            old = pd.read_parquet(CACHE / "controls" / f"moved{n}" / "tables" / f"{b}.{k}.vessels.parquet")
            size = np.bincount(m.ravel(), minlength=2) * UM**2
            assert set(np.flatnonzero(size[1:]) + 1) == set(old.vessel.astype(int)) and np.allclose(size[old.vessel.astype(int)], old.area), f"Placement differs: {j} {n}"
            out[f"moved{n}"] = ring(m)
        np.savez_compressed(more, **out)
    return j


def slopes(C, V, name):
    """Slopes per area. `contour` is the exposure in rate_slope, so it is replaced by the ring area."""
    area = {f: np.load(CACHE / "ring" / f"{f.split(':')[-1]}{'.moved' if ':' in f else ''}.npz")[f"moved{f[0]}" if ":" in f else name] for f in V.region.unique()}
    v = V.assign(ring=[area[r][int(i)] if int(i) < len(area[r]) else 0 for r, i in zip(V.region, V.vessel)])
    per = (v.ring / v.contour).groupby(pd.cut(v.width, [0, 10, 15, 20, 30, 1e9])).median().round(1).tolist()
    v = v[v.ring > 0].assign(contour=lambda q: q.ring)
    from contextlib import redirect_stdout
    from io import StringIO
    with redirect_stdout(StringIO()):
        from .width import slopes as f
    return f(C, v, v.cohort.iloc[0], venular=False), per


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 10) as ex:
        list(ex.map(one, jobs()))
    out = {}
    for cohort in ("atlas", "ssc"):
        for name in ("walls", "long outlines", "centers", "moved"):
            if name == "moved":
                m = [read(cohort, f"moved{n}") for n in range(REPEATS)]
                C, V = (pd.concat([q[i].assign(unit=lambda d: np.where(d.unit == "", "", f"{n}:" + d.unit), region=lambda d: f"{n}:" + d.region) for n, q in enumerate(m)], ignore_index=True) for i in (0, 1))
            else:
                C, V, A = read(cohort, name if name == "centers" else None)
            if name == "long outlines":  # the outlines that were moved, in place
                V = V[V.arcs >= AN.PLAN["min_arcs"]]
            if name == "centers":
                from scipy.spatial import cKDTree
                w = read(cohort)[1]
                for r, g in V.groupby("region"):
                    q = w[w.region == r]
                    V.loc[g.index, "depth"] = q.depth.to_numpy()[cKDTree(q[["x", "y"]]).query(g[["x", "y"]])[1]]
            s, per = slopes(C, V, "walls" if name == "long outlines" else name)
            out.setdefault(cohort, {})[name] = dict(ring_um2_per_um=per, **{n: AN.summarize(x) for n, x in s.items()})
            print(cohort, name, "ring area per um of wall by width:", per)
            for n in ("T", "Mac", "DC", "fibroblasts", "all but T and vessel cells", "T - all but T and vessel cells"):
                y = out[cohort][name][n]
                print("  ", n.ljust(32), y["donors"], *(f"{y[z]:+.3f}" for z in ("mean", "lo", "hi") if z in y), f"{y.get('positive')} up  p {y.get('p', 1):.4f}", flush=True)
    (OUT / "density.json").write_text(json.dumps(out, indent=1))
