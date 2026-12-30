"""Cells and arcs around each drawn vessel.   python -m vessel_biology.measure [workers]

For every map: runs/cache/vessel_biology/tables/<region>.<fold>.{cells,vessels,arcs}.parquet
A cell belongs to the nearest vessel outline. Its distance is from its center to that outline, negative inside.
The smoothed outer contour of a vessel is cut into equal arcs of about 25 um, starting at a fixed point. A cell sits on the arc nearest to it.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .data import ATLAS, CACHE, ROOT, counts, folder, jobs, samples

UM = 0.5
ARC, FAR, MIN_AREA = 25.0, 60.0, 40.0  # um, um, um2


def contours(inst):
    """Smoothed outer contour (um) of every instance, one point per um."""
    out = {}
    for i, sl in enumerate(ndi.find_objects(inst), 1):
        if sl is None:
            continue
        m = np.pad((inst[sl] == i).astype(np.uint8), 1)
        c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
        if len(c) < 8:
            continue
        c = ndi.gaussian_filter1d(c, 3, axis=0, mode="wrap")  # 1.5 um, removes the pixel staircase that inflates length
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1))]
        n = max(int(round(s[-1] * UM)), 8)
        t = np.arange(n) * s[-1] / n
        q = np.stack([np.interp(t, s, np.r_[c[:, k], c[0, k]]) for k in (0, 1)], 1)
        out[i] = ((q + [sl[1].start - 1, sl[0].start - 1]) * UM + UM / 2, s[-1] * UM)
    return out


def geometry(inst, lumen, xy, use):
    """Cells, vessels and arcs of one map. xy in um. use: which cells may be assigned."""
    cs = contours(inst)
    ids = np.array(sorted(cs))
    pts, own, pos = np.vstack([cs[i][0] for i in ids]), np.concatenate([np.full(len(cs[i][0]), i) for i in ids]), np.concatenate([np.arange(len(cs[i][0])) / len(cs[i][0]) for i in ids])
    dist, j = cKDTree(pts).query(xy, distance_upper_bound=FAR, workers=1)
    near = np.isfinite(dist)
    px = np.clip((xy / UM).astype(int), 0, np.array(inst.shape)[::-1] - 1)
    inside = inst[px[:, 1], px[:, 0]]
    j = np.where(near, j, 0)
    ves = np.where(inside > 0, inside, np.where(near, own[j], 0))
    n_arc = {i: max(int(round(cs[i][1] / ARC)), 1) for i in ids}
    arc = np.floor(pos[j] * np.array([n_arc.get(v, 1) for v in own[j]])).astype(int)
    cells = pd.DataFrame(dict(vessel=ves, dist=np.where(inside > 0, -dist, dist), arc=arc, inside=inside > 0))[lambda d: (d.vessel > 0) & use]
    area = np.bincount(inst.ravel(), minlength=int(inst.max()) + 1) * UM**2
    lum = np.bincount(inst[lumen], minlength=len(area)) * UM**2
    rows = []
    for i in ids:
        p, L = cs[i]
        filled = cv2.contourArea(p.astype(np.float32))
        w = cv2.minAreaRect(p.astype(np.float32))[1]
        rows.append((i, *p.mean(0), area[i], filled, lum[i], L, min(w), max(w), n_arc[i]))
    v = pd.DataFrame(rows, columns=["vessel", "x", "y", "area", "filled", "lumen", "contour", "width", "length", "arcs"])
    # arcs whose outside is another vessel, or no tissue, are not open to cells
    k = np.concatenate([np.floor(np.arange(len(cs[i][0])) / len(cs[i][0]) * n_arc[i]).astype(int) for i in ids])
    a = pd.DataFrame(dict(vessel=own, arc=k, x=pts[:, 0], y=pts[:, 1])).groupby(["vessel", "arc"]).agg(x=("x", "mean"), y=("y", "mean"), um=("x", "size")).reset_index()
    return cells, v, a


def types(region, ids, genes, x):
    """Atlas labels where they exist, and the label of the RNA classifier for every cell."""
    from rna_review.likelihood import Caller
    C = Caller.load(ROOT / "results/rna_review/profiles.npz")
    names = np.load(ROOT / "results/rna_review/profiles.npz")["atlas_types"]
    n = np.asarray(x.sum(1)).ravel()
    t = names[(x[:, genes.get_indexer(C.genes)] @ np.log(C.prob).T).argmax(1)].astype(object)
    t[n < 30] = "low"
    d = pd.DataFrame(dict(cell_id=ids, n=n, rna_type=t))
    if region.startswith("SSc"):
        return d.assign(sid=-1, type=d.rna_type, ann="")
    c = pd.read_parquet(ATLAS / "cells.parquet", columns=["sid", "barcode", "type", "ann"])
    c = c[c.sid.isin(samples().sid[samples().bundle == region])]
    assert (c.barcode.to_numpy() == d.cell_id.to_numpy()).all()
    return d.assign(sid=c.sid.to_numpy(), type=c.type.astype(str).to_numpy(), ann=c.ann.astype(str).to_numpy())


def one(j):
    b, k = j
    cv2.setNumThreads(1)
    stem = CACHE / "tables" / f"{b}.{k}"
    if stem.with_name(stem.name + ".cells.parquet").exists():
        return
    with np.load(CACHE / "maps" / f"{b}.{k}.npz") as z:
        inst, lumen = z["instance"], z["lumen"]
    size = np.bincount(inst.ravel()) * UM**2
    size[0] = 0
    keep = size >= MIN_AREA
    inst = np.where(keep, np.arange(len(size)), 0)[inst].astype(np.int32)
    ids, genes, x = counts(b)
    d = types(b, ids, genes, x)
    p = pd.read_parquet(folder(b) / "cells.parquet", columns=["cell_id", "x_centroid", "y_centroid", "nucleus_area", "cell_area"]).set_index("cell_id").loc[ids]
    d["row"], d["x"], d["y"], d["cell_area"], d["nucleus_area"] = np.arange(len(d)), *(p[c].to_numpy(float) for c in ("x_centroid", "y_centroid", "cell_area", "nucleus_area"))
    xy = d[["x", "y"]].to_numpy()
    g, v, a = geometry(inst, lumen, xy, np.ones(len(d), bool))
    d = d.join(g)
    # epidermis: keratinocytes in sheets of 150 or more; depth is the distance to the nearest of them
    kc = xy[(d.type == "KC").to_numpy()]
    if len(kc) > 150:
        lab = groups(kc, 20)
        kc = kc[np.bincount(lab)[lab] >= 150]
    v["depth"] = cKDTree(kc).query(v[["x", "y"]])[0] if len(kc) else np.nan
    d["epidermis"] = cKDTree(kc).query(xy)[0] if len(kc) else np.nan
    t = cKDTree(xy)
    v["sid"] = d.sid.to_numpy()[t.query(v[["x", "y"]])[1]]
    a["tissue"] = t.query(a[["x", "y"]])[0] < 25  # an arc with no cell within 25 um faces a gap or the tissue edge
    stem.parent.mkdir(parents=True, exist_ok=True)
    for n, q in (("vessels", v), ("arcs", a), ("cells", d)):  # cells last: it marks the region as done
        q.to_parquet(stem.with_name(f"{stem.name}.{n}.parquet"))
    return b, k, len(v), int((d.dist.between(0, 15) & (d.type == "T")).sum())


def groups(xy, r):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    p = cKDTree(xy).query_pairs(r, output_type="ndarray")
    return connected_components(coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(len(xy),) * 2), directed=False)[1]


if __name__ == "__main__":
    todo = [j for j in jobs() if (CACHE / "maps" / f"{j[0]}.{j[1]}.npz").exists() and ("all" in sys.argv or not j[0].startswith("SSc"))]  # SSc stays closed until the discovery results are frozen
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as ex:
        n = sum(r is not None for r in ex.map(one, todo))
    print(n, "new of", len(todo), "maps", json.dumps(dict(arc_um=ARC, far_um=FAR)))
