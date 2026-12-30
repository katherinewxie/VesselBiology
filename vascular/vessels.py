"""Vessel units, wall distance, epidermal depth and exact dermal area for every atlas sample.

A unit is a set of blood endothelial cells whose Xenium polygons lie within GAP um of each other.
Mural cells never join units; they are measured against them. Raster pitch is 2 um.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .atlas import CACHE, XENIUM, cells, samples
from .evidence import polys

GAP = float(os.environ.get("VESSEL_GAP", 4))
PITCH = 2.0
OUTDIR = CACHE / f"vessels_g{GAP:g}"
SHELLS = [(0, 10), (10, 20), (20, 40), (40, 80)]
DEPTH = [0, 100, 200, 400, 800, 1e9]


def groups(xy, r):
    p = cKDTree(xy).query_pairs(r, output_type="ndarray")
    return connected_components(coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(len(xy),) * 2), directed=False)[1]


def draw(geoms, x0, y0, shape):
    m = np.zeros(shape, np.uint8)
    for g in geoms:
        for q in shapely.get_parts(g):
            if q.geom_type == "Polygon":
                c = (np.asarray(q.exterior.coords) - (x0, y0)) / PITCH
                cv2.fillPoly(m, [np.rint(c * 16).astype(np.int32)], 1, shift=4)
    return m


def disk(r):
    k = int(round(r / PITCH))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))


def edt(m):
    return cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 5) * PITCH


def run(a):
    sid, bundle, c = a
    g = polys(XENIUM / bundle / "cell_boundaries.parquet").set_index("cell_id").geometry
    g = g.reindex(c.barcode).to_numpy()
    none = pd.isna(g)
    g[none] = shapely.buffer(shapely.points(c.x[none], c.y[none]), 4)
    xy = c[["x", "y"]].to_numpy(float)
    ty = c.type.astype(str).to_numpy()
    x0, y0 = xy.min(0) - 60
    shape = tuple(np.ceil((xy.max(0) + 60 - (x0, y0)) / PITCH).astype(int)[::-1])
    px = np.rint((xy - (x0, y0)) / PITCH).astype(int)
    at = (px[:, 1], px[:, 0])
    # Epidermis: large keratinocyte sheets. Adnexa: all other epithelial cells.
    epi = np.zeros(len(c), bool)
    kc = np.flatnonzero(ty == "KC")
    if len(kc):
        lab = groups(xy[kc], 20)
        epi[kc] = np.bincount(lab)[lab] >= 150
    E = cv2.morphologyEx(draw(g[epi], x0, y0, shape), cv2.MORPH_CLOSE, disk(10))
    adn = np.isin(ty, ["KC", "KC_adnexal", "Sweat"]) & ~epi
    A = cv2.morphologyEx(draw(g[adn], x0, y0, shape), cv2.MORPH_CLOSE, disk(6))
    T = cv2.morphologyEx(draw(g, x0, y0, shape), cv2.MORPH_CLOSE, disk(24))
    smooth = draw(g[ty == "SMC"], x0, y0, shape)
    derm = (T > 0) & (E == 0) & (A == 0)
    depth = edt(E) if epi.any() else np.full(shape, np.nan, np.float32)
    b = np.flatnonzero(ty == "BEC")
    tree = shapely.STRtree(g[b])
    i, j = tree.query(g[b], predicate="dwithin", distance=GAP)
    lab = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(len(b),) * 2), directed=False)[1]
    wall = draw(g[b], x0, y0, shape)
    dw = edt(wall)
    # Distance from each cell polygon to the nearest endothelial polygon.
    q, d = tree.query_nearest(g, return_distance=True, all_matches=False)
    near, dist = np.empty(len(c), int), np.empty(len(c))
    near[q[0]], dist[q[0]] = q[1], d
    o = pd.DataFrame({"row": c.index, "sid": sid, "type": ty, "ann": c.ann.astype(str).to_numpy(), "x": c.x.to_numpy(),
                      "y": c.y.to_numpy(), "epi": epi, "adn": adn, "depth": depth[at], "dwall": dist, "vessel": lab[near],
                      "area": shapely.area(g), "nopoly": none, "n_counts": c.n_counts.to_numpy()})
    o["in_dermis"] = derm[at]
    # Area by wall shell and depth band on the same raster and exclusions.
    di = np.digitize(depth, DEPTH) - 1 if epi.any() else np.full(shape, 9)
    sh = np.digitize(dw, [1e-6, 10, 20, 40, 80, 160])
    ar = [(sid, k, s, float(((di == k) & (sh == s) & derm).sum()) * PITCH**2) for k in np.unique(di) for s in range(7)]
    # Unit geometry and mural coverage.
    mural = np.isin(ty, ["Pericyte", "SMC"])
    mt = shapely.STRtree(g[mural])
    bb = g[b]
    pts = shapely.line_interpolate_point(shapely.boundary(bb)[:, None], np.linspace(0, 1, 24, endpoint=False), normalized=True)
    hit = np.zeros(pts.shape, bool)
    f = pts.ravel()
    k = mt.query(f, predicate="dwithin", distance=2.0)[0]
    hit.ravel()[np.unique(k)] = True
    other = tree.query(f, predicate="dwithin", distance=.5)
    own = np.repeat(np.arange(len(b)), pts.shape[1])
    inner = np.zeros(len(f), bool)
    inner[other[0][own[other[0]] != other[1]]] = True
    ex = ~inner.reshape(pts.shape)
    bc = pd.DataFrame({"v": lab, "ann": o.ann.to_numpy()[b], "x": xy[b, 0], "y": xy[b, 1], "depth": depth[at][b],
                       "ext": ex.sum(1), "cov": (hit & ex).sum(1), "a": shapely.area(bb), "row": c.index[b]})
    gg = bc.groupby("v")
    V = pd.DataFrame({"n": gg.size(), "x": gg.x.mean(), "y": gg.y.mean(), "depth": gg.depth.mean(), "ec_area": gg.a.sum(),
                      "coverage": gg["cov"].sum() / gg.ext.sum().clip(lower=1)})
    for s in ("VE1_Art", "VE3_Ven", "VE3_Ven_APLN+", "VE4_Cap"):
        V[s] = (bc.ann == s).groupby(bc.v).mean()
    hull = [shapely.union_all(bb[v]).convex_hull for v in gg.indices.values()]
    rect = [shapely.minimum_rotated_rectangle(h) for h in hull]
    side = np.array([sorted((shapely.distance(shapely.get_point(r.exterior, 0), shapely.get_point(r.exterior, 1)),
                             shapely.distance(shapely.get_point(r.exterior, 1), shapely.get_point(r.exterior, 2)))) for r in rect])
    V["minor"], V["major"], V["hull"] = side[:, 0], side[:, 1], shapely.area(hull)
    V.insert(0, "sid", sid)
    # Mural cells' own distance to endothelium is `dwall`; keep the counts per unit.
    use = o[~o.epi & ~o.adn & (o.type != "BEC")]
    for t in ("T", "Mac", "DC", "Mast", "F1", "F2", "F2/3", "F3", "Pericyte", "SMC"):
        u = use[use.type == t]
        for hi in (10, 25):
            V[f"{t}_{hi}"] = u[u.dwall <= hi].groupby("vessel").size().reindex(V.index, fill_value=0)
    return o, V.reset_index(names="vessel"), pd.DataFrame(ar, columns=["sid", "depth_bin", "shell", "area_um2"])


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    s, c = samples(), cells()
    s = s[s.exclude != "atlas sample mixes two donors"]
    by = c.groupby("sid").indices
    jobs = [(r.sid, r.bundle, c.iloc[np.sort(by[r.sid])]) for r in s.sort_values("n_cells", ascending=False).itertuples()]
    with ProcessPoolExecutor(20) as ex:
        r = list(ex.map(run, jobs))
    for k, n in enumerate(("cells", "units", "area")):
        pd.concat([q[k] for q in r], ignore_index=True).to_parquet(OUTDIR / f"{n}.parquet")
    o = pd.concat([q[0] for q in r])
    print(len(o), "cells", o.nopoly.sum(), "without polygon", sum(len(q[1]) for q in r), "units")


if __name__ == "__main__":
    main()
