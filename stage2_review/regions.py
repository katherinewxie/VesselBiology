"""Independent replay of claude's atlas neighborhoods from native segmentations.

Every connected group is a set of annotated cells. It is not a vessel call.
Coordinates, membership, RNA and centroid information stay in the private cache.
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import shapely as sg
from scipy.sparse import coo_matrix, csgraph
from scipy.spatial import cKDTree

from arborst.common import readj, require, sha, writej
from rna_review.likelihood import native

from . import atlas, lock
from . import sources as src

DATA = src.CACHE / "regions"
P = readj(lock.PLAN)["labels"]
SCORES = ["CCL26", "ADRA2B", "LEPR", *P["pooled"], *P["spill"], *P["identity"], *P["matrix"]]
OTHER = [
    "ADRA2A",
    "RRAD",
    "NOTCH3",
    "KCNJ8",
    "ABCC9",
    "RGS5",
    "ECEL1",
    "EGFL6",
    "LOXL2",
    "TDO2",
    "IL13",
    "IL4R",
    "CCL19",
]
GAPS = (2, 4, 8)


def selected(c):
    return ~c.broad.isin(["KC", "KC_adnexal", "Sweat"])


def polies(raw):
    """Read individual outline rings and reject duplicate cell IDs."""
    ids = raw.cell_id.to_numpy()
    labels = raw.label_id.to_numpy()
    starts = np.flatnonzero(np.r_[True, (ids[1:] != ids[:-1]) | (labels[1:] != labels[:-1])])
    lengths = np.diff(np.r_[starts, len(ids)])
    use = lengths >= 4
    points = raw[["vertex_x", "vertex_y"]].to_numpy(dtype=np.float64)
    require(np.isfinite(points).all() and use.any(), "Invalid outline")
    keep = np.repeat(use, lengths)
    rings = sg.linearrings(points[keep], indices=np.repeat(np.arange(use.sum()), lengths[use]))
    shapes = sg.polygons(rings)
    invalid = ~sg.is_valid(shapes)
    shapes[invalid] = sg.make_valid(shapes[invalid])
    ids = pd.Index(ids[starts[use]])
    require(ids.is_unique and not sg.is_empty(shapes).any(), "Ambiguous cell boundaries")
    return pd.Series(shapes, index=ids), int(invalid.sum())


def align(shapes, indices, xy):
    g = shapes.reindex(indices).to_numpy()
    missing = pd.isna(g)
    if missing.any():
        g[missing] = sg.buffer(sg.points(xy[missing]), 4.0)
    return g, missing


def components(edges, n):
    weights = np.ones(len(edges[0]), np.int8)
    adj = coo_matrix((weights, edges), shape=(n, n))
    return csgraph.connected_components(adj, directed=False, return_labels=True)[1]


def sheet_distance(g, xy, keratinocytes):
    """Original worksheet proxy, 2 µm pixels, 20 µm centroid linkage, 150-cell minimum."""
    if not keratinocytes.any():
        return np.full(len(g), np.nan)
    local = xy[keratinocytes]
    edges = cKDTree(local).query_pairs(20, output_type="ndarray").T
    ids = components(edges, len(local))
    keep = np.flatnonzero(keratinocytes)[np.bincount(ids)[ids] >= 150]
    if not len(keep):
        return np.full(len(g), np.nan)
    origin = xy.min(0) - 60
    shape = np.ceil((xy.max(0) + 60 - origin) / 2).astype(int)[::-1]
    image = np.zeros(shape, np.uint8)
    for part in sg.get_parts(g[keep]):
        if part.geom_type == "Polygon":
            coords = np.rint((np.asarray(part.exterior.coords) - origin) * 8).astype(np.int32)
            cv2.fillPoly(image, [coords], 1, shift=4)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
    dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5) * 2
    x, y = np.rint((xy - origin) / 2).astype(int).T
    return dist[y, x]


def features(c, x, genes):
    req = list(dict.fromkeys(SCORES + OTHER + P["blood_gate"] + P["mural_gate"] + P["t_gate"]))
    j = genes.get_indexer(req)
    require(min(j) >= 0, "Missing review gene")
    f = pd.DataFrame(x[:, j].toarray(), columns=req)
    for name in ("blood", "mural", "t"):
        f[name + "_core"] = (f[P[name + "_gate"]] > 0).sum(axis=1) >= 2
    return pd.concat([c, f], axis=1)


def distance(xy, reference):
    if not reference.any():
        return np.full(len(xy), np.inf)
    return cKDTree(xy[reference]).query(xy, workers=1)[0]


def links(g, blood, tcell, gaps=GAPS, strict_t=None):
    """One T-cell vote at most. Retain distance ties for sensitivity checks."""
    require(blood.any() and not (blood & tcell).any(), "Bad landmark set")
    tree = sg.STRtree(g[blood])
    idx, dist = tree.query_nearest(g, all_matches=False, return_distance=True)
    require(len(idx[0]) == len(g) and len(np.unique(idx[0])) == len(g), "Missing nearest cell")
    nearest = np.empty(len(g), int)
    nearest[idx[0]] = idx[1]
    dw = np.empty(len(g))
    dw[idx[0]] = dist
    # Ties between distinct endothelial cells need not be ties between distinct groups.
    ties = tree.query_nearest(g[tcell], all_matches=True, return_distance=False)
    f = {"gap_um": dw}
    for r in gaps:
        graph = tree.query(g[blood], predicate="dwithin", distance=float(r))
        lab = components(graph, int(blood.sum()))
        owner = lab[nearest]
        require(np.array_equal(owner[blood], lab), "Overlapping polygons assigned across groups")
        n = np.bincount(lab)
        near = tcell & (dw <= 10)
        f[f"g{r}"] = owner
        f[f"n{r}"] = n[owner]
        f[f"t{r}"] = np.bincount(owner[near], minlength=len(n))[owner]
        if r == 4:
            conflict = lab[ties[1]] != owner[tcell][ties[0]]
            bad = np.zeros(len(g), bool)
            bad[np.flatnonzero(tcell)[ties[0][conflict]]] = True
            f["tied_t"] = bad & near
            f["clear_t"] = np.bincount(owner[near & ~bad], minlength=len(n))[owner]
            if strict_t is not None:
                f["marker_t"] = np.bincount(owner[strict_t & (dw <= 10)], minlength=len(n))[owner]
    return pd.DataFrame(f)


def checked(p, manifest):
    rec = manifest[str(p)]
    require(sha(p) == rec["sha256"] and p.stat().st_size == rec["bytes"], "Raw material changed")
    return p


def process(r, manifest):
    sid, b = r["sid"], r["bundle"]
    directory = DATA / str(sid)
    directory.mkdir(parents=True, exist_ok=True)
    c, x = atlas.load(sid)
    require(
        len(c) == r["cells"] and c.row.is_monotonic_increasing and c.cell_id.is_unique, "Row identity"
    )
    genes = atlas.genes()
    files = {k: checked(src.path(b, k), manifest) for k in (src.CELLS, src.POLYS, src.MATRIX)}
    raw = pd.read_parquet(
        files[src.CELLS], columns=["cell_id", "x_centroid", "y_centroid", "transcript_counts"]
    ).set_index("cell_id")
    require(raw.index.is_unique and c.cell_id.isin(raw.index).all(), "Unresolved barcode")
    raw = raw.reindex(c.cell_id)
    ref_xy = raw[["x_centroid", "y_centroid"]].to_numpy(float)
    atlas_xy = c[["x", "y"]].to_numpy(float)
    error = np.linalg.norm(atlas_xy - ref_xy, axis=1)
    require(
        error.max() <= 0.001 and np.array_equal(np.rint(atlas_xy * 1000), np.rint(ref_xy * 1000)),
        "Coordinate discrepancy",
    )
    orig = native(files[src.MATRIX]).subset(c.cell_id)
    require(np.array_equal(orig.x.sum(axis=1).A1, raw.transcript_counts), "Mismatch in native counts")
    diff = orig.counts(genes).astype(np.int64) - x
    require(diff.nnz == 0, "Counts differ from atlas")
    other = int(orig.x.sum() - x.sum())
    shapes, fixed = polies(
        pd.read_parquet(files[src.POLYS], columns=["cell_id", "vertex_x", "vertex_y", "label_id"])
    )
    # Preserve the source's float32 rounding for coordinates used in distance calculations.
    xy = atlas_xy.astype("float32").astype(float)
    g, missing = align(shapes, c.cell_id, xy)
    f = features(c, x, genes)
    f["missing_polygon"] = missing
    f["area"] = sg.area(g)
    f["depth"] = sheet_distance(g, xy, (c.broad == "KC").to_numpy())
    tc = (c.broad == "T").to_numpy()
    bc = (c.broad == "BEC").to_numpy()
    f["tdist"] = distance(xy, tc)
    strict_t = (f.t_core & ~f.blood_core).to_numpy()
    f["tdist_core"] = distance(xy, strict_t)
    f = pd.concat([f, links(g, bc, tc, strict_t=strict_t)], axis=1)
    # Distance to the closest T polygon provides a stronger same-cell overlap guard.
    idx, dist = sg.STRtree(g[tc]).query_nearest(g, all_matches=False, return_distance=True)
    d = np.full(len(g), np.inf)
    d[idx[0]] = dist
    f["t_gap"] = d
    f.to_parquet(directory / "cells.parquet", index=False, compression="zstd")
    out = {
        "sid": sid,
        "source": r["cohort"],
        "n": len(f),
        "n_bec": int(bc.sum()),
        "n_t": int(tc.sum()),
        "ties": int(f.tied_t.sum()),
        "fixed_in_region": fixed,
        "missing": int(missing.sum()),
        "max_error_um": error.max(),
        "genecount": int(x.sum()),
        "extra": other,
        "mismatches": diff.nnz,
        "cells_digest": sha(directory / "cells.parquet"),
        "counts_input": sha(atlas.folder(sid) / "counts.npz"),
        "annotation_input": sha(atlas.folder(sid) / "annotations.parquet"),
        "code": sha(Path(__file__)),
        "job": os.getenv("SLURM_ARRAY_JOB_ID"),
    }
    writej(directory / "stats.json", out)
    print(sid, len(f), out["missing"], out["ties"], flush=True)


def load(sid):
    return pd.read_parquet(DATA / str(sid) / "cells.parquet")


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parts", type=int, default=24)
    p.add_argument("--index", type=int, default=int(os.getenv("SLURM_ARRAY_TASK_ID", "0")))
    ns = p.parse_args()
    require(0 <= ns.index < ns.parts, "Bad partition index")
    cv2.setNumThreads(1)
    lock.verify()
    manifest = readj(src.STORE / "regions.json")
    for r in atlas.rows()[ns.index :: ns.parts]:
        process(r, manifest)


if __name__ == "__main__":
    main()
