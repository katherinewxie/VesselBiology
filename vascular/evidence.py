"""Per-section RNA evidence for Method A2 plus the frozen Method A inputs, from raw Xenium files.

Gene weights come only from atlas donors that have no registered protein. No protein is read here.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
from scipy.ndimage import gaussian_filter
from skimage.draw import polygon as fill

from .atlas import CACHE, ROOT, XENIUM, broad, genes, samples
from .markers import table

sys.path.insert(0, str(ROOT / "src"))
from arborst import xenium  # noqa: E402

DER = ROOT / "data/derived"
RAWTX = ROOT / "data/raw/steele_transcripts"
EV = CACHE / "evidence"
PAIRED = {"BK21", "BK22", "BK23", "BK27", "BK30", "BK39", "BK51", "CE3", "CE4"}
TYPES = ["BEC", "LEC", "Pericyte", "SMC", "F1", "F2", "F3", "Fib_other", "T", "Mac", "DC", "Mast", "KC", "Sweat",
         "Schwann", "Melanocyte"]


def reference_profiles():
    """Type profiles (probabilities over genes) from protein-free donors on the full panel."""
    z = np.load(CACHE / "pseudobulk.npz", allow_pickle=True)
    s = samples().set_index("sid")
    t = np.array([broad(a) for a in z["ann"]])
    sel = s[(s.cohort == "primary") & (s.exclude == "") & (s.panel == "hAtlas_v1.1") & ~s.donor.isin(PAIRED)]
    keep = np.isin(z["sid"], sel.index)
    p = {}
    for k in TYPES:
        x = pd.DataFrame(z["counts"][keep & (t == k)]).groupby(s.donor.loc[z["sid"][keep & (t == k)]].to_numpy()).sum()
        x = x.div(x.sum(1), axis=0)
        p[k] = x.mean(0).to_numpy()
    p = pd.DataFrame(p, index=genes())
    return (p + 2e-6) / (p + 2e-6).sum(), sorted(sel.donor.unique())


def weights(p):
    """Log2 ratio of blood endothelium to the strongest competitor and to the average competitor."""
    o = p.drop(columns="BEC")
    return pd.DataFrame({"max": np.log2(p.BEC / o.max(1)), "mean": np.log2(p.BEC / o.mean(1)), "p": p.BEC})


def sections():
    d = sorted(x.name for x in (DER / "registration").iterdir())
    b = {}
    for s in d:
        import json

        q = json.loads((DER / "registration" / s / "qc_summary.json").read_text())
        b[s] = (q["donor_id"], q["xenium_bundle"], q["x_origin_um"], q["y_origin_um"], q["height_um"], q["width_um"])
    return b


def raster(geoms, x0, y0, shape, values=None, out=None):
    out = np.zeros(shape, bool if values is None else np.int32) if out is None else out
    for k, g in enumerate(geoms):
        for part in shapely.get_parts(g):
            if part.geom_type != "Polygon" or part.is_empty:
                continue
            c = np.asarray(part.exterior.coords)
            r, q = fill(c[:, 1] - y0, c[:, 0] - x0, shape)
            out[r, q] = True if values is None else values[k]
    return out


def polys(path, ids=None):
    d = pd.read_parquet(path, columns=["cell_id", "vertex_x", "vertex_y", "label_id"])
    k = d.label_id.to_numpy()
    cut = np.flatnonzero(np.r_[True, (k[1:] != k[:-1]) | (d.cell_id.to_numpy()[1:] != d.cell_id.to_numpy()[:-1])])
    n = np.diff(np.r_[cut, len(d)])
    ok = n >= 4
    xy = d[["vertex_x", "vertex_y"]].to_numpy(float)
    ring = np.repeat(np.arange(len(cut)), n)
    m = ok[ring]
    ren = np.cumsum(ok) - 1
    g = shapely.polygons(shapely.linearrings(xy[m], indices=ren[ring[m]]))
    bad = ~shapely.is_valid(g)
    g[bad] = shapely.make_valid(g[bad])
    r = pd.DataFrame({"cell_id": d.cell_id.to_numpy()[cut][ok], "geometry": g})
    return r


def run(a):
    s, (donor, bundle, x0, y0, H, W) = a
    G = genes()
    P, _ = reference_profiles()
    w = weights(P)
    t = pq.read_table(RAWTX / bundle / "transcripts.parquet",
                      columns=["cell_id", "feature_name", "x_location", "y_location", "qv", "is_gene"])
    q = t["qv"].to_numpy() >= 20
    q &= t["is_gene"].to_numpy(zero_copy_only=False)
    x, y = t["x_location"].to_numpy()[q] - x0, t["y_location"].to_numpy()[q] - y0
    f = t["feature_name"].combine_chunks().dictionary_encode()
    names = np.array(f.dictionary.to_pylist())
    code = f.indices.to_numpy()[q]
    c = t["cell_id"].combine_chunks().dictionary_encode()
    cid = np.array(c.dictionary.to_pylist())
    cc = c.indices.to_numpy()[q]
    gi = pd.Index(G).get_indexer(names)
    del t
    inb = (x >= 0) & (y >= 0) & (x < W - 1) & (y < H - 1)
    px = np.rint(y[inb]).astype(np.int64) * W + np.rint(x[inb]).astype(np.int64)
    g = gi[code[inb]]
    wm = np.where(gi >= 0, w["max"].to_numpy()[gi], 0)[code[inb]]
    wa = np.where(gi >= 0, w["mean"].to_numpy()[gi], 0)[code[inb]]
    maps = {}
    spec = wm > 1.0
    maps["specific"] = np.bincount(px[spec], wm[spec], H * W)
    maps["llr"] = np.bincount(px, np.clip(wa, -3, 4), H * W)
    maps["total"] = np.bincount(px, minlength=H * W)
    for k in ("PECAM1", "CDH5", "CLDN5"):
        maps[k] = np.bincount(px[(names[code[inb]] == k)], minlength=H * W)
    maps = {k: v.reshape(H, W).astype(np.float32) for k, v in maps.items()}
    cells = polys(XENIUM / bundle / "cell_boundaries.parquet")
    meta = pd.read_parquet(XENIUM / bundle / "cells.parquet", columns=["cell_id", "x_centroid", "y_centroid"])
    cells = cells.merge(meta, on="cell_id")
    ix = pd.Index(cells.cell_id).get_indexer(cid)[cc]
    ok = ix >= 0
    need = sorted(set(xenium.STREAM) | set(xenium.ENDOTHELIAL) | set(xenium.BLOOD) | set(xenium.LYMPH))
    ni = pd.Index(need).get_indexer(names)[code]
    k = ok & (ni >= 0)
    cnt = np.zeros((len(cells), len(need)), np.int32)
    np.add.at(cnt, (ix[k], ni[k]), 1)
    cells["call"] = xenium.marker_calls(pd.DataFrame(cnt, columns=need))
    lp = np.log(P.to_numpy())
    ll = np.zeros((len(cells), len(TYPES)))
    k = ok & (gi[code] >= 0)
    for j in range(len(TYPES)):
        ll[:, j] = np.bincount(ix[k], lp[gi[code[k]], j], len(cells))
    n = np.bincount(ix[ok], minlength=len(cells))
    cells["n"] = n
    cells[["ll_" + a for a in TYPES]] = ll.astype(np.float32)
    nuc = polys(XENIUM / bundle / "nucleus_boundaries.parquet")
    EV.mkdir(parents=True, exist_ok=True)
    np.savez(EV / f"{s}.npz", **maps)
    for name, d in (("cells", cells), ("nuclei", nuc)):
        d = d.copy()
        d["geometry"] = shapely.to_wkb(d.geometry.to_numpy())
        d.to_parquet(EV / f"{s}.{name}.parquet")
    return s, donor, len(cells), int(q.sum()), cells.call.value_counts().to_dict()


if __name__ == "__main__":
    with ProcessPoolExecutor(12) as ex:
        for r in ex.map(run, sections().items()):
            print(*r, flush=True)
