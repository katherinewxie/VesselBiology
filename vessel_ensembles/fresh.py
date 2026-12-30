"""GSE347614 (normal skin and cutaneous lupus, paraffin, 5,001 genes), laid out as the other cohorts. File handling only.

python -m vessel_ensembles.fresh download          raw archives, checked against the size on the server, resumable
python -m vessel_ensembles.fresh unpack            known members only, each sample into its own folder
python -m vessel_ensembles.fresh prepare           counts, endothelial calls and the DAPI page
<torch python> -m vessel_ensembles.fresh maps      Method H final networks, unchanged settings (one GPU)
python -m vessel_ensembles.fresh measure           cells, vessels and arcs with vessel_biology.measure
"""
import argparse
import re
import subprocess
import sys
import tarfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .load import SCLE, genes

RAW = SCLE / "raw"
SAMPLES = {"irAE-SCLE1": "GSM10057546", "irAE-SCLE2": "GSM10057547", "SCLE1": "GSM10057548", "SCLE2": "GSM10057549", "SCLE3": "GSM10057550", "NS1": "GSM10057551", "NS2": "GSM10057552", "NS3": "GSM10057553", "NS4": "GSM10057554"}
FILES = ["cell_boundaries.parquet", "nucleus_boundaries.parquet", "cells.parquet", "cell_feature_matrix.h5", "morphology.ome.tif", "morphology_focus.ome.tif", "experiment.xenium", "gene_panel.json"]
PIXEL = .2125


def url(s):
    g = SAMPLES[s]
    return f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{g[:-3]}nnn/{g}/suppl/{g}_{s}_processed_data_files.tar.gz"


def size(s):
    with urllib.request.urlopen(urllib.request.Request(url(s), method="HEAD"), timeout=60) as r:
        return int(r.headers["Content-Length"])


def download(s):
    dst, n = RAW / f"{s}.tar.gz", size(s)
    if not dst.exists() or dst.stat().st_size != n:
        subprocess.run(["curl", "-sS", "--fail", "--retry", "5", "-C", "-", "-o", str(dst), url(s)], check=True)
    assert dst.stat().st_size == n, (s, dst.stat().st_size, n)
    return s, n


def unpack(s):
    dst = SCLE / "bundles" / s
    dst.mkdir(parents=True, exist_ok=True)
    with tarfile.open(RAW / f"{s}.tar.gz") as t:
        for m in t:
            n = next((f for f in FILES if m.isfile() and re.search(rf"(^|[/_]){re.escape(f)}(\.gz)?$", m.name)), None)
            if n and not (dst / n).exists():
                src = t.extractfile(m)
                if m.name.endswith(".gz"):
                    import gzip
                    src = gzip.open(src)
                tmp = dst / (n + ".part")
                with open(tmp, "wb") as o:
                    while q := src.read(1 << 24):
                        o.write(q)
                tmp.rename(dst / n)
    return s, sorted(p.name for p in dst.iterdir())


def prepare(s):
    import h5py
    import tifffile
    from scipy import sparse

    from method_h_morphology.calls import C, graded
    from rna_review.likelihood import Caller, Matrix
    from vessel_biology.data import ROOT
    f = SCLE / "bundles" / s
    if (SCLE / "dapi" / f"{s}.npy").exists():  # written last
        return
    with h5py.File(f / "cell_feature_matrix.h5") as h:
        m = h["matrix"]
        x = sparse.csr_matrix((m["data"][:].astype(np.int64), m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:][::-1]))
        name, ids = pd.Index(m["features/name"].asstr()[:]), pd.Index(m["barcodes"].asstr()[:])
    j = name.get_indexer(genes())
    assert name[j[j >= 0]].is_unique
    lost = list(genes()[j < 0])
    x = sparse.hstack([x, sparse.csr_matrix((x.shape[0], 1), dtype=np.int64)]).tocsr()[:, np.where(j < 0, x.shape[1], j)].tocsr()  # an absent gene is an empty column
    x.sort_indices()
    for d in ("counts", "calls", "dapi"):
        (SCLE / d).mkdir(exist_ok=True)
    sparse.save_npz(SCLE / "counts" / f"{s}.npz", x)
    q = Caller.load(ROOT / "results/rna_review/profiles.npz")(Matrix(ids, genes(), x))
    q["score"] = graded(q.n, q.margin, q.veto)
    every = pd.Index(pd.read_parquet(f / "cells.parquet", columns=["cell_id"]).cell_id.astype(str))
    q = q.set_index("cell_id").reindex(every)[["score", "blood", "n", "margin"]]
    q = q.assign(kept=q.n.notna(), blood=q.blood.eq(True), score=q.score.fillna(0), n=q.n.fillna(0).astype(int), margin=q.margin.fillna(0))
    q.rename_axis("cell_id").to_csv(SCLE / "calls" / f"{s}.csv")
    p = next(f / n for n in ("morphology_focus.ome.tif", "morphology.ome.tif") if (f / n).exists())
    with tifffile.TiffFile(p, is_ome=False) as t:  # a stack is reduced to its brightest plane at each pixel, as in a focus image
        page = [g for g in t.pages if g.shape == t.pages[0].shape]
        a = page[0].asarray(maxworkers=4)
        for g in page[1:]:
            np.maximum(a, g.asarray(maxworkers=4), out=a)
    np.save(SCLE / "dapi" / f"{s}.part.npy", a)
    (SCLE / "dapi" / f"{s}.part.npy").rename(SCLE / "dapi" / f"{s}.npy")
    return s, len(ids), int(np.median(np.asarray(x.sum(1)).ravel())), int(q.blood.sum()), len(page), a.shape, lost


def maps():
    from method_h_morphology.metrics import masks
    from method_h_morphology import predict as PR
    from method_h_morphology import train as TR
    from vessel_biology.maps import setting
    w, thr, views = setting(9)
    (SCLE / "maps").mkdir(exist_ok=True)
    for s in SAMPLES:
        out, f = SCLE / "maps" / f"{s}.9.npz", SCLE / "bundles" / s
        if out.exists() or not (SCLE / "dapi" / f"{s}.npy").exists():
            continue
        a = argparse.Namespace(dapi=str(SCLE / "dapi" / f"{s}.npy"), um=PIXEL, cells=str(f / "cell_boundaries.parquet"), nuclei=str(f / "nucleus_boundaries.parquet"), calls=str(SCLE / "calls" / f"{s}.csv"), x0=0.0, y0=0.0)
        data = object.__new__(TR.Data)
        data.s = {"new": PR.read_new(a)}
        data.restrict(["new"])
        p = PR.section(PR.load(w), data, "new", spread=True, views=views)
        wall, lumen, inst = masks(p[:4], thr)
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, wall=wall, lumen=lumen, instance=inst.astype(np.int32), cell=data.s["new"]["cell"], spread=p[4], threshold=thr)
        tmp.rename(out)
        print(s, "vessels", int(inst.max()), flush=True)


def measure(s):
    """vessel_biology.measure.one with the paths of this cohort."""
    from scipy import sparse

    from vessel_biology import measure as ME
    x = sparse.load_npz(SCLE / "counts" / f"{s}.npz")
    import h5py
    with h5py.File(SCLE / "bundles" / s / "cell_feature_matrix.h5") as h:
        ids = pd.Index(h["matrix/barcodes"].asstr()[:])
    ME.CACHE, ME.folder, ME.counts = SCLE, lambda b: SCLE / "bundles" / b, lambda b: (ids, genes(), x)
    kinds = ME.types
    ME.types = lambda b, *a: kinds("SSc", *a)  # labels of the RNA classifier only, as in GSE312932
    return ME.one((s, 9))


if __name__ == "__main__":
    how = sys.argv[1]
    for d in ("raw", "bundles", "tables"):
        (SCLE / d).mkdir(parents=True, exist_ok=True)
    if how == "maps":
        maps()
    else:
        pool = ThreadPoolExecutor(4) if how == "download" else ProcessPoolExecutor(3 if how == "prepare" else 5)
        with pool as ex:
            for r in ex.map(dict(download=download, unpack=unpack, prepare=prepare, measure=measure)[how], SAMPLES):
                print(*r if r else ("done before",), flush=True)
