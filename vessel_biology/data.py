"""Inputs of the whole-atlas vessel maps: samples, cells, counts and endothelial calls for each Xenium region."""
import hashlib
from io import StringIO
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from vessel_biology.inputs import P, ROOT, folds

CACHE = ROOT / "runs/cache/vessel_biology"
ATLAS = ROOT / "runs/cache/vascular"
OUT = ROOT / "outputs/vessel_biology"
SSC = Path("/srv/disk00/xhx/lasot_external/gse312932/unpacked")
UNREADABLE = ["output-XETG00272__0056918__CE3-SKI-28-FO-2-S22-C1__20250404__123338"]  # nuclear outlines cut off at 4,096 bytes, see AMENDMENT2.md
MANIFEST = ROOT / "results/vascular/samples.tsv"


def samples():
    data = MANIFEST.read_bytes()
    if hashlib.sha256(data).hexdigest() != "904375d6dd495432714c2c7873cfc6e9235cdc48ddbd15f9e3bce3aa53fb0584":
        raise ValueError("Atlas sample list differs from the archived claude branch")
    t = data.decode("utf-8")
    s = pd.read_csv(StringIO(t), sep="\t", keep_default_na=False)
    return s[s.panel == "hAtlas_v1.1"].reset_index(drop=True)


def jobs():
    """One map per region and network set. A region holding two study donors is mapped once for each."""
    test, out = {f["test"]: f["fold"] for f in folds()}, []
    for b, g in samples().groupby("bundle", sort=True):
        if b in UNREADABLE:
            continue
        for k in sorted({test.get(d, 9) for d in g.donor}):
            out.append((b, k))
    return out + [(p.name, 9) for p in sorted(SSC.iterdir(), key=lambda p: int(p.name[3:]))]


def folder(region):
    return SSC / region if region.startswith("SSc") else P["xenium"] / region


def rows(k):
    """Atlas counts of the given cells."""
    ip = np.load(ATLAS / "indptr.npy", mmap_mode="r")
    d, i = (np.load(ATLAS / f"{n}.npy", mmap_mode="r") for n in ("data", "indices"))
    a, z = np.asarray(ip[k]), np.asarray(ip[k + 1])
    take = np.concatenate([np.arange(x, y) for x, y in zip(a, z)]) if len(k) else np.zeros(0, int)
    return sparse.csr_matrix((d[take].astype(np.int64), i[take].astype(np.int32), np.r_[0, np.cumsum(z - a)]), shape=(len(k), len(np.load(ATLAS / "genes.npy"))))


def counts(region):
    """(cell ids, genes, cell by gene). Atlas cells are those kept by the atlas's own filter."""
    genes = pd.Index(np.load(ATLAS / "genes.npy"))
    if not region.startswith("SSc"):
        c = pd.read_parquet(ATLAS / "cells.parquet", columns=["sid", "barcode"])
        k = np.flatnonzero(c.sid.isin(samples().sid[samples().bundle == region]))
        return pd.Index(c.barcode.iloc[k].astype(str)), genes, rows(k)
    with h5py.File(SSC / region / "cell_feature_matrix.h5") as h:
        m = h["matrix"]
        x = sparse.csr_matrix((m["data"][:].astype(np.int64), m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:][::-1]))
        name, ids = pd.Index(m["features/name"].asstr()[:]), pd.Index(m["barcodes"].asstr()[:])
    j = name.get_indexer(genes)
    assert (j >= 0).all() and name[j].is_unique
    x = x[:, j].tocsr()
    x.sort_indices()
    return ids, genes, x


def calls(region):
    """cell_id, score (graded) and blood, from the same classifier and formula as Method H."""
    dst = CACHE / "calls" / f"{region}.csv"
    if not dst.exists():
        from rna_review.likelihood import Caller, Matrix
        d = Caller.load(ROOT / "results/rna_review/profiles.npz")(Matrix(*counts(region)))
        from method_h_morphology.calls import C, graded
        d["score"] = graded(d.n, d.margin, d.veto)
        assert ((d.score > C["hard"]) == d.blood).all()
        # cells the atlas filtered out keep their outline in the picture, with no score, because the network was trained with every cell drawn
        every = pd.Index(pd.read_parquet(folder(region) / "cells.parquet", columns=["cell_id"]).cell_id.astype(str))
        assert d.cell_id.isin(every).all()
        d = d.set_index("cell_id").reindex(every)[["score", "blood", "n", "margin"]]
        d = d.assign(kept=d.n.notna(), blood=d.blood.eq(True), score=d.score.fillna(0), n=d.n.fillna(0).astype(int), margin=d.margin.fillna(0))
        dst.parent.mkdir(parents=True, exist_ok=True)
        d.rename_axis("cell_id").to_csv(dst)
    return dst


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    r = sorted({b for b, _ in jobs()})
    with ProcessPoolExecutor(6) as ex:
        for b, p in zip(r, ex.map(calls, r)):
            pass
    t = [(b, len(q), int(q.blood.sum())) for b in r for q in [pd.read_csv(CACHE / "calls" / f"{b}.csv")]]
    print(pd.DataFrame(t, columns=["region", "cells", "blood"]).describe().round(1).to_string())
    print(len(jobs()), "maps", len(r), "regions")
