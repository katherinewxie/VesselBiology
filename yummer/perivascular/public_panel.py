"""Harmonize expression and centroid measurements with the public YUMMER size series."""

import os

import h5py
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy import sparse
from scipy.spatial import cKDTree

from arborst.common import readj, require, sha, tsv, writej

from ..core import SAMPLES, private
from ..response.base import columns, sign
from .base import HERE, RESPONSE, SIDES
from .data import load
from .public_fetch import ACCESSIONS, DATA, OUTPUT, inventory

PANELS = {
    "endo": "Cdh5 Pecam1 Kdr Tek Tie1 Esam Clec14a Flt1",
    "vascular_anchor": "Pecam1 Cdh5",
    "Prox1": "Prox1",
    "Flt4": "Flt4",
    "Pdpn": "Pdpn",
    "Ptprc": "Ptprc",
    "T": "Cd3d Cd3e Cd3g Lck Cd2 Cd5 Cd6",
    "T_anchor": "Cd3d Cd3e Cd3g",
    "CD8": "Cd8a Cd8b1",
    "immune": "Ptprc Adgre1 Csf1r Cd68 Cd3d Cd3e Cd3g Ms4a1 Cd79a Itgam Fcgr1",
    "myeloid": "Adgre1 Csf1r Cd68 Itgam Fcgr1",
    "matrix": "Col1a1 Col1a2 Col14a1 Pdgfra Sfrp2",
    "proliferation": "Mki67 Cdk1",
    "cycling": "Mki67 Cdk1 Top2a Foxm1",
    "CXCL": "Cxcl9 Cxcl10",
    "adhesion": "Icam1 Vcam1 Sele Selp",
    "mural": "Pdgfrb Des Tagln",
}
EFFECTS = {
    "ec": "Aplnr Apln Angpt2 CXCL Cxcl9 Cxcl10 adhesion Icam1 Vcam1 proliferation Ccl2",
    "other": "proliferation cycling Mki67 Cdk1 Ccl2 Ccl3 CXCL Vegfa Cd274",
    "non_immune": "proliferation cycling Mki67 Cdk1 Ccl2 Ccl3 CXCL Vegfa Cd274",
    "myeloid": "Ccr2 Ccl3 Ccl2 CXCL Mmp12",
    "all": "proliferation cycling Mki67 Ccl2 Ccl3 CXCL Vegfa Aplnr Icam1 Cd274 mural",
}
for k in EFFECTS.values():
    for gene in k.split():
        PANELS.setdefault(gene, gene)


def paired_x(gsm):
    m = inventory(gsm)
    record = readj(DATA / (gsm + ".json"))
    frozen = readj(HERE / "public_hashes.json")
    files = [DATA / k for k in m["files"]]
    require(
        all(record[k] == m[k] for k in m)
        and all(sha(f) == frozen[f.name] == record["hashes"][f.name] for f in files),
        "Changed public file",
    )
    f, csv = files
    with h5py.File(f) as h:
        a = h["matrix"]
        ids = pd.Index(a["barcodes"].asstr()[:])
        pick = a["features/feature_type"].asstr()[:] == "Gene Expression"
        symbols = pd.Index(a["features/name"].asstr()[:][pick])
        x = sparse.csr_matrix(
            (a["data"][:].astype("i4"), a["indices"][:], a["indptr"][:]),
            shape=tuple(a["shape"][:][::-1]),
        )[:, pick]
    obs = pd.read_csv(csv).set_index("cell_id", verify_integrity=True)
    require(len(obs) == len(ids) and ids.is_unique and obs.index.isin(ids).all(), "ID mismatch")
    c = obs.loc[ids]
    require(
        np.array_equal(c.transcript_counts, np.asarray(x.sum(1)).ravel()) and x.min() >= 0,
        "GEO RNA alignment",
    )
    require(symbols.is_unique and len(symbols) == 407, "Review public marker panel")
    xy = c[["x_centroid", "y_centroid"]].to_numpy()
    require(np.isfinite(xy).all(), "Missing coordinates")
    return m, x, symbols, xy, files


def inputs(i):
    shared = RESPONSE / "screen.tsv"
    genes = set(pd.read_csv(shared, sep="\t", usecols=["gene"]).gene)
    public = i < len(ACCESSIONS)
    src = [
        shared,
        HERE / "public_design.json",
        HERE / "public_panel.py",
        HERE / "public_fetch.py",
        HERE / "public_hashes.json",
    ]
    m, x, panel, xy, cache = paired_x(ACCESSIONS[i] if public else ACCESSIONS[0])
    selection = pd.Index(sorted(genes & set(panel)))
    require(len(selection) == 274, "Unexpected gene intersection")
    if public:
        region = whole = np.ones(len(xy), dtype=bool)
        title = m["gsm"]
        label, slide = m["size"], m["slide"]
    else:
        name = SAMPLES[i - len(ACCESSIONS)]
        a = load(name)
        x, panel = a.x, a.genes
        xy = a.c[["x_um", "y_um"]].to_numpy()
        region = a.c.region.to_numpy()
        whole = a.c.main.to_numpy()
        title = label = SIDES[name]
        slide = "0120633"
        src.extend(a.sources)
        cache.extend(a.cache)
    x = x[:, columns(panel, selection)]
    return title, label, slide, xy, region, whole, x, selection, src, cache


def get_counts(x, panel):
    total = np.asarray(x.sum(1)).ravel().astype("i8")
    z = {}
    for key, lst in PANELS.items():
        a = x[:, columns(panel, lst.split())].toarray()
        z[key] = a.sum(1)
        if a.shape[1] > 1:
            z[key + "_genes"] = (a > 0).sum(1)
    return z, total


def group_calls(z, strict):
    def test(k):
        return (z[k] >= 3) & (z[k + "_genes"] >= 2)

    ec = test("endo") & (z["vascular_anchor"] > 0)
    if strict:
        ec &= (
            (z["endo_genes"] >= 3)
            & (z["Prox1"] == 0)
            & ~((z["Flt4"] > 0) & (z["Pdpn"] > 0))
            & ~test("immune")
        )
    t = test("T") & (z["T_anchor"] > 0) & ~ec
    immune = test("immune") | t | test("myeloid") | (z["Ptprc"] > 0)
    return {
        "all": np.ones_like(t),
        "ec": ec,
        "T": t,
        "CD8_T": t & (z["CD8"] > 0),
        "myeloid": test("myeloid") & ~ec,
        "other": ~ec,
        "non_immune": ~(ec | immune | test("matrix")),
    }


def components(xy):
    pts = (xy - xy.min(axis=0)) // 20
    x, y = pts.astype(int).T
    grid = np.zeros((y.max() + 1, x.max() + 1), bool)
    grid[y, x] = True
    lab, _ = ndi.label(grid, np.ones((3, 3)))
    ids = lab[y, x]
    return np.bincount(ids)[ids], ids


def analyze(i):
    private(OUTPUT)
    title, label, slide, xy, region, whole, x, panel, src, cache = inputs(i)
    z, lib = get_counts(x, panel)
    amount, comp = components(xy)
    print(title, len(xy), region.sum(), np.median(lib[region]), len(np.unique(comp[amount >= 1500])))
    rows = []
    for case in ["base", "strict", "offset", "large_components", "common_depth", "high_call"]:
        cats = group_calls(z, case == "strict")
        anchors = whole & cats["ec"]
        require(anchors.sum() > 10, "Too few landmarks")
        d = cKDTree(xy[anchors]).query(xy)[0]
        sample = region.copy()
        if case == "large_components":
            sample &= amount >= 1500
        if case == "common_depth":
            sample &= (lib >= 15) & (lib <= 80)
        if case == "high_call":
            sample &= lib >= 10
        near, outer = (d <= 25), (d > 50) & (d <= 100)
        if case == "offset":
            near, outer = (d > 10) & (d <= 35), (d > 60) & (d <= 110)
        for key, mask in [("region", sample), ("near", sample & near), ("outer", sample & outer)]:
            for target, flag in cats.items():
                keep = mask & flag
                n = keep.sum()
                den = lib[keep].sum()
                tag = {
                    "gsm": title,
                    "size": label,
                    "slide": slide,
                    "case": case,
                    "band": key,
                    "group": target,
                    "cells": int(n),
                    "region_cells": int(mask.sum()),
                    "shared_molecules": int(den),
                    "median_um": float(np.median(d[keep])) if n else None,
                    "per1000": 1e3 * n / mask.sum() if mask.sum() else None,
                }
                rows.append(dict(**tag, marker="frequency", value=tag["per1000"]))
                if target not in EFFECTS or (target == "ec" and key != "region"):
                    continue
                for marker in EFFECTS[target].split():
                    val = z[marker][keep]
                    rows.append(
                        dict(
                            **tag,
                            marker=marker,
                            value=1e4 * val.sum() / den if den else None,
                            count=int(val.sum()),
                            detected=int((val > 0).sum()),
                            per_cell=val.mean() if n else None,
                            positive=100 * (val > 0).mean() if n else None,
                        )
                    )
    p = OUTPUT / (title + ".tsv")
    tsv(pd.DataFrame(rows), p)
    record = {
        "status": "verified",
        "sample": title,
        "job": os.getenv("SLURM_JOB_ID"),
        "region": int(region.sum()),
        "total": len(region),
        "common": panel.tolist(),
        "library": int(lib[region].sum()),
        "depth": float(np.median(lib[region])),
        "large_islands": len(np.unique(comp[amount >= 1500])),
        "covered": float(np.mean(amount[region] >= 1500)),
        "inputs": sign(src),
        "files": sign([p]),
        "cache": sign(cache),
    }
    writej(OUTPUT / (title + ".json"), record)


if __name__ == "__main__":
    analyze(int(os.environ["SLURM_ARRAY_TASK_ID"]))
