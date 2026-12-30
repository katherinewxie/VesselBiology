"""Reopen vendor counts and rebuild primary measurements without using cell-state caches."""

import base64

import cv2
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix
from scipy.spatial import cKDTree

from arborst.common import readj, require, sha, writej

from ..core import CACHE, OUT, raw
from .base import HERE, RESULTS, WORK, prior, sample, save

NAMES = ["near", "middle", "outer", "distal"]


def vendor(name):
    folder = raw(name)[0]
    files = ["cell_feature_matrix.h5", "cells.parquet"]
    hashes = {k: sha(folder / k) for k in files}
    manifest = CACHE / name / "intake.json"
    require(
        sha(manifest) == readj(OUT / name / "evidence.json")["input_sha256"]
        and all(v == readj(manifest)["sources"][k] for k, v in hashes.items()),
        "Changed vendor files",
    )
    with h5py.File(folder / files[0]) as handle:
        h = handle["matrix"]
        ids = pd.Index(h["barcodes"].asstr()[:])
        select = h["features/feature_type"].asstr()[:] == "Gene Expression"
        symbols = pd.Index(h["features/name"].asstr()[:][select])
        full = csc_matrix(
            (h["data"][:].astype("i4"), h["indices"][:], h["indptr"][:]), shape=tuple(h["shape"][:])
        )
    x = full[select].T.tocsr()
    c = pd.read_parquet(folder / files[1]).set_index("cell_id", verify_integrity=True).loc[ids]
    require(
        ids.is_unique
        and len(symbols) == 5006
        and symbols.is_unique
        and np.array_equal(np.asarray(x.sum(1)).ravel(), c.transcript_counts),
        "RNA order",
    )
    territory = OUT / "tumor" / name / "territory_groups.csv"
    require(
        sha(territory)
        == readj(OUT / "tumor/verification.json")["local"][name + "/territory_groups.csv"],
        "Territory changed",
    )
    c["keep"] = (
        pd.read_csv(territory)
        .set_index("cell_id", verify_integrity=True)
        .loc[ids, "group"]
        .eq("Tumor-rich territory")
    )
    return c, x, symbols, [manifest, territory], hashes


def distance(name, c):
    cv2.setNumThreads(1)
    fs = [
        CACHE / name / "support.npz",
        OUT / "tumor" / name / "regions.npz",
        OUT / name / "base/maps.npz",
    ]
    with np.load(fs[0]) as a, np.load(fs[1]) as b, np.load(fs[2]) as z:
        mask = a["main"]
        i = np.arange(mask.shape[0]) // 25
        j = np.arange(mask.shape[1]) // 25
        keep = mask & b["main"][np.ix_(i, j)]
        wall = z["ids"] > 0
    pts = c[["y_centroid", "x_centroid"]].to_numpy().astype(int)
    require(np.array_equal(keep[tuple(pts.T)], c.keep), "Territory expansion")
    dist = cv2.distanceTransform((~wall).astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    sq = np.rint(dist.astype(float) ** 2)
    cat = (sq > 625).astype("u1") + (sq > 2500) + (sq > 10000)
    nearest, _ = cKDTree(np.argwhere(wall)).query(pts)
    require(np.array_equal(np.rint(nearest**2), sq[tuple(pts.T)]), "Nearest pixels")
    with np.load(WORK / name / "distance.npz") as cached:
        require(np.array_equal(cached["base"], nearest), "Numerical distance")
    c["band"] = cat[tuple(pts.T)]
    areas = np.bincount(cat[keep], minlength=4)
    preview = readj(RESULTS / name / "pixels.json")
    raw_rle = np.frombuffer(base64.b64decode(preview["rle"], validate=True), dtype=np.uint8)
    plane = np.repeat(raw_rle >> 5, (raw_rle & 31) + 1).reshape(preview["height"], preview["width"])
    expected = mask.astype("u1")
    expected[keep] = 5 - cat[keep]
    expected[wall & keep] = 6
    actual = np.zeros_like(plane)
    for q in range(4):
        for r in range(4):
            z = expected[q::4, r::4]
            block = actual[: z.shape[0], : z.shape[1]]
            np.maximum(block, z, out=block)
    require(np.array_equal(np.minimum(plane, 6), actual), "Distance map display")
    return areas, fs + [WORK / name / "distance.npz"], int(plane.size)


def labels(c, x, symbols, plan):
    def extract(keys):
        ix = symbols.get_indexer(keys)
        require((ix >= 0).all(), "Missing genes")
        return x[:, ix].toarray().astype("i4")

    depth = c.transcript_counts.to_numpy()
    hit = {}
    for k, rule in plan["gates"].items():
        a = extract(rule["genes"].split())
        n = a.sum(1)
        hit[k] = (
            ((a > 0).sum(1) >= 2)
            & (n >= 3)
            & (10000 * n >= rule["per10k"] * depth)
            & (extract(rule["anchor"].split()).sum(1) > 0)
        )
    hit["NK"] &= ~hit["T"]
    ng = sum(v.astype(int) for v in hit.values())
    sel = {k: (ng == 1) & v for k, v in hit.items()}
    sel.update(
        mixed=ng >= 2,
        has_T=hit["T"],
        has_myeloid=hit["myeloid"],
        T_M=hit["T"] & hit["myeloid"],
        T_noM=hit["T"] & ~hit["myeloid"],
        segment=ng >= 0,
        all=ng >= 0,
    )
    values = {}
    calls = {}

    def gene(k):
        if k == "joint":
            return None, calls["division"] & calls["IFN"]
        if k not in values:
            a = extract(plan["modules"].get(k, k).split())
            values[k] = a.sum(1)
            calls[k] = (
                ((a > 0).sum(1) >= 2) & (values[k] >= 3)
                if k in ("IFN", "division", "glycolysis_hypoxia")
                else values[k] > 0
            )
        return values[k], calls[k]

    for mark in ("division", "IFN", "Ccr2", "CD8", "Igf2bp1"):
        gene(mark)
    sel.update(
        CD8_T=hit["T"] & calls["CD8"],
        T_all_CD8=calls["CD8"],
        CCR2_M=sel["myeloid"] & calls["Ccr2"],
        IFN_cycle=sel["tumor"] & gene("joint")[1],
        Igf2bp1_tumor=sel["tumor"] & calls["Igf2bp1"],
    )
    return sel, gene, depth


def table_check(name, c, x, symbols, plan, areas):
    out = RESULTS / name
    sel, gene, depth = labels(c, x, symbols, plan)
    mask = c.keep.to_numpy()
    band = c.band.to_numpy()
    table = pd.read_csv(out / "bands.tsv", sep="\t").query("case=='base'")
    checked = 0
    for r in table.itertuples():
        if r.marker.endswith("_guard"):
            continue
        j = NAMES.index(r.band)
        keep = mask & sel[r.group] & (band == j)
        n = int(keep.sum())
        if r.unit in ("density", "fraction"):
            y = (sel[r.marker] & keep).sum()
            z = n if r.unit == "fraction" else areas[j]
        elif r.unit == "pct":
            y = gene(r.marker)[1][keep].sum()
            z = n
        else:
            y = gene(r.marker)[0][keep].sum()
            z = depth[keep].sum()
        require((r.n, r.y, r.z, r.area_um2) == (n, y, z, areas[j]), f"Band inputs {r}")
        checked += 1
    panel = pd.read_csv(out / "panel.tsv", sep="\t")
    for k in ("tumor", "all", "myeloid"):
        q = panel[panel.group == k].set_index("gene", verify_integrity=True).loc[symbols]
        for j in (0, 2):
            y = np.asarray(x[mask & sel[k] & (band == j)].sum(0)).ravel()
            require(np.array_equal(q[NAMES[j] + "_count"], y), "Screen counts")
    loc = pd.read_csv(out / "local.tsv", sep="\t").query(
        "case=='primary' and group=='tumor' and unit in ('pct','RNA')"
    )
    excluded = readj(out / "local.json")["background_excluded"]
    ids = symbols.get_indexer(excluded)
    require((ids >= 0).all(), "Unknown gene")
    bg = depth - np.asarray(x[:, ids].sum(1)).ravel()
    sample = mask & sel["tumor"] & (bg >= 50) & np.isin(band, [0, 2])
    pairs = pd.DataFrame(
        {
            "x": c.x_centroid.to_numpy().astype(float) // 200,
            "y": c.y_centroid.to_numpy().astype(float) // 200,
            "b": bg // 100,
            "j": band,
            "depth": depth,
            "n": 1,
        }
    )
    for r in loc.itertuples():
        pairs[r.marker + r.unit] = np.asarray(gene(r.marker)[int(r.unit == "pct")], dtype=int)
    sums = pairs[sample].groupby(["x", "y", "b", "j"]).sum().unstack("j").dropna()
    weight = 1 / (1 / sums["n", 0] + 1 / sums["n", 2])
    for r in loc.itertuples():
        factor = 100 if r.unit == "pct" else 1e4
        for j in [0, 2]:
            den = sums["n" if r.unit == "pct" else "depth", j]
            rate = np.average(sums[r.marker + r.unit, j] / den, weights=weight)
            require(
                np.isclose(factor * rate, getattr(r, NAMES[j]), rtol=1e-10, atol=1e-9),
                f"Local check {r.marker} {r.unit}",
            )
    return {
        "band_counts": checked,
        "gene_counts": 6 * len(symbols),
        "local_rates": 2 * len(loc),
        "strata": len(sums),
        "molecules": int(depth[mask].sum()),
    }


def run(name):
    records = [
        prior(k, name) for k in ("geometry", "measure", "atlas", "local", "expression", "contacts")
    ]
    c, x, genes, cache, native = vendor(name)
    areas, files, pixels = distance(name, c)
    p = HERE.parent / "response/plan.json"
    report = table_check(name, c, x, genes, readj(p), areas)
    results = dict(
        **report,
        native=native,
        area=areas.tolist(),
        pixels=pixels,
        cells=len(c),
        included=int(c.keep.sum()),
    )
    print(name, results)
    path = RESULTS / name / "recount.json"
    writej(path, results)
    save("replay", [path], [*records, p, HERE.parent / "core.py"], name, [*cache, *files], native=native)


if __name__ == "__main__":
    run(sample())
