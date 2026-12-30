"""Verify original workbook, panel, counts and source coordinates against the signed RNA study."""

import hashlib
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from arborst.common import readj, require, sha

from ..core import CACHE, OUT, ROOT, raw
from ..molecules import index
from ..perivascular.base import cells
from ..perivascular.endothelium.native import P, inside, masks
from ..prepare import workbook_row
from ..response.base import GATES, MODULES, annotate, gate_matrix, matrix
from ..tumor.matrices import M, xenium
from .base import HERE, PANEL, TARGETS, WORK, finish, tab, which

IDS = {"Rhoj": "ENSMUSG00000046768", "Cdc42": "ENSMUSG00000006699", "Rhoq": "ENSMUSG00000024143"}
MODES = ["Q20", "Q30", "nuclear", "interior", "nuclear_interior"]


def inner_pixels(mask, radius):
    # Grey-scale morphology on integer-exact floats in strips. Min=max iff the
    # full closed disk has the same identifier. Confirm against direct lookups.
    cv2.setNumThreads(1)
    require(mask.max() < 2**24, "Mask identifiers beyond exact float range")
    a = np.arange(-radius, radius + 1) ** 2
    disk = (a[:, None] + a[None, :] <= radius**2).astype("u1")
    out = np.zeros(mask.shape, bool)
    for i in range(radius, mask.shape[0] - radius, 512):
        j = min(i + 512, mask.shape[0] - radius)
        w = mask[i - radius : j + radius].astype("f4")
        eq = cv2.erode(w, disk) == cv2.dilate(w, disk)
        out[i:j, radius:-radius] = eq[radius:-radius, radius:-radius]
    return out


def inputs_for_section(name, side):
    folder, book = raw(name)
    intake = CACHE / name / "intake.json"
    evidence = OUT / name / "evidence.json"
    r = readj(intake)
    labels = workbook_row(book, name)
    require(
        sha(book) == r["workbook_sha256"]
        and labels["row"] == {"S": 8, "R": 7}[side]
        and labels["region_name"] == name,
        "Workbook or assigned region changed",
    )
    signed = {
        f: sha(folder / f)
        for f in ["gene_panel.json", "cell_feature_matrix.h5", "experiment.xenium", "cells.parquet"]
    }
    require(all(v == r["sources"][k] for k, v in signed.items()), "Raw sources changed")
    targets = readj(folder / "gene_panel.json")["payload"]["targets"]
    symbols = {t["type"]["data"]["name"] for t in targets if t["type"]["descriptor"] == "gene"}
    with h5py.File(folder / "cell_feature_matrix.h5", "r") as f:
        feat = f["matrix/features"]
        rows = feat["feature_type"].asstr()[:] == "Gene Expression"
        keyed = dict(zip(feat["name"].asstr()[:][rows], feat["id"].asstr()[:][rows], strict=True))
    require(
        set(keyed) == symbols
        and len(keyed) == 5006
        and all(keyed.get(k) == IDS[k] for k in ["Rhoj", "Cdc42"])
        and IDS["Rhoq"] not in keyed.values()
        and not {"RHOQ", "TC10", "ARHQ"} & {s.upper() for s in symbols},
        "Review gene identities",
    )
    x, meta, g = matrix(name)
    other, _, _, _ = xenium(name, g)
    c = cells(name)
    original = pd.read_parquet(folder / "cells.parquet").set_index("cell_id").loc[c.cell_id]
    require(
        c.cell_id.equals(meta.cell_id)
        and np.array_equal(c.x_um, original.x_centroid)
        and np.array_equal(c.y_um, original.y_centroid)
        and np.array_equal(c.depth, original.transcript_counts)
        and (other != x).nnz == 0
        and set(g) == symbols
        and c.cell_id.is_unique,
        "Recount disagrees",
    )
    a, sel = gate_matrix(x, g)
    require(not set(TARGETS) & set(sel), "Outcome used to call lineage")
    for key in ["base", "loose", "tight", "panel_b"]:
        z, _ = annotate(a, sel, c.depth.to_numpy(), key)
        require(np.array_equal(z, c["group" if key == "base" else key]), "RNA class changed")
    inputs = [
        intake,
        evidence,
        M / name / "receipt.json",
        OUT / "response/verification.json",
        OUT / "response/refcheck" / name / "transfer.json",
        OUT / "perivascular/verification.json",
        CACHE / "response" / name / "cells.json",
    ]
    print("Matrix, workbook and RNA gates checked", side, x.shape)
    return folder, signed | {"workbook": sha(book)}, labels["row"], inputs, x, c, g


def recount(name, side):
    folder, signatures, row_n, inputs, x, c, g = inputs_for_section(name, side)
    evidence = readj(OUT / name / "evidence.json")
    mask_file = folder / "cells.zarr.zip"
    signatures["masks"] = sha(mask_file)
    require(signatures["masks"] == evidence["native"]["segmentation_sha256"], "Mask digest")
    pitch = P["pixel_pitch_um"]
    mask, mapping, err = masks(name, c, mask_file)
    inside_grid = inner_pixels(mask, 5)
    print("Prepared native mask", mask.shape)
    data = (folder / "transcripts.parquet").read_bytes()
    signatures["transcripts"] = hashlib.sha256(data).hexdigest()
    require(signatures["transcripts"] == evidence["molecules"]["parquet_sha256"], "Changed transcripts")
    stream = pq.ParquetFile(pa.BufferReader(data))
    extras = set().union(
        *(set(v) for v in MODULES.values()), *(set(v["genes"].split()) for v in GATES.values())
    )
    extras.update(readj(HERE / "micro_plan.json")["genes"].split())
    selected = pd.Index(list(dict.fromkeys([s for s in PANEL + sorted(extras) if s in g])))
    ix = g.get_indexer(selected)
    cidx = pd.Index(c.cell_id)
    n = len(c)
    vals = {k: np.zeros((n, len(selected)), np.int32) for k in MODES}
    totals = {k: np.zeros(n, np.int64) for k in MODES}
    all_counts = {
        k: np.zeros(len(g), np.int64)
        for k in ["all", "assigned", "nuclear", "interior", "tumor", "tumor_nuclear", "tumor_interior"]
    }
    col_pos = selected.get_indexer(g)
    tumor = (c.region & c.group.eq("tumor")).to_numpy()
    cols = ["cell_id", "feature_name", "qv", "is_gene", "overlaps_nucleus", "x_location", "y_location"]
    tested = 0
    for part in stream.iter_batches(500000, columns=cols, use_threads=False):
        keep = (part["qv"].to_numpy() >= 20) & pc.fill_null(part["is_gene"], False).to_numpy(
            zero_copy_only=False
        )
        q = part.filter(keep)
        ii = index(q["cell_id"], cidx, True)
        jj = index(q["feature_name"], g)
        require((jj >= 0).all(), "Unknown target")
        all_counts["all"] += np.bincount(jj, minlength=len(g))
        active = ii >= 0
        r = q.filter(active)
        i, j = ii[active], jj[active]
        a, b = [
            np.floor(r[k + "_location"].to_numpy().astype(float) / pitch).astype("i4")
            for k in ["x", "y"]
        ]
        require(
            ((a >= 0) & (b >= 0) & (a < mask.shape[1]) & (b < mask.shape[0])).all(),
            "Coordinates out of range",
        )
        interior = (mask[b, a] == mapping[i]) & inside_grid[b, a]
        sample = np.arange(0, len(i), 997)
        _, truth = inside(mask, a[sample], b[sample], mapping[i[sample]], 5)
        require(np.array_equal(interior[sample], truth), "Failed direct disk readback")
        tested += len(sample)
        high = r["qv"].to_numpy() >= 30
        nucleus = r["overlaps_nucleus"].to_numpy() > 0
        core = high & interior
        for key, idx in [("assigned", np.ones(len(i), bool)), ("nuclear", nucleus), ("interior", core)]:
            all_counts[key] += np.bincount(j[idx], minlength=len(g))
            k = "tumor" if key == "assigned" else "tumor_" + key
            all_counts[k] += np.bincount(j[idx & tumor[i]], minlength=len(g))
        pos = col_pos[j]
        ok = pos >= 0
        for key, valid in zip(
            MODES, [np.ones(len(i), bool), high, nucleus, core, core & nucleus], strict=True
        ):
            totals[key] += np.bincount(i[valid], minlength=n)
            use = ok & valid
            np.add.at(vals[key], (i[use], pos[use]), 1)
    require(
        np.array_equal(totals["Q20"], c.depth)
        and np.array_equal(vals["Q20"], x[:, ix].toarray())
        and np.array_equal(all_counts["assigned"], np.asarray(x.sum(0)).ravel())
        and np.array_equal(all_counts["tumor"], np.asarray(x[tumor].sum(0)).ravel())
        and all_counts["all"].sum() == evidence["molecules"]["Q20"],
        "Mismatch in source molecule coverage",
    )
    for k in MODES:
        require(np.all(vals[k] <= vals["Q20"]) and (vals[k].sum(1) <= totals[k]).all(), "Feature bounds")
        c[k] = totals[k]
    print("Recounted", tested, "direct checks", {k: v.sum() for k, v in totals.items()})
    out = WORK / (side + "_native.npz")
    np.savez_compressed(out, genes=selected.to_numpy(dtype="U"), **vals)
    obs = WORK / (side + "_obs.parquet")
    c.drop(columns="cell_id").to_parquet(obs, index=False, compression="zstd")
    out_tab = tab("native_" + side, {"gene": g, **all_counts})
    source = [
        Path(__file__),
        HERE / "micro_plan.json",
        *[
            ROOT / p
            for p in [
                "yummer/prepare.py",
                "yummer/core.py",
                "yummer/native.py",
                "yummer/molecules.py",
                "yummer/tumor/matrices.py",
                "yummer/perivascular/endothelium/native.py",
                "yummer/perivascular/base.py",
                "yummer/response/base.py",
                "yummer/response/plan.json",
            ]
        ],
        *inputs,
    ]
    finish(
        "native_" + side,
        [out_tab],
        source,
        [out, obs],
        raw=signatures,
        workbook_row=row_n,
        name=name,
        near_pixels=5,
        pitch=pitch,
        direct_checks=tested,
        area_error=err,
        n_cells=n,
        regional=c.region.sum(),
        n_tumor=tumor.sum(),
        genes=len(g),
        selected=len(selected),
        n_q20=all_counts["all"].sum(),
        molecules={k: v.sum() for k, v in totals.items()},
        absent=["Rhoq"],
    )


if __name__ == "__main__":
    recount(*which())
