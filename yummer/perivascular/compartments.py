"""Audit assignment of the two tumor programs and blood markers at native resolution."""

import hashlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from arborst.common import readj, require, sha, tsv

from ..core import OUT, raw
from ..molecules import index
from .base import HERE, RESULTS, WORK, prior, sample, save
from .data import PANELS, load
from .endothelium.native import inside, masks

CONFIG = readj(HERE / "coincidence.json")
PITCH = readj(HERE / "endothelium/plan.json")["pixel_pitch_um"]
PANEL = {
    "division": PANELS["division"],
    "IFN": PANELS["IFN"],
    "CXCL": ["Cxcl9", "Cxcl10"],
    "Aplnr": ["Aplnr"],
}
MODES = ("Q20", "interior", "nuclear", "non_nuclear")


def score(x):
    if x.shape[1] <= 2:
        return x.sum(1) > 0
    return (x.sum(1) >= 3) & (np.count_nonzero(x, axis=1) >= 2)


def read(name, a):
    path = WORK / name / "compartments.npz"
    z = {}
    with np.load(path) as arr:
        require(np.array_equal(arr["cell_id"], a.c.cell_id), "Cell alignment")
        genes = pd.Index(arr["genes"])
        for k, g in PANEL.items():
            ix = genes.get_indexer(g)
            require(ix.min() >= 0, "Unmeasured marker")
            for mode in MODES:
                z[k, mode] = arr[mode][:, ix]
            require(np.array_equal(z[k, "Q20"], a.x[:, a.genes.get_indexer(g)].toarray()), "Counts")
    return z, path


def extract(name):
    a = load(name)
    c = a.c
    ids = pd.Index(c.cell_id)
    f = raw(name)[0]
    parent = RESULTS / "verification.json"
    root = readj(parent)
    require(root["status"] == "verified", "Primary record missing")
    receipt = prior("replay", name)
    report = OUT / name / "evidence.json"
    evidence = readj(report)
    seg = f / "cells.zarr.zip"
    native = {"cells.zarr.zip": sha(seg)}
    require(native["cells.zarr.zip"] == evidence["native"]["segmentation_sha256"], "Masks changed")
    mask, mapping, maxerr = masks(name, c, seg)
    print("Masks aligned", mask.shape, maxerr, flush=True)
    src = (f / "transcripts.parquet").read_bytes()
    native["transcripts.parquet"] = hashlib.sha256(src).hexdigest()
    require(native["transcripts.parquet"] == evidence["molecules"]["parquet_sha256"], "RNA changed")
    data = pq.ParquetFile(pa.BufferReader(src))
    genes = pd.Index([v for lst in PANEL.values() for v in lst])
    require(genes.is_unique and ((cols := a.genes.get_indexer(genes)) >= 0).all(), "Panel changed")
    z = {mode: np.zeros((len(c), len(genes)), np.int32) for mode in MODES}
    key = ["cell_id", "feature_name", "is_gene", "qv", "overlaps_nucleus", "x_location", "y_location"]
    counts = np.zeros(len(c), np.int64)
    available = 0
    for t in data.iter_batches(500000, columns=key, use_threads=False):
        keep = (t["qv"].to_numpy() >= 20) & pc.fill_null(t["is_gene"], False).to_numpy(
            zero_copy_only=False
        )
        q = t.filter(keep)
        available += len(q)
        row = index(q["cell_id"], ids, allow_unassigned=True)
        counts += np.bincount(row[row >= 0], minlength=len(c))
        col = index(q["feature_name"], genes)
        keep = (row >= 0) & (col >= 0)
        if not keep.any():
            continue
        sel = q.filter(keep)
        i, j = row[keep], col[keep]
        x, y = [
            np.floor(sel[k + "_location"].to_numpy().astype(float) / PITCH).astype("i4")
            for k in ("x", "y")
        ]
        _, center = inside(mask, x, y, mapping[i], 5)
        nucleus = sel["overlaps_nucleus"].to_numpy() > 0
        interior = (sel["qv"].to_numpy() >= 30) & center
        np.add.at(z["Q20"], (i, j), 1)
        for mode, m in [("interior", interior), ("nuclear", nucleus), ("non_nuclear", ~nucleus)]:
            np.add.at(z[mode], (i[m], j[m]), 1)
    require(
        available == evidence["molecules"]["Q20"] and np.array_equal(counts, c.depth),
        "Raw/assigned totals",
    )
    require(
        np.array_equal(z["Q20"], a.x[:, cols].toarray())
        and np.array_equal(z["nuclear"] + z["non_nuclear"], z["Q20"])
        and (z["interior"] <= z["Q20"]).all(),
        "Feature mismatch",
    )
    path = WORK / name / "compartments.npz"
    np.savez_compressed(
        path, genes=genes.to_numpy(dtype="U"), cell_id=c.cell_id.to_numpy(dtype="U"), **z
    )
    out, _ = read(name, a)
    rows = []
    ec = WORK / "endothelium" / f"{name}_native.npz"
    key = str(ec.relative_to(HERE.parents[1]))
    audit = WORK / "audit.json"
    require(
        sha(audit) == root["restricted_audit_sha256"] and readj(audit)["cache"][key] == sha(ec),
        "Native cross-check",
    )
    vascular = (c.region & c.source).to_numpy()
    with np.load(ec) as other:
        require(np.array_equal(other["cells"], np.flatnonzero(vascular)), "Blood support")
        for mode in ["Q20", "nuclear", "interior"]:
            require(np.array_equal(other[mode][:, cols], z[mode][vascular]), "Independent EC calls")
    for side, mask in [("tumor", a.groups()["tumor"] & c.region.to_numpy()), ("blood", vascular)]:
        for k in PANEL:
            for mode in MODES:
                selected = out[k, mode][mask]
                observed = score(selected)
                if k in ("IFN", "division") and mode == "Q20":
                    require(np.array_equal(observed, a.pos[k][mask]), "Program gate failed")
                rows.append(
                    {
                        "group": side,
                        "marker": k,
                        "mode": mode,
                        "segments": mask.sum(),
                        "positive": observed.sum(),
                        "molecules": selected.sum(),
                    }
                )
    origin = RESULTS / name / "compartments.tsv"
    df = pd.DataFrame(rows)
    tsv(df, origin)
    print(df.to_string(index=False))
    save(
        "compartments",
        [origin],
        [
            *a.sources,
            report,
            parent,
            receipt,
            HERE / "coincidence.json",
            HERE / "endothelium/native.py",
            HERE / "endothelium/common.py",
            HERE / "endothelium/plan.json",
            HERE.parent / "native.py",
            HERE.parent / "molecules.py",
        ],
        name,
        [*a.cache, path, ec],
        native=native,
        Q20=int(available),
        assigned=int(counts.sum()),
        targets=len(genes),
    )


if __name__ == "__main__":
    extract(sample())
