"""Check every primary Q20 assignment and retabulate the overlap-with-nucleus subset.

The geometric flag belongs to the supplied segmentation. This more selective
readout can reduce boundary mixing but cannot establish the cell of origin.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import sparse

from arborst import acquire
from arborst.common import now, readj, require, sha, writej
from rna_review.likelihood import native

from . import atlas, groups, lock, regions
from . import sources as src

DIR = src.CACHE / "nuclei"
COLS = ["cell_id", "feature_name", "qv", "overlaps_nucleus"]


def recount(path, matrix):
    """Recount *all* measured genes on the native panel before atlas filtering."""
    summed = sparse.csr_matrix(matrix.x.shape, dtype=np.int32)
    inner = summed.copy()
    q20 = unassigned = 0
    file = pq.ParquetFile(path)
    flags = ["is_gene"] if "is_gene" in file.schema_arrow.names else []
    for batch in file.iter_batches(500000, columns=COLS + flags, use_threads=False):
        keys = pc.dictionary_encode(batch["cell_id"])
        features = pc.dictionary_encode(batch["feature_name"])
        require(
            not (keys.null_count or features.null_count or batch["overlaps_nucleus"].null_count),
            "Missing molecule fields",
        )
        gene = matrix.genes.get_indexer(features.dictionary.to_pylist())[features.indices.to_numpy()]
        keep = batch["qv"].to_numpy() >= 20
        if flags:
            annotated = pc.fill_null(batch["is_gene"], False).to_numpy(zero_copy_only=False)
            require(
                np.array_equal((gene >= 0) & keep, annotated & keep),
                "Gene flag does not match measured panel",
            )
        keep &= gene >= 0
        cid = keys.dictionary.to_pylist()
        rows = keys.indices.to_numpy()[keep]
        owner = matrix.cells.get_indexer(cid)[rows]
        valid = owner >= 0
        overlap = batch["overlaps_nucleus"].to_numpy()[keep]
        require(
            all(cid[j] == "UNASSIGNED" for j in np.unique(rows[~valid]))
            and np.isin(overlap, [0, 1]).all(),
            "Invalid molecule label",
        )
        q20 += len(owner)
        unassigned += int((~valid).sum())
        where = owner[valid], gene[keep][valid]
        summed += sparse.csr_matrix((np.ones(valid.sum(), np.int32), where), shape=summed.shape)
        inner += sparse.csr_matrix((overlap[valid].astype(np.int32), where), shape=inner.shape)
    inner.eliminate_zeros()
    require(
        (summed != matrix.x).nnz == 0
        and int(summed.sum()) == q20 - unassigned
        and (inner > summed).nnz == 0,
        "Completed molecule recount differs from native matrix",
    )
    return inner, {
        "q20": q20,
        "assigned": q20 - unassigned,
        "unassigned": unassigned,
        "inner": int(inner.sum()),
        "native_cells": len(matrix.cells),
        "genes": len(matrix.genes),
        "gene_flag": bool(flags),
        "mismatches": 0,
    }


def bundles():
    return sorted({r["bundle"] for r in atlas.rows() if r["cohort"] == "primary"})


def run(idx):
    os.umask(0o077)
    lock.verify()
    b = bundles()[idx]
    path = src.path(b, src.TX)
    rec = readj(acquire.receipt(path))
    regions.checked(path, {str(path): rec})
    file = regions.checked(src.path(b, src.MATRIX), readj(src.STORE / "regions.json"))
    a = native(file)
    inner, qc = recount(path, a)
    measured = atlas.genes()
    j = a.genes.get_indexer(measured)
    k = a.genes.get_indexer(groups.INDIVIDUAL)
    require(j.min() >= 0 and set(k).issubset(j), "Unknown shared genes")
    qc.update(
        job=os.getenv("SLURM_ARRAY_JOB_ID"),
        matrix=sha(file),
        transcripts=rec["sha256"],
        code=sha(Path(__file__)),
        data={},
    )
    DIR.mkdir(parents=True, exist_ok=True)
    for r in atlas.rows():
        if r["cohort"] != "primary" or r["bundle"] != b:
            continue
        sid = r["sid"]
        c = pd.read_parquet(
            regions.DATA / str(sid) / "cells.parquet",
            columns=["row", "cell_id", "total", *groups.INDIVIDUAL],
        )
        i = a.cells.get_indexer(c.cell_id)
        require(i.min() >= 0 and len(i) == r["cells"] and c.cell_id.is_unique, "Unlinked primary sample")
        v = inner[i]
        out = pd.DataFrame(v[:, k].toarray(), columns=groups.INDIVIDUAL)
        out["total"] = v[:, j].sum(axis=1).A1
        require((out <= c[out.columns]).all().all(), "Inconsistent subsets")
        stats = {
            "cells": len(out),
            "nonzero": int((out.total > 0).sum()),
            "total": int(out.total.sum()),
            "original": int(c.total.sum()),
            "events": {g: int(out[g].sum()) for g in groups.INDIVIDUAL},
        }
        out["row"] = c.row
        dest = DIR / f"{sid}.parquet"
        out.to_parquet(dest, index=False)
        qc["data"][str(sid)] = stats | {"sha256": sha(dest)}
    print(idx, qc["assigned"], qc["inner"], list(qc["data"]))
    writej(DIR / f"bundle-{idx}.json", qc)


def load(sid, c):
    path = DIR / f"{sid}.parquet"
    d = pd.read_parquet(path)
    require(c.row.equals(d.row) and (d.total <= c.total).all(), "Wrong nuclear rows")
    return d


def collect():
    manifest = readj(src.STORE / "transcripts.json")
    files = [DIR / f"bundle-{i}.json" for i in range(len(bundles()))]
    entries = [readj(p) for p in files]
    require(len(files) == len(manifest) == 53, "Not all primary acquisitions were checked")
    for b, rec in zip(bundles(), entries, strict=True):
        require(
            rec["transcripts"] == manifest[str(src.path(b, src.TX))]["sha256"]
            and rec["mismatches"] == 0
            and rec["code"] == sha(Path(__file__)),
            "Unverified primary data",
        )
    rows = {int(sid): v for r in entries for sid, v in r["data"].items()}
    require(
        set(rows) == {r["sid"] for r in atlas.rows() if r["cohort"] == "primary"}
        and sum(len(e["data"]) for e in entries) == 60,
        "Incomplete samples",
    )
    for sid, r in rows.items():
        require(r["sha256"] == sha(DIR / f"{sid}.parquet"), "Altered output")
    qc = {
        k: sum(e[k] for e in entries)
        for k in ["q20", "assigned", "unassigned", "native_cells", "inner", "mismatches", "gene_flag"]
    }
    for tag in ("all", "filtered"):
        use = [
            rows[r["sid"]]
            for r in atlas.rows()
            if r["sid"] in rows and (tag == "all" or r["reason"] == "eligible")
        ]
        qc[tag] = {k: sum(r[k] for r in use) for k in ["cells", "nonzero", "total", "original"]}
        qc[tag]["events"] = {g: sum(r["events"][g] for r in use) for g in groups.INDIVIDUAL}
    print(qc)
    writej(
        src.LOG / "nuclei.json",
        {
            "date": now(),
            "jobs": sorted({e["job"] for e in entries}),
            "collection": os.getenv("SLURM_JOB_ID"),
            "transcripts": sha(src.STORE / "transcripts.json"),
            "verified": len(files),
            "records": [sha(f) for f in files],
            "results": qc,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    ns = parser.parse_args()
    if ns.collect:
        collect()
    else:
        run(int(os.environ["SLURM_ARRAY_TASK_ID"]))
