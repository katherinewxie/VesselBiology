"""Read the authenticated vendor transcript table once and keep supported coordinates."""

import hashlib
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from arborst.common import readj, require, sha, writej

from ...core import CACHE, OUT, ROOT, SAMPLES, hashes, private, raw, task
from ...molecules import index
from ...tumor.domains import expand, read_masks, support
from . import COMMON, CONTROLS, HERE, PREVIOUS, SUBSETS, TMP, projection, relative

COLUMNS = [
    "qv",
    "is_gene",
    "x_location",
    "y_location",
    "cell_id",
    "feature_name",
    "overlaps_nucleus",
    "codeword_category",
]
CODE = [*COMMON, ROOT / "yummer/molecules.py", HERE / "extract.py"]


def position(batch, tissue):
    """Floor metric coordinates in the original 1 µm frame. No clipping or transposition."""
    x, y = (np.floor(batch[c + "_location"].to_numpy()).astype("i4") for c in ("x", "y"))
    ok = (x >= 0) & (x < tissue.shape[1]) & (y >= 0) & (y < tissue.shape[0])
    ok[ok] = tissue[y[ok], x[ok]]
    return ok, y[ok] * tissue.shape[1] + x[ok]


def archived(name):
    ledger = PREVIOUS / name / "genes.tsv"
    quality = PREVIOUS / name / "quality.tsv"
    record = PREVIOUS / "verification.json"
    prev = readj(record)
    evidence = OUT / name / "evidence.json"
    old = OUT / "verification.json"
    tumor = OUT / "tumor"
    regions = tumor / name / "regions.npz"
    lock = tumor / "verification.json"
    boundary = tumor / "boundary.json"
    require(
        prev["status"] == readj(lock)["status"] == readj(old)["status"] == "verified"
        and all(prev["files"][str(p.relative_to(ROOT))] == sha(p) for p in [ledger, quality])
        and readj(lock)["inputs"]["boundary.json"] == sha(boundary)
        and readj(lock)["local"][f"{name}/regions.npz"] == sha(regions)
        and readj(old)["files"][f"{name}/evidence.json"] == sha(evidence)
        and readj(evidence)["input_sha256"] == sha(CACHE / name / "intake.json"),
        "Prior receipt changed",
    )
    expected = readj(evidence)["molecules"]
    require(
        expected["parquet_sha256"] == prev["transcript_sha256"][name], "Conflicting transcript checksums"
    )
    genes = pd.read_csv(ledger, sep="\t").set_index("gene")
    qc = pd.read_csv(quality, sep="\t").set_index(["mode", "region"])
    cache_record = CACHE / "response/coordinates" / name / "receipt.json"
    whole = readj(cache_record)
    require(whole["raw_sha256"] == expected["parquet_sha256"], "Different previous extraction")
    for mode in SUBSETS:
        qc.loc[(mode, "whole"), "genic"] = whole["bin_counts"][mode]
    require(len(genes) == 5006, "Panel size")
    projection(genes.index)
    files = [record, ledger, quality, evidence, old, lock, boundary]
    local = [regions, CACHE / name / "intake.json", CACHE / name / "support.npz", cache_record]
    return genes, qc, expected, hashes(ROOT, relative(files)), hashes(ROOT, relative(local))


def main(name):
    folder = private(TMP / name)
    genes, qc, expected, sources, local = archived(name)
    tissue = support(name)
    masks = read_masks(name)
    region = expand(masks["main"], tissue)
    path = raw(name)[0] / "transcripts.parquet"
    src = path.read_bytes()
    digest = hashlib.sha256(src).hexdigest()
    require(digest == expected["parquet_sha256"], "Changed vendor data")
    file = pq.ParquetFile(pa.BufferReader(src))
    print(name, "source verified", digest, file.metadata.num_rows, flush=True)
    n = int(qc.loc[("Q20", "whole"), "genic"])
    pos, gene, flags = np.empty(n, "i4"), np.empty(n, "u2"), np.empty(n, "u1")
    i = seen = assigned = 0
    cp, cg = [], []
    for batch in file.iter_batches(400000, columns=COLUMNS, use_threads=False):
        high = batch["qv"].to_numpy() >= 20
        gen = pc.fill_null(batch["is_gene"], False).to_numpy(zero_copy_only=False)
        b = batch.filter(high & gen)
        ok, pix = position(b, tissue)
        idx = index(b["feature_name"], genes.index)
        require((idx >= 0).all() and not b["cell_id"].null_count, "Unknown gene or assignment")
        a = pc.not_equal(b["cell_id"], "UNASSIGNED").to_numpy(zero_copy_only=False)
        seen += len(b)
        assigned += int(a.sum())
        s = slice(i, i + len(pix))
        pos[s], gene[s] = pix, idx[ok]
        flags[s] = (
            (b["qv"].to_numpy()[ok] >= 30) + 2 * a[ok] + 4 * (b["overlaps_nucleus"].to_numpy()[ok] > 0)
        )
        i += len(pix)
        control = batch.filter(high & ~gen)
        if len(control):
            ok, pix = position(control, tissue)
            types = index(control["codeword_category"], pd.Index(CONTROLS))[ok]
            cp.append(pix[types >= 0])
            cg.append(types[types >= 0].astype("u1"))
    cp, cg = np.concatenate(cp), np.concatenate(cg)
    require(
        seen == expected["Q20"]
        and file.metadata.num_rows == expected["rows"]
        and assigned == expected["assigned"]
        and i == n,
        "Global vendor count discrepancy",
    )
    controls = {}
    for key, mask in [("main", region), ("whole", tissue)]:
        old = qc.loc[("Q20", key)]
        take = mask.ravel()[pos]
        require(old.genic == take.sum() and old.area_um2 == mask.sum(), "Region changed")
        for group, j in [("Q20", 0), *SUBSETS.items()]:
            subset = take & ((flags & j) == j)
            counts = np.bincount(gene[subset], minlength=len(genes))
            require(counts.sum() == qc.loc[(group, key), "genic"], "Support count discrepancy")
            if key == "main":
                require(np.array_equal(counts, genes[group]), f"{group} total discrepancy")
        controls[key] = dict(
            zip(CONTROLS, np.bincount(cg[mask.ravel()[cp]], minlength=3).tolist(), strict=True)
        )
        require(
            all(old["control_" + k] == v for k, v in controls[key].items()), "Control count discrepancy"
        )
    np.savez(
        folder / "points.npz",
        pos=pos,
        gene=gene,
        flags=flags,
        control_pos=cp,
        control_gene=cg,
        genes=genes.index.to_numpy(dtype="U"),
    )
    writej(
        folder / "extract.json",
        {
            "job": os.environ["SLURM_JOB_ID"],
            "sample": name,
            "inputs": sources,
            "cache": local,
            "code": hashes(ROOT, relative(CODE)),
            "raw_sha256": digest,
            "rows": file.metadata.num_rows,
            "vendor_Q20": seen,
            "vendor_assigned": assigned,
            "supported_Q20": n,
            "main_Q20": int(genes.Q20.sum()),
            "gene_totals_verified": len(genes) * 4,
            "controls": controls,
            "files": hashes(folder, ["points.npz"]),
        },
    )
    print(name, "verified", i, genes.Q20.sum(), len(genes) * 4, controls, flush=True)


if __name__ == "__main__":
    main(SAMPLES[task()])
