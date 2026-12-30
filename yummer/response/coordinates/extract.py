"""Bin measured genes at their own locations. Keep each sample and every raw bin private."""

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
from ...tumor.domains import STEP, counts, expand, read_masks, support
from ...tumor.matrices import M, O, load
from . import MODES, RAW_CACHE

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
CODE = [
    "yummer/core.py",
    "yummer/molecules.py",
    "yummer/tumor/domains.py",
    "yummer/tumor/matrices.py",
    "yummer/tiles.py",
    "src/arborst/common.py",
    "yummer/response/coordinates/__init__.py",
    "yummer/response/coordinates/extract.py",
]


def bins(batch, tissue, lookup):
    """Return the valid integer pixel mask and the corresponding packed tile indices."""
    x, y = (np.floor(batch[k + "_location"].to_numpy()).astype("i4") for k in ["x", "y"])
    good = (x >= 0) & (y >= 0) & (x < tissue.shape[1]) & (y < tissue.shape[0])
    good[good] = tissue[y[good], x[good]]
    ix = lookup[y[good] // STEP, x[good] // STEP]
    require((ix >= 0).all(), "A supported molecule mapped outside the tile set")
    return good, ix


def archived(name):
    """Resolve sources only after following the original two verification chains."""
    previous = readj(OUT / "verification.json")
    territory = readj(O / "verification.json")
    ev = OUT / name / "evidence.json"
    q = readj(ev)
    intake = CACHE / name / "intake.json"
    record = readj(intake)
    basis = O / "boundary.json"
    ledger = O / name / "molecules.tsv"
    matrix = M / name / "receipt.json"
    require(
        previous["status"] == territory["status"] == "verified"
        and previous["files"][f"{name}/evidence.json"] == sha(ev)
        and q["input_sha256"] == sha(intake)
        and territory["inputs"]["boundary.json"] == sha(basis)
        and territory["inputs"][f"{name}/molecules.tsv"] == sha(ledger)
        and territory["local"][f"{name}/regions.npz"] == sha(O / name / "regions.npz")
        and readj(matrix)["source"]["cell_feature_matrix.h5"]
        == record["sources"]["cell_feature_matrix.h5"]
        and readj(matrix)["source"]["cells.parquet"] == record["files"]["cells.parquet"],
        "Historical source chain failed",
    )
    files = [
        OUT / "verification.json",
        O / "verification.json",
        ev,
        intake,
        basis,
        ledger,
        matrix,
        O / name / "regions.npz",
        CACHE / name / "support.npz",
    ]
    return record, q["molecules"], hashes(ROOT, [str(p.relative_to(ROOT)) for p in files])


def main(name):
    folder = private(RAW_CACHE / name)
    record, expected, sources = archived(name)
    matrix, meta, genes, measured = load(name)
    require(set(genes) == measured and len(genes) == 5006, "Panel support")
    assigned_h5 = np.asarray(matrix.sum(axis=0, dtype=np.int64)).ravel()
    del matrix
    cell_ids = pd.Index(meta.cell_id)
    tissue = support(name)
    masks = read_masks(name)
    full_region = expand(masks["main"], tissue)
    area = counts(tissue).astype("i4")
    iy, ix = np.nonzero(area)
    lookup = np.full(area.shape, -1, dtype="i4")
    lookup[iy, ix] = np.arange(len(iy))
    require(
        STEP == 25
        and (masks["whole"] == (area > 0)).all()
        and area.sum() == tissue.sum()
        and area.max() <= STEP**2,
        "Support lattice changed",
    )
    # Read the source once. The same bytes are hashed and passed to Arrow.
    path = raw(name)[0] / "transcripts.parquet"
    raw_bytes = path.read_bytes()
    fingerprint = hashlib.sha256(raw_bytes).hexdigest()
    require(fingerprint == expected["parquet_sha256"], "Source parquet changed")
    pf = pq.ParquetFile(pa.BufferReader(raw_bytes))
    print(name, "raw SHA-256 verified", pf.metadata.num_rows, flush=True)
    by_mode = {key: np.zeros((len(iy), len(genes)), "i4") for key in MODES}
    direct = {key: np.zeros(len(genes), "i8") for key in MODES}
    assigned = np.zeros(len(genes), "i8")
    negatives = {}
    groups = {}
    good_total = np.zeros(len(genes), "i8")
    for part in pf.iter_batches(400000, columns=COLUMNS, use_threads=False):
        high = part["qv"].to_numpy() >= 20
        genic = pc.fill_null(part["is_gene"], False).to_numpy(zero_copy_only=False)
        b = part.filter(high & genic)
        feats = index(b["feature_name"], genes)
        require((feats >= 0).all(), "Unknown symbol in raw data")
        a = index(b["cell_id"], cell_ids, allow_unassigned=True) >= 0
        good_total += np.bincount(feats, minlength=len(genes))
        assigned += np.bincount(feats[a], minlength=len(genes))
        valid, j = bins(b, tissue, lookup)
        g = feats[valid]
        # Independent check using the full 1 µm mask and no 25 µm bin labels.
        pos = np.column_stack([b[k + "_location"].to_numpy() for k in ("y", "x")])
        on = ((pos >= 0) & (pos < np.asarray(full_region.shape))).all(axis=1)
        on[on] = full_region[tuple(pos[on].astype("i4").T)]
        direct["Q20"] += np.bincount(feats[on], minlength=len(genes))
        np.add.at(by_mode["Q20"], (j, g), 1)
        for key, origin in (
            ("assigned", a),
            ("Q30", b["qv"].to_numpy() >= 30),
            ("nuclear", b["overlaps_nucleus"].to_numpy() > 0),
        ):
            direct[key] += np.bincount(feats[on & origin], minlength=len(genes))
            keep = origin[valid]
            np.add.at(by_mode[key], (j[keep], g[keep]), 1)
        controls = part.filter(high & ~genic)
        if not len(controls):
            continue
        ok, k = bins(controls, tissue, lookup)
        kinds = pc.dictionary_encode(controls["codeword_category"])
        labels = kinds.indices.to_numpy()[ok]
        for h, key in enumerate(kinds.dictionary.to_pylist()):
            if key not in negatives:
                negatives[key] = np.zeros(len(iy), "i8")
                groups[key] = 0
            negatives[key] += np.bincount(k[labels == h], minlength=len(iy))
            groups[key] += int((kinds.indices.to_numpy() == h).sum())
    require(
        pf.metadata.num_rows == expected["rows"]
        and good_total.sum() == record["experiment"]["num_transcripts_high_quality"] == expected["Q20"]
        and assigned.sum() == expected["assigned"]
        and np.array_equal(assigned, assigned_h5),
        "Global count replay failed",
    )
    audit = pd.read_csv(O / name / "molecules.tsv", sep="\t").set_index("region")
    shared = genes.intersection(audit.columns)
    require(len(shared) == 28, "Unexpected historical gene set")
    num = by_mode["Q20"].sum(axis=1, dtype="i8")
    common = by_mode["Q20"][:, genes.get_indexer(shared)]
    for key, region in masks.items():
        take = region[iy, ix]
        require(
            area[region].sum() == audit.loc[key, "area"]
            and num[take].sum() == audit.loc[key, "genic"]
            and np.array_equal(common[take].sum(axis=0), audit.loc[key, shared].to_numpy(int)),
            f"Locked mask replay failed for {key}",
        )
    print(
        name,
        "verified gene totals",
        assigned.sum(),
        len(genes),
        "mask checks",
        len(masks),
        "control counts",
        groups,
        flush=True,
    )
    tiles = dict(
        y=iy,
        x=ix,
        area=area[iy, ix],
        genes=np.array(genes, dtype="U"),
        total=good_total,
        assigned=assigned,
        **{"control_" + k: v for k, v in negatives.items()},
        **{"direct_" + k: v for k, v in direct.items()},
    )
    np.savez_compressed(folder / "grid.npz", **tiles)
    for mode, mat in by_mode.items():
        require(
            np.array_equal(mat[masks["main"][iy, ix]].sum(axis=0), direct[mode]),
            "Binned and direct gene counts differ",
        )
        require(
            (mat <= by_mode["Q20"]).all() and 0 <= mat.min() <= mat.max() <= 65535,
            "Unsafe packed count or subset",
        )
        np.savez_compressed(folder / f"{mode}.npz", counts=mat.astype("u2"))
    writej(
        folder / "receipt.json",
        {
            "sample": name,
            "job": os.getenv("SLURM_JOB_ID"),
            "raw_sha256": fingerprint,
            "source": sources,
            "code": hashes(ROOT, CODE),
            "gene_count": len(genes),
            "area_um2": int(area.sum()),
            "step_um": STEP,
            "tiles": len(iy),
            "rows": pf.metadata.num_rows,
            "genic_Q20": int(good_total.sum()),
            "assigned_Q20": int(assigned.sum()),
            "controls_Q20": groups,
            "bin_counts": {m: int(z.sum()) for m, z in by_mode.items()},
            "audit": {
                "masks": len(masks),
                "genes_replayed_per_mask": len(shared),
                "H5_features_replayed": len(genes),
                "direct_gene_checks": len(genes) * len(direct),
            },
            "files": hashes(folder, [f"{k}.npz" for k in ["grid", *MODES]]),
        },
    )


if __name__ == "__main__":
    main(SAMPLES[task()])
