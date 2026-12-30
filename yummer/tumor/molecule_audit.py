"""Segmentation-independent, coordinate-based checks from the original transcripts."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from arborst.common import readj, require, sha, tsv, writej

from ..core import CACHE, CHECKS, RULE, raw, task
from ..molecules import index
from .discover import DROP
from .domains import STEP, A, counts, read_masks, support
from .matrices import MAIN, O, T

HELD = CHECKS["held"]
EXTRA = CHECKS["auxiliary"]
CORE = RULE["core"]
PANEL = HELD + EXTRA + CORE + A + ["Bmp2"]
GROUPS = {"held": HELD, "aux": EXTRA, "core": CORE, "tumor": A}


def execute(name):
    source = raw(name)[0] / "transcripts.parquet"
    orig = readj(CACHE / name / "molecule/verification.json")
    require(sha(source) == orig["parquet_sha256"], "Raw transcripts changed")
    tissue = support(name)
    regions = read_masks(name)
    tiles = counts(tissue).astype(int)
    shape = tiles.shape
    require(tiles.sum() == tissue.sum(), "Grid cardinality")
    out = {k: np.zeros(shape, "i8") for k in ["genic", "eligible", *PANEL]}
    tot = 0
    features = pd.Index(PANEL)
    dropped = pd.Index(sorted(DROP))
    a = np.zeros((len(features), *shape), np.int64)
    for batch in pq.ParquetFile(source).iter_batches(
        450000, columns=["qv", "feature_name", "is_gene", "x_location", "y_location"]
    ):
        good = (batch["qv"].to_numpy() >= 20) & pc.fill_null(batch["is_gene"], False).to_numpy(
            zero_copy_only=False
        )
        tot += int(good.sum())
        b = batch.filter(good)
        x, y = (np.floor(b[k + "_location"].to_numpy()).astype("i4") for k in ["x", "y"])
        valid = (x >= 0) & (y >= 0) & (x < tissue.shape[1]) & (y < tissue.shape[0])
        valid[valid] = tissue[y[valid], x[valid]]
        j = (y[valid] // STEP) * shape[1] + x[valid] // STEP
        ix = index(b["feature_name"], features)[valid]
        keep = index(b["feature_name"], dropped)[valid] < 0
        out["genic"] += np.bincount(j, minlength=tiles.size).reshape(shape)
        out["eligible"] += np.bincount(j[keep], minlength=tiles.size).reshape(shape)
        use = ix >= 0
        np.add.at(a.reshape(len(features), -1), (ix[use], j[use]), 1)
    require(tot == orig["Q20"], "Q20 replay")
    out.update(dict(zip(PANEL, a, strict=True)))
    for group, genes in GROUPS.items():
        out[group] = np.sum([out[k] for k in genes], axis=0)
    dest = T / name / "raw_rna.npz"
    np.savez_compressed(dest, **out)
    rows = []
    for key, region in regions.items():
        area = int(tiles[region].sum())
        details = {k: int(a[region].sum()) for k, a in out.items()}
        rows.append(dict(sample=name, region=key, area=area, **details))
    d = pd.DataFrame(rows)
    require(
        (
            d.loc[0, ["genic", "held", "core"]] + d.loc[1, ["genic", "held", "core"]]
            == d.loc[2, ["genic", "held", "core"]]
        ).all(),
        "Tissue partition",
    )
    ledger = O / name / "molecules.tsv"
    tsv(d, ledger)
    rec = {
        "program": sha(Path(__file__)),
        "raw": orig["parquet_sha256"],
        "genic": tot,
        "tiles": sha(dest),
        "ledger": sha(ledger),
        "basis": sha(O / "boundary.json"),
    }
    writej(O / name / "molecules.json", rec)
    print(d[["sample", "region", "area", "genic", "core", "held", "aux", "tumor"]].head(3))


if __name__ == "__main__":
    execute(MAIN[task()])
