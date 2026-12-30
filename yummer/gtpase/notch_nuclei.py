"""Independent nuclear counts for the complete DLL4 comparison set."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from arborst.common import readj, require, sha, writej

from ..core import raw
from ..molecules import index
from ..response.base import matrix
from .base import before, get_spatial, loadtab, which
from .notch_cells import ALL, STORE

GENES = pd.Index([k for k in ALL if k != "Rhoq"])


def paths(side):
    p = STORE / ("nuclei_" + side + ".npz")
    return p, p.with_suffix(".json")


def main():
    name, side = which()
    old = readj(before("native_" + side, True))
    folder, _ = raw(name)
    c, g, z = get_spatial(side)
    x, obs, genes = matrix(name)
    require(
        np.array_equal(x.sum(1).A1, c.depth)
        and obs.cell_id.is_unique
        and np.array_equal(x[:, genes.get_indexer(g)].toarray(), z["Q20"]),
        "Cell order",
    )
    keys = pd.Index(obs.cell_id)
    data = (folder / "transcripts.parquet").read_bytes()
    checksum = hashlib.sha256(data).hexdigest()
    require(old["raw"]["transcripts"] == checksum, "Changed section")
    stream = pq.ParquetFile(pa.BufferReader(data))
    total = np.zeros(len(c), "i8")
    y = np.zeros((len(c), len(GENES)), "i4")
    cols = ["cell_id", "feature_name", "qv", "is_gene", "overlaps_nucleus"]
    for part in stream.iter_batches(600000, columns=cols, use_threads=False):
        choose = (
            (part["qv"].to_numpy() >= 20)
            & (part["overlaps_nucleus"].to_numpy() > 0)
            & pc.fill_null(part["is_gene"], False).to_numpy(zero_copy_only=False)
        )
        a = part.filter(choose)
        i = index(a["cell_id"], keys, True)
        j = index(a["feature_name"], GENES)
        total += np.bincount(i[i >= 0], minlength=len(c))
        ok = (i >= 0) & (j >= 0)
        np.add.at(y, (i[ok], j[ok]), 1)
    ref = loadtab("native_" + side).set_index("gene").loc[GENES]
    tumor = (c.region & c.group.eq("tumor")).to_numpy()
    require(
        np.array_equal(c.nuclear, total)
        and np.array_equal(y.sum(0), ref.nuclear)
        and np.array_equal(y[tumor].sum(0), ref.tumor_nuclear),
        "Nuclear totals",
    )
    common = GENES.intersection(g)
    require(
        np.array_equal(y[:, GENES.get_indexer(common)], z["nuclear"][:, g.get_indexer(common)]),
        "Cell-level nuclear totals",
    )
    out, proof = paths(side)
    np.savez_compressed(out, genes=GENES.to_numpy(dtype="U"), counts=y)
    writej(
        proof,
        {
            "raw": checksum,
            "code": sha(Path(__file__)),
            "output": sha(out),
            "overlap": len(common),
            "total": int(total.sum()),
        },
    )
    print(side, len(GENES), len(common), int(total.sum()))


def read(side):
    p, q = paths(side)
    r = readj(q)
    require(
        r["code"] == sha(Path(__file__))
        and r["output"] == sha(p)
        and r["raw"] == readj(before("native_" + side))["raw"]["transcripts"],
        "Stale nuclei",
    )
    with np.load(p) as z:
        require(pd.Index(z["genes"]).equals(GENES), "Nuclear columns")
        return z["counts"]


if __name__ == "__main__":
    main()
