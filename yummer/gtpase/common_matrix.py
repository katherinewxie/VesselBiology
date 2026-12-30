"""Private common-feature matrix for target-blind label checks and follow-ups."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from arborst.common import readj, require, sha

from .base import WORK, before, finish, get_skin, loadtab, native_path
from .intake import encoded, read_column

MATRIX = WORK / "skin_common.npz"


def load_counts():
    d = loadtab("skin_features")
    g = pd.Index(d.gene[d.common])
    c = pd.read_parquet(WORK / "skin_obs.parquet")
    x = sparse.load_npz(MATRIX)
    require(
        x.shape == (len(c), len(g)) and np.array_equal(c.common, np.asarray(x.sum(1)).ravel()),
        "Mismatch in common-feature export",
    )
    return x, c, g


def main():
    p = before("skin_intake", True)
    c, g, z = get_skin()
    src = native_path()
    require(sha(src) == readj(p)["input_sha256"], "Atlas changed")
    d = loadtab("skin_features")
    with h5py.File(src, "r") as f:
        require(
            np.array_equal(d.gene, f["var/_index"].asstr()[:])
            and all(
                np.array_equal(c[k], read_column(f, k))
                for k in ["sub_sample", "leiden_sub", "sample", "n_counts"]
            ),
            "Atlas order changed",
        )
        x = encoded(f, "layers/counts").astype("i4")[:, d.common.to_numpy()]
        x.sort_indices()
    x.data = x.data.astype(np.uint16)
    key = pd.Index(d.gene[d.common])
    require(
        np.array_equal(c.common, np.asarray(x.sum(1)).ravel())
        and np.array_equal(x[:, key.get_indexer(g[z["common"]])].toarray(), z["counts"][:, z["common"]]),
        "Target readback",
    )
    print(x.shape, x.nnz, x.data.max())
    sparse.save_npz(MATRIX, x, compressed=True)
    require((x != load_counts()[0]).nnz == 0, "Write error")
    finish(
        "common_matrix",
        [],
        [p, Path(__file__), Path(__file__).parent / "intake.py"],
        [MATRIX],
        nnz=x.nnz,
        shape=x.shape,
        max_count=x.data.max(),
    )


if __name__ == "__main__":
    main()
