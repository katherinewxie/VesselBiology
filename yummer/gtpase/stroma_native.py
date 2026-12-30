"""Independent molecule-to-cell readback for the stromal programs, including Q30 interiors."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from arborst.common import readj, require, sha, writej

from ..molecules import index
from ..perivascular.endothelium.native import P, inside, masks
from . import native
from .base import HERE, before, get_spatial, loadtab, which
from .stroma_cells import FOLDER, SETS

PLAN = HERE / "stroma_local_plan.json"
GENES = pd.Index(["Cdc42", "Rhoj", *SETS["shared_chemo"], *SETS["shared_inter"]])
MODES = ["Q20", "nuclear", "interior"]


def paths(side):
    path = FOLDER / ("markers_" + side + ".npz")
    return path, path.with_suffix(".json")


def sources(side):
    old = readj(before("native_" + side))
    return {
        "code": sha(Path(__file__)),
        "plan": sha(PLAN),
        "masks": old["raw"]["masks"],
        "transcripts": old["raw"]["transcripts"],
        "native": sha(Path(native.__file__)),
    }


def main():
    name, side = which()
    source = sources(side)
    folder, _, _, _, x, c, g = native.inputs_for_section(name, side)
    cols = g.get_indexer(GENES)
    require(cols.min() >= 0 and "Ccr8" not in g, "Stromal panel")
    mask_file = folder / "cells.zarr.zip"
    require(source["masks"] == sha(mask_file), "Segmentation changed")
    mask, mapping, _ = masks(name, c, mask_file)
    pitch = P["pixel_pitch_um"]
    stream = (folder / "transcripts.parquet").read_bytes()
    require(hashlib.sha256(stream).hexdigest() == source["transcripts"], "RNA source")
    keys = pd.Index(c.cell_id)
    counts = {k: np.zeros((len(c), len(GENES)), dtype="i4") for k in MODES}
    # Directly query the integer disk around each selected high-quality molecule.
    fields = ["cell_id", "feature_name", "qv", "is_gene", "overlaps_nucleus", "x_location", "y_location"]
    for part in pq.ParquetFile(pa.BufferReader(stream)).iter_batches(
        500000, columns=fields, use_threads=False
    ):
        keep = (part["qv"].to_numpy() >= 20) & pc.fill_null(part["is_gene"], False).to_numpy(
            zero_copy_only=False
        )
        r = part.filter(keep)
        j = index(r["feature_name"], GENES)
        r = r.filter(j >= 0)
        j = j[j >= 0]
        if not len(j):
            continue
        i = index(r["cell_id"], keys, True)
        active = i >= 0
        np.add.at(counts["Q20"], (i[active], j[active]), 1)
        nucleus = active & (r["overlaps_nucleus"].to_numpy() > 0)
        np.add.at(counts["nuclear"], (i[nucleus], j[nucleus]), 1)
        high = active & (r["qv"].to_numpy() >= 30)
        if not high.any():
            continue
        a, b = [
            np.floor(r[k + "_location"].to_numpy()[high].astype(float) / pitch).astype("i4")
            for k in ["x", "y"]
        ]
        _, core = inside(mask, a, b, mapping[i[high]], 5)
        np.add.at(counts["interior"], (i[high][core], j[high][core]), 1)
    require(np.array_equal(counts["Q20"], x[:, cols].toarray()), "Assigned counts")
    ref = loadtab("native_" + side).set_index("gene").loc[GENES]
    t, small, z = get_spatial(side)
    both = GENES.intersection(small)
    tumor = (t.region & t.group.eq("tumor")).to_numpy()
    for mode, y in counts.items():
        k = "assigned" if mode == "Q20" else mode
        tumor_key = "tumor" if mode == "Q20" else "tumor_" + mode
        require(
            np.array_equal(y.sum(0), ref[k])
            and np.array_equal(y[tumor].sum(0), ref[tumor_key])
            and np.array_equal(y[:, GENES.get_indexer(both)], z[mode][:, small.get_indexer(both)])
            and (y <= counts["Q20"]).all(),
            "Gene molecule recount " + mode,
        )
    p, q = paths(side)
    np.savez_compressed(p, genes=GENES.to_numpy(dtype="U"), **counts)
    require(source == sources(side), "Changed inputs")
    writej(q, {"source": source, "file": sha(p), "overlap": len(both)})
    print(side, len(GENES), len(both), {k: y.sum() for k, y in counts.items()})


def read(side):
    p, q = paths(side)
    proof = readj(q)
    require(proof["file"] == sha(p) and proof["source"] == sources(side), "Recount stromal populations")
    with np.load(p) as z:
        require(pd.Index(z["genes"]).equals(GENES), "Spatial order")
        return {mode: z[mode] for mode in MODES}


if __name__ == "__main__":
    main()
