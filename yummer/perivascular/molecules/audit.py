"""Independent replay of vendor coordinates and Euclidean distance bands."""

import hashlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import ndimage as ndi

from arborst.common import require

from ...core import OUT, SAMPLES, private, raw, task
from ...tumor.domains import STEP, read_masks, support
from . import CONTROLS, TMP
from .analysis import finish, upstream


def classify(distance):
    code = np.zeros(distance.shape, "u1")
    # Compare independently against each of the five exact Euclidean thresholds.
    for radius in (0, 10, 25, 50, 100):
        code += distance > radius
    return code


def geometry(name, folder, tissue):
    with np.load(OUT / name / "base/maps.npz") as z:
        mask = z["ids"] != 0
    distance = ndi.distance_transform_edt(~mask)
    code = classify(distance)
    y, x = np.indices(tissue.shape, sparse=True)
    region = tissue & read_masks(name)["main"][y // STEP, x // STEP]
    with np.load(folder / "native.npz") as z:
        require(
            np.array_equal(region, z["main"]) and np.array_equal(z["base"], code),
            "Distance or mask mismatch",
        )
    with np.load(folder / "extended.npz") as z:
        shells = z["shells"]
    idx = np.minimum(101, np.ceil(distance[region])).astype("i4")
    require(np.array_equal(np.bincount(idx, minlength=102), shells[:, 0]), "Sub-band area mismatch")
    return region, code


def raw_check(name, folder, expected, tissue, region, code):
    """A different batch size, gene decoder, support lookup and count method."""
    buf = (raw(name)[0] / "transcripts.parquet").read_bytes()
    digest = hashlib.sha256(buf).hexdigest()
    require(digest == expected["raw_sha256"], "Transcript hash")
    pf = pq.ParquetFile(pa.BufferReader(buf))
    with np.load(folder / "points.npz") as z:
        pos, gene, flags, cp, cg = (
            z[k] for k in ["pos", "gene", "flags", "control_pos", "control_gene"]
        )
        genes = z["genes"]
    ga = pa.array(genes.tolist())
    ca = pa.array(CONTROLS)
    i = h = 0
    strata = ["primary", "Q30", "assigned", "nuclear"]
    totals = np.zeros((4, 6, len(genes)), "i8")
    controls = np.zeros((6, len(CONTROLS)), "i8")
    for b in pf.iter_batches(
        231323,
        columns=[
            "x_location",
            "y_location",
            "qv",
            "is_gene",
            "feature_name",
            "cell_id",
            "overlaps_nucleus",
            "codeword_category",
        ],
        use_threads=False,
    ):
        xy = np.column_stack([b[k].to_numpy() for k in ("y_location", "x_location")])
        high = b["qv"].to_numpy() >= 20
        valid = high & ((xy >= 0) & (xy < np.asarray(tissue.shape))).all(axis=1)
        valid[valid] = tissue[tuple(xy[valid].astype("i4").T)]
        good = pc.fill_null(b["is_gene"], False).to_numpy(zero_copy_only=False)
        keep = valid & good
        hits = b.filter(keep)
        y, x = xy[keep].astype("i4").T
        ids = pc.index_in(hits["feature_name"].cast(pa.string()), value_set=ga)
        require(ids.null_count == 0, "Unmatched gene")
        ids = ids.to_numpy()
        a = pc.equal(hits["cell_id"], "UNASSIGNED").to_numpy(zero_copy_only=False)
        bits = (
            np.where(hits["qv"].to_numpy() >= 30, 1, 0)
            | np.where(a, 0, 2)
            | np.where(hits["overlaps_nucleus"].to_numpy() > 0, 4, 0)
        )
        s = slice(i, i + len(hits))
        require(
            np.array_equal(pos[s], np.ravel_multi_index((y, x), tissue.shape))
            and np.array_equal(gene[s], ids)
            and np.array_equal(flags[s], bits),
            "Supported transcript mismatch",
        )
        in_region = region[y, x]
        bands = code[y, x]
        for j, bit in enumerate([0, 1, 2, 4]):
            choose = in_region & ((bits & bit) == bit)
            np.add.at(totals[j], (bands[choose], ids[choose]), 1)
        i += len(hits)
        select = valid & ~good
        if select.any():
            c = b.filter(select)
            kind = pc.fill_null(
                pc.index_in(c["codeword_category"].cast(pa.string()), value_set=ca), -1
            ).to_numpy()
            chosen = kind >= 0
            y, x = xy[select][chosen].astype("i4").T
            s = slice(h, h + len(y))
            require(
                np.array_equal(cp[s], np.ravel_multi_index((y, x), tissue.shape))
                and np.array_equal(cg[s], kind[chosen]),
                "Control position",
            )
            inside = region[y, x]
            np.add.at(controls, (code[y[inside], x[inside]], kind[chosen][inside]), 1)
            h += len(y)
    require(i == len(pos) and h == len(cp), "Truncated coordinate ledger")
    with np.load(folder / "panel.npz") as z:
        for j, key in enumerate(strata):
            require(np.array_equal(totals[j], z[key][:, 2:]), "Raw transcript band discrepancy")
    ctrl = pd.read_csv(folder / "bands.tsv", sep="\t")
    observed = ctrl.loc[ctrl.design == "controls", "count"].to_numpy().reshape(4, -1)
    coarse = np.vstack((controls[:3].sum(0), controls[3:]))
    require(np.array_equal(observed, coarse), "Control band discrepancy")
    return {
        "raw_sha256": digest,
        "positions": i,
        "controls": h,
        "band_gene_qualities": totals.size,
        "control_bins": coarse.size,
        "mask_pixels": tissue.size,
        "tumor_um2": int(region.sum()),
        "verified_genic": int(totals[0].sum()),
        "distances": "SciPy EDT at every pixel",
    }


def main(name):
    folder = private(TMP / name)
    rec, a = upstream(name, "extract")
    _, b = upstream(name, "measure", ["native.npz", "panel.npz", "bands.tsv"])
    _, c = upstream(name, "followup", ["extended.npz"])
    tissue = support(name)
    region, code = geometry(name, folder, tissue)
    print(name, "Independent EDT checked", code.shape, flush=True)
    checks = raw_check(name, folder, rec, tissue, region, code)
    finish(name, "audit", [], {**a, **b, **c}, checks=checks)
    print(name, checks, flush=True)


if __name__ == "__main__":
    main(SAMPLES[task()])
