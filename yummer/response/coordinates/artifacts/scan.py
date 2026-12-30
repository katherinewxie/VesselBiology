"""Cross-check codeword assignments and retain Q20 depth histograms by imaging field."""

import hashlib
import os

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from arborst.common import readj, require, sha, writej

from ....core import CACHE, ROOT, SAMPLES, check, hashes, private, raw, task
from ....molecules import index
from ....tumor.domains import expand, read_masks, support
from .. import RESULTS
from . import CONTROLS, FOCUS, GENES, HERE, PLAN, PRIVATE

FIELDS = [
    "qv",
    "is_gene",
    "x_location",
    "y_location",
    "z_location",
    "feature_name",
    "codeword_index",
    "codeword_category",
    "fov_name",
]
CLASSES = {
    "negative_control": "negative_control_probe",
    "genomic_control": "genomic_control_probe",
    "gene": "predesigned_gene",
    "deprecated_codeword": "deprecated_codeword",
}


def dictionary(panel, catalog):
    records = []
    for t in panel["payload"]["targets"]:
        k = t["type"]["data"]["name"]
        for code in t["codewords"]:
            records.append((code, k, CLASSES[t["type"]["descriptor"]]))
    for key, label in zip(catalog["name"], catalog["feature_type"], strict=True):
        if label in ["Negative Control Codeword", "Unassigned Codeword"]:
            records.append((int(key.split("_")[-1]), key, label.lower().replace(" ", "_")))
    d = pd.DataFrame(records, columns=["code", "symbol", "category"]).sort_values("code")
    require(
        np.array_equal(d.code, np.arange(len(d))) and set(d.symbol) == set(catalog["name"]),
        "Inconsistent codebook",
    )
    x = d.set_index("code")
    require(len(x[x.symbol == FOCUS]) == 2 and set(GENES) <= set(d.symbol), "Candidate panel")
    counts = x.groupby("category").size()
    require(counts.loc[CONTROLS].tolist() == [119, 609, 63], "Unexpected number of control codes")
    return x


def allocate(source):
    slot = source.schema_arrow.names.index("z_location")
    bounds = [source.metadata.row_group(j).column(slot).statistics for j in range(source.num_row_groups)]
    span = PLAN["z_width_um"]
    if all(z is not None and z.has_min_max for z in bounds):
        a = int(np.floor(min(x.min for x in bounds) / span))
        b = int(np.floor(max(x.max for x in bounds) / span)) + 1
    else:
        a, b = -6, 30
    return a * span, b * span


def main(name):
    folder = private(PRIVATE / name)
    intake = readj(CACHE / name / "intake.json")
    previous = readj(RESULTS / "verification.json")
    require(previous["status"] == "verified", "Unsigned coordinate study")
    check(ROOT, previous["files"])
    check(ROOT, previous["scripts"])
    root = raw(name)[0]
    check(root, {k: intake["sources"][k] for k in ["cell_feature_matrix.h5", "gene_panel.json"]})
    with h5py.File(root / "cell_feature_matrix.h5") as matrix:
        catalog = {k: matrix["matrix/features"][k].asstr()[:] for k in ["name", "feature_type"]}
    book = dictionary(readj(root / "gene_panel.json"), catalog)
    field_path = root / "aux_outputs/morphology_fov_locations.json"
    keys = pd.Index(sorted(readj(field_path)["fov_locations"]))
    source = (root / "transcripts.parquet").read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    require(digest == previous["transcript_sha256"][name], "Raw file changed")
    region = expand(read_masks(name)["main"], support(name))
    parquet = pq.ParquetFile(pa.BufferReader(source))
    low, high = allocate(parquet)
    step = PLAN["z_subbins_per_um"]
    n_z = (high - low) * step
    selected = book[book.symbol.isin(GENES)]
    words = selected.index.to_numpy()
    names = pd.Index(book.symbol.unique())
    types = pd.Index(book.category.unique())
    expected_symbol = names.get_indexer(book.symbol)
    expected_type = types.get_indexer(book.category)
    # Channel 0 holds all measured genes. Separate channels hold the three controls
    # and every candidate codeword. Candidates also contribute to channel 0.
    group = np.full(len(book), -1, "i4")
    for j, key in enumerate(CONTROLS, 1):
        group[book.category == key] = j
    group[words] = np.arange(len(words)) + 1 + len(CONTROLS)
    hist = np.zeros((len(keys), n_z, 1 + len(CONTROLS) + len(words)), "i4")
    by_q = np.zeros((2, len(book)), "i8")
    n = 0
    for part in parquet.iter_batches(400000, columns=FIELDS, use_threads=False):
        b = part.filter(pc.greater_equal(part["qv"], 20))
        x, y = (np.floor(b[k + "_location"].to_numpy()).astype(int) for k in ["x", "y"])
        take = (x >= 0) & (y >= 0) & (x < region.shape[1]) & (y < region.shape[0])
        take[take] = region[y[take], x[take]]
        b = b.filter(take)
        if not len(b):
            continue
        n += len(b)
        code = b["codeword_index"].to_numpy()
        is_gene = pc.fill_null(b["is_gene"], False).to_numpy(zero_copy_only=False)
        fov = index(b["fov_name"], keys)
        depth = np.floor(b["z_location"].to_numpy().astype("f8") * step).astype("i4") - low * step
        require(
            code.min() >= 0
            and code.max() < len(book)
            and fov.min() >= 0
            and depth.min() >= 0
            and depth.max() < n_z
            and np.array_equal(index(b["feature_name"], names), expected_symbol[code])
            and np.array_equal(index(b["codeword_category"], types), expected_type[code])
            and np.array_equal(expected_type[code] == types.get_loc("predesigned_gene"), is_gene),
            "Unrecognized codeword, feature, depth or field",
        )
        for i, q in enumerate([20, 30]):
            chosen = code[b["qv"].to_numpy() >= q]
            by_q[i] += np.bincount(chosen, minlength=len(book))
        np.add.at(hist[:, :, 0], (fov[is_gene], depth[is_gene]), 1)
        channel = group[code]
        include = channel >= 0
        np.add.at(hist, (fov[include], depth[include], channel[include]), 1)
    panel = book.assign(Q20=by_q[0], Q30=by_q[1])
    recombined = panel.groupby("symbol")[["Q20", "Q30"]].sum()
    ledger = pd.read_csv(RESULTS / name / "genes.tsv", sep="\t").set_index("gene")
    quality = pd.read_csv(RESULTS / name / "quality.tsv", sep="\t").set_index(["mode", "region"])
    q20 = quality.loc[("Q20", "main")]
    controls = panel.groupby("category").Q20.sum().loc[CONTROLS]
    require(
        np.array_equal(recombined.loc[ledger.index].to_numpy(), ledger[["Q20", "Q30"]].to_numpy())
        and np.array_equal(controls, [q20["control_" + k] for k in CONTROLS])
        and hist[:, :, 0].sum() == q20.genic
        and n == by_q[0].sum()
        and (by_q[1] <= by_q[0]).all()
        and np.array_equal(hist[:, :, 1:4].sum(axis=(0, 1)), controls)
        and np.array_equal(hist[:, :, 4:].sum(axis=(0, 1)), by_q[0, words]),
        "Raw codeword totals differ from independent coordinate analysis",
    )
    panel.reset_index().to_parquet(folder / "book.parquet", index=False)
    np.savez_compressed(folder / "hist.npz", counts=hist, words=words, fields=np.array(keys, dtype="U"))
    writej(
        folder / "receipt.json",
        {
            "sample": name,
            "job": os.getenv("SLURM_JOB_ID"),
            "transcript_sha256": digest,
            "prior": sha(RESULTS / "verification.json"),
            "fov_sha256": sha(field_path),
            "code": hashes(HERE, ["plan.json", "__init__.py", "scan.py"]),
            "files": hashes(folder, ["hist.npz", "book.parquet"]),
            "bounds": [low, high],
            "bins_per_um": step,
            "area_um2": int(region.sum()),
            "Q20_including_controls": n,
            "genes_verified": len(ledger),
        },
    )
    print(name, "verified", n, "codeword labels inside support. Q20 calls")
    print(panel[panel.symbol.isin([FOCUS, "Map2", "Dmp1", "Pcdh11x"])])


if __name__ == "__main__":
    main(SAMPLES[task()])
