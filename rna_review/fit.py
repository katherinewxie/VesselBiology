"""Build the fixed donor-balanced likelihood on eligible external samples.

The labels for the exploratory signature are the published source cell
annotations. The marker-group sensitivity uses the same matched cells,
with no annotation defining a group. No evaluation cell is fitted.
"""

from __future__ import annotations

import io

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from arborst import crosswalk, xenium
from arborst.common import RAW, atomic, digest, hash_files, label, readj, require, sha, tsv, verify
from discovery.labels import GENES

from . import base, likelihood, sources

# Source categories reproduce the profile groups in claude:vascular/atlas.py.
# Only the blood class is a positive. Never transfer individual labels.
GROUPS = {
    "BEC": ("VE1_Art", "VE2", "VE3_Ven", "VE3_Ven_APLN+", "VE4_Cap"),
    "LEC": ("LE",),
    "Pericyte": ("Pericyte1", "Pericyte2_VSMC"),
    "SMC": ("Smooth muscle",),
    "F1": ("F1: Superficial",),
    "F2": ("F2: Universal",),
    "F3": ("F3: FRC-like",),
    "T": (
        "T",
        "Th",
        "Treg",
        "TRM_IL13+",
        "Tnaive",
        "Tc1",
        "T_Prolif",
        "Tc0",
        "Treg_LRRC32+",
        "TRM_IL17+",
        "T_γδ",
        "Tc2",
        "Tc3_IFNGhi",
        "Treg/Tnaive_prolif",
        "Th/TRM prolif",
        "Tc_Prolif",
    ),
    "Mac": ("Mac2", "Mac1", "Mac2_CCL14hi", "Mac_TREM2+LPL+", "Mac_CX3CR1+", "Monocyte"),
    "DC": (
        "cDC2",
        "cDC1",
        "cDC",
        "cDC2: MMP12hi",
        "MigDC (cDC2)",
        "cDC2: EREG+CCR7+",
        "cDC2_cycling",
        "pDC",
        "MoDC",
        "MigDC (cDC1)",
        "TransitionalDC",
    ),
    "Mast": ("Mast cell",),
    "Schwann": ("nmSchwann", "mSchwann"),
    "Melanocyte": ("Melanocyte",),
}
NAMES = {name: group for group, names in GROUPS.items() for name in names}
CONTROL = ("BEC", "competitor", "remaining")
EXCLUDE = sorted({*GENES, *xenium.EPITHELIAL, "RGS5", "CAV1"})
TABLE = base.OUT / "profile_support.tsv"
CODE = [base.SRC / name for name in ("sources.py", "fit.py", "base.py", "likelihood.py")]


def broad(name):
    if name.startswith(("F4", "F5", "F6")):
        return "Fib_other"
    if name.startswith("Sweat"):
        return "Sweat"
    if name.startswith("KC") and not ("HF" in name or "Seb" in name):
        return "KC"
    return NAMES.get(name, "excluded")


def align(roster, source):
    """Independently match segmented cells by region, barcode and both coordinates."""
    obs = pd.read_parquet(
        source.source(label(crosswalk.OBS)), columns=["sample", "cell_id", "x_um", "y_um", "annotation"]
    )
    obs = obs.loc[obs["sample"].isin(roster)].copy()
    obs["atlas_index"] = obs.index
    keys = ["cell_id", "x_um", "y_um", "sample"]
    require(not obs.duplicated(keys).any(), "Duplicate atlas source key")
    groups = {}
    inputs = {}
    for bundle in sorted({r["bundle"] for r in roster.values()}):
        names = [s for s, r in roster.items() if r["bundle"] == bundle]
        local = obs.loc[obs["sample"].isin(names)]
        raw = pd.read_parquet(
            source.source(label(RAW / "S-BIAD3788" / bundle / "cells.parquet")),
            columns=["cell_id", "x_centroid", "y_centroid", "transcript_counts"],
        )
        require(raw.cell_id.is_unique, "Duplicate segmentation key")
        matched = crosswalk.composite(raw, local)
        matched = matched.merge(local[[*keys, "atlas_index"]], on=keys, validate="1:1")
        require(
            matched.groupby("sample", observed=True).size().to_dict()
            == {s: roster[s]["expected"] for s in names},
            "Changed match counts",
        )
        matched["donor"] = matched["sample"].map({s: roster[s]["donor"] for s in names}).astype(str)
        path = sources.verify_matrix(bundle)
        inputs.update(hash_files([path]))
        m = likelihood.native(path).subset(raw.cell_id)
        require(np.array_equal(m.x.sum(axis=1).A1, raw.transcript_counts), "Cell count mismatch")
        group = matched.sort_values("atlas_index")
        groups[bundle] = (group, m.subset(group.cell_id))
    cells = pd.concat([g for g, _ in groups.values()], ignore_index=True)
    require(
        len(cells) == cells.atlas_index.nunique() == 274182 and len(obs) == 274185,
        "Unexpected number of cells in training",
    )
    return cells, groups, inputs


def read_counts(atlas, rows):
    """Read sparse X in consecutive blocks. Return only the source cells in caller order."""
    x = atlas["X"]
    ip = x["indptr"][:]
    n, p = map(int, x.attrs["shape"])
    require(
        n == 1654719
        and p == 4993
        and len(ip) == n + 1
        and ip[0] == 0
        and ip[-1] == len(x["indices"]) == len(x["data"]),
        "Unknown atlas dimensions",
    )
    require(np.min(rows) >= 0 and np.max(rows) < n, "Invalid atlas row")
    order = np.argsort(rows)
    sorted_rows = np.asarray(rows)[order]
    blocks = []
    for i in range(0, n, 25000):
        j = min(i + 25000, n)
        lo, hi = np.searchsorted(sorted_rows, [i, j])
        if lo == hi:
            continue
        region = slice(ip[i], ip[j])
        block = sparse.csr_matrix(
            (x["data"][region], x["indices"][region], ip[i : j + 1] - ip[i]), shape=(j - i, p)
        )
        z = block[sorted_rows[lo:hi] - i]
        require(
            ((z.data >= 0) & (z.data == np.rint(z.data)) & (z.data < 65536)).all(),
            "Non-integer or invalid source values",
        )
        blocks.append(z.astype(np.int32))
    return sparse.vstack(blocks, format="csr")[np.argsort(order)]


def pooled(counts, donor, types, donors, categories):
    """Sufficient statistics by donor and profile, never by slide or cell as a replicate."""
    grouped = np.zeros((len(donors), len(categories), counts.shape[1]), np.int64)
    support = np.zeros(grouped.shape[:2], np.int64)
    for d_idx, d in enumerate(donors):
        for t_idx, t in enumerate(categories):
            rows = (donor == d) & (types == t)
            support[d_idx, t_idx] = rows.sum()
            grouped[d_idx, t_idx] = np.asarray(counts[rows].sum(axis=0, dtype=np.int64)).ravel()
    return grouped, support


def fit():
    plan = base.plan()
    recipe = plan["profile_fit"]
    roster, _, source = sources.inventory()
    require(readj(base.LOCK)["training_roster_sha256"] == digest(roster), "Roster drift")
    if base.FIT.is_file():
        row = readj(base.FIT)
        verify(row["inputs"])
        verify(row["outputs"])
        print("Source profiles verified")
        return
    print("Matching external cells", flush=True)
    cells, groups, native_inputs = align(roster, source)
    input_files = {**source.inputs, **native_inputs, **hash_files([base.LOCK, base.PLAN, *CODE])}
    require(sha(sources.ATLAS) == sources.SHA256, "Changed atlas matrix")
    input_files[label(sources.ATLAS)] = sources.SHA256
    print("Checking atlas counts against raw matrices", flush=True)
    with h5py.File(sources.ATLAS, "r") as atlas:
        panel = pd.Index(atlas["var/_index"].asstr()[:])
        require(
            panel.is_unique
            and set(EXCLUDE) - set(panel) == {"CAV1"}
            and digest(sorted(panel))
            == "37f8504b88d82dfa29a59a41fca0a595b11cdb679a52f7fa17627cd7bc06453e",
            "Unrecognized atlas panel",
        )
        # The archived observations were extracted in X order. Confirm every selected ID.
        barcodes = crosswalk.obs_col(atlas["obs/cell_id"])[cells.atlas_index.to_numpy()]
        require(
            np.array_equal(np.asarray(barcodes).astype(str), cells.cell_id.astype(str)),
            "Atlas barcode order changed",
        )
        counts = read_counts(atlas, cells.atlas_index.to_numpy())
    cursor = 0
    markers = []
    for bundle, (group, m) in groups.items():
        expected = m.counts(panel)
        observed = counts[cursor : cursor + len(group)]
        require((expected != observed).nnz == 0, f"Atlas/native count mismatch for {bundle}")
        markers.extend(m.markers())
        cursor += len(group)
    require(cursor == len(cells), "Incomplete count audit")
    keep = ~panel.isin(EXCLUDE)
    fitted = counts[:, keep]
    print("Verified", len(cells), "cells and", counts.nnz, "nonzero counts")
    donor = cells.donor.to_numpy()
    donors = recipe["profile_donors"]
    require(sorted(set(donor)) == donors, "Unexpected fit donors")
    atlas_types = cells.annotation.astype(str).map(broad).to_numpy()
    marker_types = np.select(
        [np.asarray(markers) == k for k in ("blood", "lymphatic")], CONTROL[:2], default=CONTROL[2]
    )
    fields = {
        "version": plan["id"],
        "genes": panel[keep].to_numpy(dtype=str),
        "min_counts": recipe["min_assigned_q20"],
    }
    summary = []
    for name, types, cats in [
        ("atlas", atlas_types, recipe["types"]),
        ("marker", marker_types, CONTROL),
    ]:
        cube, n = pooled(fitted, donor, types, donors, cats)
        p = likelihood.profiles(cube, recipe["floor"])
        fields[name] = p
        fields[name + "_types"] = np.asarray(cats)
        for j, cat in enumerate(cats):
            summary.append(
                {
                    "model": name,
                    "class": cat,
                    "donors": int((cube[:, j].sum(1) > 0).sum()),
                    "cells": int(n[:, j].sum()),
                    "retained_transcripts": int(cube[:, j].sum()),
                }
            )
        # Independent averaging in gene-index order from per-donor count vectors.
        check = []
        for j in range(len(cats)):
            parts = [row / row.sum() for row in cube[:, j] if row.sum()]
            q = np.mean(parts, axis=0) + recipe["floor"]
            check.append(q / q.sum())
        np.testing.assert_allclose(check, p, rtol=0, atol=1e-14)
    buf = io.BytesIO()
    np.savez_compressed(buf, **fields)
    atomic(base.MODEL, buf.getvalue())
    tsv(pd.DataFrame(summary), TABLE)
    for flag in (True, False):
        likelihood.Caller.load(base.MODEL, marker_groups=flag)
    base.save_once(
        base.FIT,
        {
            **base.stamp(),
            "status": "verified",
            "plan_sha256": sha(base.PLAN),
            "inputs": input_files,
            "outputs": hash_files([base.MODEL, TABLE]),
            "donors": donors,
            "samples": len(roster),
            "bundles": len(groups),
            "matched": len(cells),
            "unmatched": sum(r["observed"] for r in roster.values()) - len(cells),
            "max_error_um": float(cells.error_um.max()),
            "atlas_genes": len(panel),
            "native_genes": 5001,
            "genes": int(keep.sum()),
            "excluded": sorted(set(EXCLUDE) & set(panel)),
            "absent_exclusions": sorted(set(EXCLUDE) - set(panel)),
            "atlas_nonzeros": counts.nnz,
            "native_count_mismatches": 0,
            "unrepresented": int((atlas_types == "excluded").sum()),
            "cells_by_donor": cells.groupby("donor").size().to_dict(),
            "joint_annotation": True,
            "stage_ii_allowed": False,
        },
    )
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    fit()
