"""Join CellAtlas.io to release cells by validated region, barcode and XY evidence."""

from __future__ import annotations

import h5py
import numpy as np
import pandas as pd

from .common import DER, MAN, output_dir, require, tsv

OBS = DER / "audit" / "atlas_obs.parquet"


def obs_col(col):
    if isinstance(col, h5py.Group):
        return pd.Categorical.from_codes(col["codes"][:], col["categories"].asstr()[:])
    if col.dtype.kind in "SO":
        return col.asstr()[:]
    return col[:]


def extract_obs(h):
    wanted = dict(
        sample_id="sample",
        cell_id="cell_id",
        x_centroid="x_um",
        y_centroid="y_um",
        lvl5_annotation="annotation",
        **{
            "Sanger patient ID": "donor",
            "Drug": "drug",
            "Timepoint": "timepoint",
            "dataset_id": "dataset",
            "Site_status": "site_status",
            "atlas_status": "atlas_status",
            "tech": "tech",
        },
    )
    d = pd.DataFrame({new: obs_col(h["obs"][k]) for k, new in wanted.items()})
    require(d[["sample", "cell_id", "x_um", "y_um"]].notna().all().all(), "Missing observation keys")
    output_dir(OBS.parent)
    d.to_parquet(OBS.with_suffix(".tmp"), index=False, compression="zstd")
    OBS.with_suffix(".tmp").replace(OBS)
    g = d.groupby("sample", observed=True)
    fields = ["donor", "timepoint", "drug", "dataset", "site_status", "atlas_status", "tech"]
    a = g[fields].agg(lambda x: "|".join(sorted(set(x.dropna().astype(str)))))
    a["n_cells"] = g.size()
    a["duplicated_ids"] = g.size() - g.cell_id.nunique()
    tsv(a.reset_index(), MAN / "atlas_samples.tsv")
    print("observations", len(d), "samples", len(a), "duplicate keys", a.duplicated_ids.sum())


# For release matching only. Atlas fields never enter the predictor loader.
def composite(cells, atlas):
    """Barcode + two subpixel coordinates, then unique per-region adjudication.

    Quantisation is fine (0.001 µm) relative to the Xenium pitch. Identical keys
    in multiple observations or duplicate raw IDs are omitted. The region/sample
    link is accepted only at the group level, with metadata agreement.
    """
    q = cells[["cell_id", "x_centroid", "y_centroid"]].copy()
    a = atlas[["sample", "cell_id", "x_um", "y_um", "annotation"]].copy()
    keys = ["cell_id", "qx", "qy"]
    q["raw_row"] = np.arange(len(q))
    for fr, stem in ((q, "_centroid"), (a, "_um")):
        fr["cell_id"] = fr.cell_id.astype(str)
        for axis in "xy":
            fr["q" + axis] = np.rint(fr[axis + stem] * 1000).astype(np.int64)
    q = q[~q.cell_id.duplicated(keep=False)]
    a = a[~a.duplicated(keys, keep=False)]
    m = q.merge(a, how="inner", on=keys, validate="1:1")
    m["error_um"] = np.hypot(m.x_centroid - m.x_um, m.y_centroid - m.y_um)
    return m.loc[m.error_um <= 0.001].drop(columns=["qx", "qy"])


def atlas_donor(sample, donor=""):
    import re

    if donor and not pd.isna(donor):
        return donor
    # Fallback is a candidate, checked against the named raw region and XY keys.
    codes = set(re.findall(r"(?<![A-Z0-9])((?:BK|CE|AX)\d+)(?=[-_])", sample))
    return next(iter(codes)) if len(codes) == 1 else ""


def class_map(label):
    import re

    if pd.isna(label) or label in ("", "Unassigned", "unassigned", "unknown"):
        return "uncertain"
    if label in {"VE1_Art", "VE2", "VE3_Ven", "VE3_Ven_APLN+", "VE4_Cap"}:
        return "blood"
    if label == "LE":
        return "lymphatic"
    if label.startswith("VE"):
        return "uncertain"
    if re.match(r"^(?:T$|TRM_|Tc|T_|Th|Tnaive|Treg)", label):
        return "T_cell"
    if re.match(r"^(?:cDC|MigDC|MoDC|TransitionalDC|pDC|LC$)", label):
        return "dendritic"
    if re.match(r"^F\d", label):
        return "fibroblast"
    return "other"


def match_regions(bundles, mode):
    from .acquire import PILOT, receipt, verify_file
    from .common import RAW, readj, readtsv

    # The candidate set includes single- and multi-donor regions. Donor fields in
    # the atlas are absent for the validation data. Never pool cells by barcode.
    summary = readtsv(MAN / "atlas_samples.tsv", keep_default_na=False).set_index("sample")
    summary["donor"] = [atlas_donor(k, r.donor) for k, r in summary.iterrows()]
    d = pd.read_parquet(OBS, columns=["sample", "cell_id", "x_um", "y_um", "annotation"])
    tsv(
        pd.DataFrame(
            [
                dict(
                    label=s, group=class_map(s), permitted_as_mask=class_map(s) in ("blood", "lymphatic")
                )
                for s in sorted(d.annotation.cat.categories)
            ]
        ),
        MAN / "classes.tsv",
    )
    sub = {k: v for k, v in d.groupby("sample", observed=True)}
    samples = {}
    for name, r in summary.iterrows():
        samples.setdefault(r.donor, []).append(name)
    dst = output_dir(DER / "audit" / "matches")
    records = []
    for b in bundles.itertuples():
        if mode == "pilot" and b.region_raw != PILOT:
            continue
        p = RAW / "S-BIAD3788" / b.bundle / "cells.parquet"
        if not p.exists():
            continue
        check = readj(receipt(p))
        verify_file(p, check["bytes"], check["sha256"])
        raw = pd.read_parquet(p, columns=["cell_id", "x_centroid", "y_centroid"])
        donors = set(b.donor_raw.split(";"))
        possible = [z for donor in sorted(donors) for z in samples.get(donor, [])]
        if not possible:
            continue
        a = pd.concat([sub[k] for k in possible], ignore_index=True)
        m = composite(raw, a)
        m["bundle"] = b.bundle
        for sample, g in m.groupby("sample", observed=True):
            meta = summary.loc[sample]
            n = int(meta.n_cells)
            count = len(g)
            records.append(
                dict(
                    sample=sample,
                    donor=meta.donor,
                    bundle=b.bundle,
                    site_status=meta.site_status,
                    raw_n=len(raw),
                    raw_duplicate=int(raw.cell_id.duplicated().sum()),
                    atlas_n=n,
                    n_exact=count,
                    fraction_of_sample=count / n,
                    max_error_um=g.error_um.max(),
                    accepted=count >= 20,
                    reason="" if count >= 20 else "isolated_coordinate_collision",
                    n_blood=int(g.annotation.astype(str).map(class_map).eq("blood").sum()),
                    n_lymphatic=int(g.annotation.eq("LE").sum()),
                )
            )
        if b.scan:
            m = m[m.groupby("sample", observed=True).cell_id.transform("size") >= 20]
            m[["sample", "cell_id", "error_um", "raw_row", "annotation", "bundle"]].to_parquet(
                dst / (b.bundle + ".parquet"), index=False
            )
    frame = pd.DataFrame(records)
    require(len(frame) > 0, "No exact matches to processed cells")
    return frame
