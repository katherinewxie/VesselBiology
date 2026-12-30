"""Prospective partitioning. This module is also used by isolated GPU workers."""

from __future__ import annotations

import pandas as pd

from .common import (
    CFG,
    MAN,
    atomic,
    digest,
    hash_files,
    load_yaml,
    readj,
    readtsv,
    require,
    sha,
    verify,
    writej,
)
from .runner import record_path

SPEC = CFG / "protocol.yaml"
CHECKSUM = CFG / "protocol.sha256"
COLUMNS = ["section", "donor", "scan", "slide", "bundle", "block", "time", "condition", "table_ids"]


def folder(mode):
    require(mode in ("pilot", "full"), "Unknown study mode")
    return MAN / "pilot" if mode == "pilot" else MAN


def build_folds(roster, config, mode):
    """Apply the predeclared rotation. No data-dependent balancing or label lookup."""
    dev = config["design"]["development_donor"]
    require(roster.section.is_unique and not roster[COLUMNS].isna().any().any(), "Invalid roster")
    require((roster.role.eq("development") == roster.donor.eq(dev)).all(), "Development assignment")
    base = roster[COLUMNS].copy().sort_values(["donor", "section"]).reset_index(drop=True)
    if mode == "pilot":
        require(base.section.tolist() == [config["design"]["development_section"]], "Wrong pilot")
        return base.assign(
            fold="pilot", design="pilot", role="development", shared_scan=False, shared_bundle=False
        )
    eligible = base.loc[base.donor.ne(dev)]
    require((eligible.groupby("donor").scan.nunique() == 1).all(), "Donor spans evaluation scans")
    scans = {s: sorted(set(t.donor)) for s, t in eligible.groupby("scan")}
    require(
        len(scans) == 2 and all(len(g) == 4 for g in scans.values()),
        "Revisit split design for new cohort",
    )
    parts = []

    def assign(fold, design, test, validation):
        require(not (set(test) & set(validation)), "Inner and outer donors overlap")
        a = base.assign(fold=fold, design=design, role="train")
        a.loc[a.donor.eq(dev), "role"] = "development"
        a.loc[a.donor.isin(test), "role"] = "test"
        a.loc[a.donor.isin(validation), "role"] = "validation"
        inner = a[a.role.isin(["train", "validation"])]
        outer = a[a.role.eq("test")]
        for c in ("scan", "bundle"):
            a["shared_" + c] = a[c].isin(set(inner[c]) & set(outer[c])) & a.role.ne("development")
        parts.append(a)

    for j, (s, ds) in enumerate(scans.items()):
        other = list(scans.values())[1 - j]
        for i, d in enumerate(ds):
            assign("lo_" + d, "LODO", [d], [ds[(i + 1) % len(ds)], other[i]])
    for j, (s, ds) in enumerate(scans.items()):
        assign("slide_" + s, "slide", ds, [list(scans.values())[1 - j][j]])
    return pd.concat(parts, ignore_index=True)


def check_folds(frame, dev="BK22"):
    required = set(COLUMNS + ["fold", "design", "role", "shared_scan", "shared_bundle"])
    require(required <= set(frame) and len(frame) > 0, "Incomplete design")
    require(not frame.duplicated(["section", "fold"]).any(), "Duplicate section within a fold")
    require((frame.groupby(["fold", "donor"]).role.nunique() == 1).all(), "Donor leakage")
    require((frame.groupby("section").donor.nunique() == 1).all(), "Section changed donor")
    require((frame.role.eq("development") == frame.donor.eq(dev)).all(), "Development donor leaked")
    require(set(frame.role) <= {"train", "test", "validation", "development"}, "Unknown role")
    require(set(frame.design) <= {"LODO", "slide", "pilot"}, "Unknown study design")
    if set(frame.design) == {"pilot"}:
        require(len(frame) == 1 and frame.role.iloc[0] == "development", "Pilot leakage")
        return
    require(set(frame.design) == {"LODO", "slide"}, "Missing held-out design")
    for name, a in frame.groupby("fold"):
        require(set(a.section) == set(frame.section) and a.design.nunique() == 1, "Partial fold")
        counts = a.groupby("role").donor.nunique().to_dict()
        if a.design.iloc[0] == "LODO":
            require(
                counts == {"train": 5, "validation": 2, "test": 1, "development": 1},
                "Invalid donor counts",
            )
            require(a.loc[a.role.eq("validation"), "scan"].nunique() == 2, "Unbalanced validation scans")
        else:
            require(
                counts == {"train": 3, "validation": 1, "test": 4, "development": 1},
                "Invalid slide split",
            )
            require(
                set(a.loc[a.role.eq("test"), "scan"]).isdisjoint(
                    a.loc[a.role.isin(["train", "validation"]), "scan"]
                ),
                "Slide leakage",
            )
    for scheme, a in frame.groupby("design"):
        eligible = a.loc[a.role.ne("development")]
        h = eligible[eligible.role.eq("test")]
        require(
            h.section.is_unique and set(h.section) == set(eligible.section), "Incomplete outer testing"
        )
        if scheme == "LODO":
            require(
                (eligible[eligible.role.eq("validation")].groupby("section").size() == 2).all(),
                "Inner rotation failed",
            )


def cohort_assignment(frame, records):
    """Tag even unpaired publication rows to prevent recruiting a held-out repeat."""
    require(records.table_id.is_unique, "Nonunique publication row")
    paired = frame[["section", "table_ids"]].drop_duplicates().set_index("section").table_ids
    by_record = (
        paired.str.split("|", regex=False)
        .explode()
        .reset_index()
        .groupby("table_ids")
        .section.agg(lambda x: "|".join(sorted(set(x))))
    )
    extra = []
    for fold, a in frame.groupby("fold"):
        m = a[["donor", "role"]].drop_duplicates().set_index("donor").role
        d = records[["table_id", "donor", "block", "time", "replicate", "level", "condition"]].copy()
        d["fold"] = fold
        d["donor_role"] = d.donor.map(m).fillna("outside")
        d["paired_sections"] = d.table_id.map(by_record).fillna("")
        d["paired"] = d.paired_sections.ne("")
        extra.append(d)
    return pd.concat(extra, ignore_index=True)


def freeze(mode, files):
    """Write the lock before model development. Refuse a changed study version."""
    h = sha(SPEC)
    if CHECKSUM.exists():
        require(
            CHECKSUM.read_text() == f"{h}  configs/protocol.yaml\n",
            "Protocol changed. Start a new version.",
        )
    else:
        atomic(CHECKSUM, f"{h}  configs/protocol.yaml\n")
    lock = folder(mode) / "design_lock.json"
    record = {"mode": mode, "protocol_sha256": h, "files": hash_files(files)}
    record["digest"] = digest(record)
    if lock.exists():
        require(readj(lock) == record, "Existing study design is frozen")
    else:
        writej(lock, record)
    return lock


def protocol(mode="full"):
    lock = folder(mode) / "design_lock.json"
    x = readj(lock)
    reference = x.pop("digest")
    require(digest(x) == reference and x["mode"] == mode, "Design lock corrupt")
    h = sha(SPEC)
    require(
        h == x["protocol_sha256"] and CHECKSUM.read_text() == f"{h}  configs/protocol.yaml\n",
        "Protocol hash mismatch",
    )
    # After release the receipt also binds the digest, protecting against an edited lock.
    receipt = record_path(3, mode)
    if receipt.exists():
        from .common import label

        require(readj(receipt)["output_hashes"].get(label(lock)) == sha(lock), "Altered design receipt")
    verify(x["files"])
    return load_yaml(SPEC)


def folds(mode="full"):
    cfg = protocol(mode)
    table = readtsv(folder(mode) / "folds.tsv", keep_default_na=False, dtype={"slide": str})
    check_folds(table, cfg["design"]["development_donor"])
    return table
