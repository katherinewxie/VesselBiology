"""Verify a complete pre-scoring prediction ledger, then seal it against edits."""

from __future__ import annotations

import os
import resource
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import design, metrics, profiles, score_fields
from .audit import paths
from .common import (
    DER,
    digest,
    hash_files,
    label,
    output_dir,
    readj,
    readtsv,
    require,
    resolve,
    sha,
    tsv,
    verify,
    writej,
)
from .runner import record_path, validate

LEDGER = [
    "fold",
    "design",
    "section",
    "donor",
    "role",
    "method",
    "variant",
    "path",
    "masks_sha256",
    "profiles_sha256",
    "probability_sha256",
]
CACHE_FILES = ["fields", "objects", "curves", "context", "centroids", "coverage"]


def root(mode):
    return output_dir(paths(mode)[2] / "metrics")


def expected_splits(frame, cfg, mode):
    """Enumerate all required cells of the method × role array independently of exported files."""
    required = set()
    design.check_folds(frame, cfg["design"]["development_donor"])
    pilot = mode == "pilot"
    for f in frame.itertuples():
        if not pilot and f.role not in ("validation", "test"):
            continue
        methods = (
            cfg["training"]["slide_models"] if f.design == "slide" else cfg["training"]["model_order"]
        )
        for method in ["union", "A", *methods]:
            roles = (
                (["test"] if method in ("A", "union") else ["test", "validation"]) if pilot else [f.role]
            )
            for role in roles:
                names = ["base"]
                if f.design != "slide" and role == "test":
                    if method == "A":
                        names.extend(cfg["geometry"]["sensitivities"])
                    elif method in ("B", "C"):
                        names.extend(["control", "call_dropout", "scale"])
                        if method == "C":
                            names.extend(["rna_thinning", "smoothing"])
                required.update((f.fold, f.design, f.section, f.donor, role, method, v) for v in names)
    return required


def check_design(table, frame, cfg, mode):
    expected = expected_splits(frame, cfg, mode)
    actual = set(table[LEDGER[:7]].itertuples(index=False, name=None))
    require(
        table.path.is_unique and len(actual) == len(table), "Duplicate output or repeated prediction"
    )
    require(
        expected == actual,
        f"Incomplete or leaking predictions. Missing {len(expected - actual)}, unexpected {len(actual - expected)}",
    )
    return len(expected)


def manifest(mode):
    base = paths(mode)[2]
    g = readtsv(base / "geometry_predictions.tsv", keep_default_na=False)
    t = readtsv(base / "training_predictions.tsv", keep_default_na=False)
    t = t.rename(columns={"perturbation": "variant"})
    g.loc[g.variant.eq("main"), "variant"] = "base"
    if mode == "pilot":
        g.loc[g.role.eq("development"), "role"] = "test"
    g["probability_sha256"] = ""
    a = pd.concat([g[LEDGER], t[LEDGER]], ignore_index=True)
    return a.sort_values(LEDGER[:7]).reset_index(drop=True)


def validate_binding(table, hashes):
    for row in table.itertuples():
        d = resolve(row.path)
        required = [("masks.npz", row.masks_sha256), ("profiles.parquet", row.profiles_sha256)]
        if row.method not in ("A", "union"):
            required.append(("probability.npz", row.probability_sha256))
        for name, value in required:
            require(
                value and hashes.get(label(d / name)) == value,
                "Prediction missing from frozen upstream release",
            )
        require(label(d / "profiles.json") in hashes, "Missing profile metadata")


def receipts(mode, deep=False):
    files = {}
    for i in range(1, 6):
        rec = validate(i, mode, deep)
        require(i == 3 or rec["status"] == "complete", "An upstream computation is incomplete")
        files.update(rec["output_hashes"])
        if deep:
            print("Validated", mode, i, flush=True)
    return files


def freeze(mode):
    """Called once before worker execution. Verify all data, fits and predictions."""
    folder = root(mode)
    lock = folder / "freeze.json"
    if lock.exists():
        read_lock(mode)
        return lock
    hashes = receipts(mode, True)
    frame = design.folds(mode)
    cfg = design.protocol(mode)
    table = manifest(mode)
    n = check_design(table, frame, cfg, mode)
    validate_binding(table, hashes)
    reader = readj(paths(mode)[2] / "reader_status.json")
    require(
        reader["status"] == "pending" and not reader["verified_reads"],
        "Review scope before independent scoring",
    )
    dst = folder / "frozen_predictions.tsv"
    tsv(table, dst)
    idx = hash_files(
        [
            dst,
            design.SPEC,
            design.folder(mode) / "design_lock.json",
            design.folder(mode) / "field_linkage.tsv",
            paths(mode)[2] / "reader_status.json",
            paths(mode)[2] / "geometry_predictions.tsv",
            paths(mode)[2] / "training_predictions.tsv",
            *(record_path(i, mode) for i in range(1, 6)),
        ]
    )
    seal = dict(
        mode=mode,
        manifest=idx,
        n_predictions=n,
        reference="registered_protein_proxy",
        independent_readings=reader["verified_reads"],
        protocol_sha256=sha(design.SPEC),
        sections=sorted(table.section.unique()),
        epoch="before_outer_scoring",
    )
    writej(lock, {**seal, "digest": digest(seal)})
    print("Sealed", n, "prediction sets", flush=True)
    return lock


def read_lock(mode):
    uri = root(mode) / "freeze.json"
    seal = readj(uri)
    code = seal.pop("digest")
    require(digest(seal) == code and seal["mode"] == mode, "Corrupt prediction lock")
    verify(seal["manifest"])
    table = readtsv(root(mode) / "frozen_predictions.tsv", keep_default_na=False)
    require(len(table) == seal["n_predictions"], "Scoring roster changed")
    return table


def get_fields(mode, section):
    f = readtsv(design.folder(mode) / "field_linkage.tsv", keep_default_na=False)
    f = f.loc[f.section.eq(section)].copy()
    if mode == "pilot":
        # Only full image patches in the disjoint demonstration strip.
        meta = readj(DER / "network" / mode / "inputs" / section / "channels.json")
        wins = np.asarray(meta["windows"]["test"])
        coverage = profiles.covered(tuple(meta["grid"]["shape"]), wins, 256)
        f = f.loc[[coverage[score_fields.sl(q)].all() for q in f.itertuples()]]
        require(len(f) > 0 and f["sample"].eq("primary").any(), "Pilot strip has no assigned fields")
    else:
        require(
            set(f.review_use) == {"evaluation"} and not f.donor.eq("BK22").any(),
            "Development tissue in outer scoring",
        )
    return f.reset_index(drop=True)


def select_rows(table, s):
    """The outer results use the registered variants. Inner screening compares only A/B/C."""
    sub = table.loc[table.section.eq(s)]
    test = sub.role.eq("test")
    inner = (
        sub.role.eq("validation")
        & sub.design.ne("pilot")
        & sub.method.isin(["A", "B", "C"])
        & sub.variant.eq("base")
    )
    return sub[test | inner]


def cache(mode, s):
    return DER / "benchmark" / mode / s


def measure(mode, s, force=False):
    table = read_lock(mode)
    rows = select_rows(table, s)
    cfg = design.protocol(mode)
    references = receipts(mode, False)
    validate_binding(rows, references)
    fields = get_fields(mode, s)
    require(len(fields) and set(fields.donor) == set(rows.donor), "Prediction and field keys disagree")
    src = score_fields.inputs(s, fields.bundle.iloc[0], mode)
    for p in src:
        require(references.get(label(p)) == sha(p), f"Reference not sealed {p}")
    start = time.monotonic()
    code = digest(
        [sha(f) for f in (score_fields.__file__, metrics.__file__, profiles.__file__, __file__)]
    )
    key = digest([code, mode, s, sha(root(mode) / "freeze.json")])
    dst = output_dir(cache(mode, s))
    done = dst / "measured.json"
    if done.exists() and not force:
        old = readj(done)
        if key == old["key"]:
            verify(old["hashes"])
            return old
    section = score_fields.SectionScore(s, fields, mode, cfg)
    print("Measuring", s, len(rows), "prediction sets", len(fields), "fields", flush=True)
    for row in rows.itertuples(index=False):
        d = resolve(row.path)
        names = ["masks.npz", "profiles.parquet", "profiles.json"]
        if row.method not in ("A", "union"):
            names.append("probability.npz")
        for name in names:
            require(sha(d / name) == references[label(d / name)], "A prediction changed after sealing")
        section.score(row)
        print("Measured", row.fold, row.method, row.variant, flush=True)
    outs = []
    with tempfile.TemporaryDirectory(dir=dst) as tmp:
        for name, data in zip(
            CACHE_FILES,
            [
                section.records,
                section.instances,
                section.pr,
                section.meta,
                section.centroid_rows,
                section.coverage,
            ],
            strict=True,
        ):
            out = Path(tmp) / (name + ".parquet")
            pd.DataFrame(data).to_parquet(out, compression="zstd", index=False)
            outs.append(dst / out.name)
        for p in outs:
            (Path(tmp) / p.name).replace(p)
    rec = dict(
        key=key,
        section=s,
        reference_inputs=hash_files(src),
        hashes=hash_files(outs),
        columns=section.raw_columns,
        n_sets=len(rows),
        n_fields=len(fields),
        mode=mode,
        seconds=time.monotonic() - start,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        job_id=os.getenv("SLURM_JOB_ID", "foreground"),
    )
    writej(done, rec)
    return rec


def worker(args):
    if args.phase == "freeze":
        require(args.index is None, "A single freeze controller is required")
        freeze(args.mode)
        return
    require(args.phase == "measure", "Unknown benchmark phase")
    sections = sorted(read_lock(args.mode).section.unique())
    if args.index is not None:
        require(0 <= args.index < len(sections), "Unknown section index")
        sections = [sections[args.index]]
    for s in sections:
        measure(args.mode, s, args.force)
