"""Extract matched display crops without writing to any sealed study input or result."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np

from arborst.common import output_dir, readj, require, resolve, sha, writej

CACHE = Path("runs/cache/illustrated")
CHUNKS = CACHE / "sections"
METHODS = ("union", "A", "B", "C")
KINDS = ("blood", "lymphatic")
LINK = "manifests/field_linkage.tsv"
LABELS = ["blood_wall", "blood_lumen", "lymphatic_wall", "lymphatic_lumen"]
STEM = "ArborST_methods"
PIN = "af6563b157cdce502022bb9e798b4e16d8645119eee4b6bf446b4b79916282da"
SCALE = {
    "percentiles": [1.0, 99.8],
    "gamma": 0.68,
    "population": "Registered dermal domain in all evaluation fields on the same section",
}
SIDE = 192


class Frozen:
    """Use the existing Step 07 digest to authenticate each original byte stream."""

    def __init__(self):
        self.bound = {}
        self.inputs = {}
        parent = None
        for n in range(1, 8):
            path = Path(f"runs/{n:02d}.json")
            d = readj(path)
            require(
                d["mode"] == "full" and d["stage"] == n and d["parent_sha256"] == parent,
                f"Changed receipt {path}",
            )
            for key in ("input_hashes", "output_hashes", "config_hashes", "source_hashes"):
                for file, digest in d[key].items():
                    require(digest == self.bound.setdefault(file, digest), "Conflicting digests")
            parent = sha(path)
        require(parent == PIN, "This illustration belongs to the original Stage I release")
        self.inputs[str(path)] = parent
        release = readj(self.source("results/stage1_release.json"))
        require(not release["stage_ii_allowed"] and not release["qualified"], "Changed scope")

    def source(self, key, digest=None):
        key = str(key)
        p = resolve(key)
        require(
            key in self.bound and (digest is None or digest == self.bound[key]),
            f"File is outside the frozen roster or has a different digest {key}",
        )
        if key not in self.inputs:
            observed = sha(p)
            require(observed == self.bound[key], f"Changed artifact {key}")
            self.inputs[key] = observed
        return p

    def rows(self, key):
        with self.source(key).open(newline="", encoding="utf8") as f:
            return list(csv.DictReader(f, delimiter="\t"))


def display_order(rows):
    roster = {}
    keep = [r for r in rows if r["review_use"] == "evaluation"]
    require(len(keep) == 208 and len({r["field_id"] for r in keep}) == 208, "Evaluation roster")
    for sample, prefix, expected in [("primary", "P", 144), ("challenge", "C", 64)]:
        ids = sorted(
            [r["field_id"] for r in keep if r["sample"] == sample],
            key=lambda fid: hashlib.sha256(("ArborST display v1|" + fid).encode()).hexdigest(),
        )
        require(len(ids) == expected, "Unexpected sample size")
        roster.update({fid: f"{prefix}{i:03d}" for i, fid in enumerate(ids, 1)})
    return roster


def eligible(r):
    return (r["design"], r["role"], r["variant"]) == ("LODO", "test", "base") and r["method"] in METHODS


def arrays(path, data):
    """Keep completed arrays separate from partially written files."""
    output_dir(path.parent)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        np.savez_compressed(tmp, **data)
    os.replace(tmp.name, path)


def rosters(source):
    rows = source.rows(LINK)
    names = display_order(rows)
    roster = {r["field_id"]: r for r in rows if r["review_use"] == "evaluation"}
    sections = sorted({r["section"] for r in roster.values()})
    require(len(sections) == 20, "Unexpected test sections")
    return names, roster, sections


def normalize(x, domain):
    """One monotone transfer per stain per section, fixed across methods and field views."""
    lo, hi = np.percentile(x[domain], SCALE["percentiles"])
    require(np.isfinite([lo, hi]).all() and hi > lo, "Degenerate stain range")
    norm = np.clip((x.astype(np.float64) - lo) / (hi - lo), 0.0, 1.0)
    return np.rint(255 * norm ** SCALE["gamma"]).astype(np.uint8), [float(lo), float(hi)]


def section_extract(index):
    s = Frozen()
    names, roster, sections = rosters(s)
    section = sections[index]
    ids = [fid for fid in names if roster[fid]["section"] == section]
    donors = {roster[f]["donor"] for f in ids}
    require(len(donors) == 1 and not donors.intersection(["BK22", "BK25"]), "Ineligible donor")
    donor = next(iter(donors))
    test = [r for r in s.rows("manifests/folds.tsv") if r["design"] == "LODO"]
    [fold] = [
        r["fold"]
        for r in test
        if r["role"] == "test" and r["section"] == section and r["donor"] == donor
    ]
    require(
        all(r["role"] == "test" for r in test if r["fold"] == fold and r["donor"] == donor),
        "Fold leakage",
    )
    grid = readj(s.source(f"data/derived/inputs/{section}/grid.json"))["grid"]
    require(grid["pitch"] == 1, "Unexpected display pitch")
    shape = tuple(grid["shape"])
    labels = np.array([names[fid] for fid in ids])
    keys = [tuple(map(int, [roster[fid]["y_px"], roster[fid]["x_px"]])) for fid in ids]
    boxes = [np.s_[y : y + SIDE, x : x + SIDE] for y, x in keys]
    require(all(int(roster[f]["width_um"]) == SIDE for f in ids), "Incorrect field dimensions")
    require(
        all(0 <= y <= shape[0] - SIDE and 0 <= x <= shape[1] - SIDE for y, x in keys), "Off-grid crop"
    )

    def crops(a):
        require(a.shape[-2:] == shape, "Mismatched spatial arrays")
        return np.stack([a[(..., *sl)] for sl in boxes])

    ref = f"data/derived/references/{section}"
    require(readj(s.source(ref + "/weak.json"))["labels"] == LABELS, "Unexpected reference order")
    with np.load(s.source(ref + "/weak.npz"), allow_pickle=False) as w:
        state = crops(w["state"][::2])
        domain = crops(w["domain"])
        require(domain.dtype == bool and np.isin(state, [-1, 0, 1]).all(), "Reference schema")
    known = state >= 0
    require(not np.any(known & ~domain[:, None]), "Known state outside domain")
    paths = [
        f"data/derived/inputs/{section}/dapi.npy",
        f"data/derived/registration/{section}/cd31.npy",
        f"data/derived/registration/{section}/podoplanin.npy",
    ]
    planes, limits = [], []
    for key in paths:
        z, lim = normalize(crops(np.load(s.source(key), mmap_mode="r", allow_pickle=False)), domain)
        planes.append(z)
        limits.append(lim)
    stains = np.stack(planes, 1)
    ledger = [
        r
        for r in s.rows("results/metrics/frozen_predictions.tsv")
        if eligible(r) and r["section"] == section
    ]
    preds = [state > 0]
    for method in METHODS:
        [r] = [r for r in ledger if r["method"] == method]
        require(r["fold"] == fold and r["donor"] == donor, "Wrong test split")
        with np.load(s.source(r["path"] + "/masks.npz", r["masks_sha256"]), allow_pickle=False) as z:
            mask = crops(z["masks"][::2])
            support = crops(z["support"])
            require(
                mask.dtype == bool
                and mask.shape == known.shape
                and not (mask & ~support[:, None]).any(),
                "Invalid masks or support",
            )
            preds.append(mask)
    masks = np.stack(preds, 1)
    rows = [r for r in s.rows("results/metrics/fields.tsv") if eligible(r) and r["section"] == section]
    require(len(rows) == len(ids) * 8, "Incomplete field metrics")
    lookup = {(r["field_id"], r["method"], r["lineage"]): r for r in rows}
    f1 = np.full((len(ids), 4, 2), np.nan)
    for i, fid in enumerate(ids):
        for m, method in enumerate(METHODS):
            for k, kind in enumerate(KINDS):
                r = lookup[fid, method, kind]
                require(
                    r["sample"] == roster[fid]["sample"] and r["fold"] == fold and r["donor"] == donor,
                    "Field lookup mismatch",
                )
                val = float(r["boundary_f1_5um"] or "nan")
                require(
                    (np.isnan(val) and float(r["ref_um"]) + float(r["pred_um"]) == 0) or 0 <= val <= 1,
                    "Invalid F1",
                )
                f1[i, m, k] = val
    payload = {"labels": labels, "stains": stains, "masks": masks, "known": known, "f1": f1}
    dest = output_dir(CHUNKS) / f"{index:02}.npz"
    arrays(dest, payload)
    writej(
        dest.with_suffix(".json"),
        {
            "source_sha256": s.inputs,
            "section": section,
            "grid": grid,
            "labels": labels,
            "n": len(ids),
            "scale": SCALE,
            "limits": limits,
            "script_sha256": sha(Path(__file__)),
            "job": os.environ.get("SLURM_JOB_ID"),
            "arrays_sha256": sha(dest),
        },
    )
    print(
        section,
        index,
        "fields",
        len(ids),
        "proxy pixels",
        int(preds[0].sum()),
        "limits",
        limits,
        flush=True,
    )


def aggregate(selection=None):
    s = Frozen()
    roster, _, sections = rosters(s)
    records = {}
    chunks = []
    for i, name in enumerate(sections):
        path = CHUNKS / f"{i:02}.npz"
        r = readj(path.with_suffix(".json"))
        require(
            r["section"] == name and sha(path) == r["arrays_sha256"] and r["scale"] == SCALE,
            f"Stale field cache {name}",
        )
        for p, digest in r["source_sha256"].items():
            require(s.bound.get(p, s.inputs.get(p)) == digest, "Mismatched input digests")
        records[name] = r
        with np.load(path, allow_pickle=False) as z:
            chunks.append({k: z[k] for k in z.files})
    labels = np.concatenate([c["labels"] for c in chunks])
    require(len(labels) == len(roster) and set(labels) == set(roster.values()), "Incomplete displays")
    pos = {v: i for i, v in enumerate(labels)}
    index = [pos[v] for v in roster.values()]
    data = {k: np.concatenate([c[k] for c in chunks])[index] for k in chunks[0]}
    figs = {}
    if selection:
        for row in readj(selection):
            require(row["label"] in pos and row["label"] not in figs, "Unknown or repeated view")
            figs[row["label"]] = row["figure"]
        require(len(set(figs.values())) == len(figs), "Ambiguous figure tags")
    data["figures"] = np.array([figs.get(v, "") for v in data["labels"]])
    out = CACHE / ("viewer.npz" if selection else "gallery.npz")
    arrays(out, data)
    writej(
        out.with_suffix(".json"),
        {
            "mode": "full",
            "parent": PIN,
            "observations": len(labels),
            "selection_sha256": sha(selection) if selection else None,
            "records": records,
            "inputs": s.inputs,
            "sha256": sha(out),
            "script_sha256": sha(Path(__file__)),
            "job": os.environ.get("SLURM_JOB_ID"),
        },
    )
    print(f"{out} written with {len(labels)} matched fields and {len(figs)} selected examples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["section", "aggregate"])
    parser.add_argument("--index", type=int, default=os.getenv("SLURM_ARRAY_TASK_ID"))
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    if args.action == "section":
        section_extract(args.index)
    else:
        aggregate(args.selection)
