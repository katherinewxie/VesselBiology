"""Recover the UCI tumor-patch matches. Only the optional audit needs the private ledgers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .recover_mouse import HIGH_RES, check_local, require, verify
else:
    from recover_mouse import HIGH_RES, check_local, require, verify

RECORD = f"{HIGH_RES}/matched.json"
RECORD_SHA = "3ad5a33d49534a327ffa24d2fdc5afb9020d37198bdad1a7c7fe23018d5f91cc"
SAMPLES = ("yummer_tumor", "yummer_resistance")
FEATURES = {
    "edge_um": "Mean distance to tumor-region edge (µm)",
    "score": "Mean tumor score (per 10,000)",
    "cell_mm2": "Cell density (cells/mm²)",
    "immune": "Immune marker fraction (%)",
    "matrix": "Matrix marker fraction (%)",
    "median_counts": "Median transcripts per cell",
}
DENSITY = ("profile_mm2", "multi_mm2", "four_mm2")
COVERAGE = ("wall_pct", "multi_pct", "four_pct")
DENSITY_DISPLAY = (*DENSITY, "small_mm2")
COVERAGE_DISPLAY = (*COVERAGE, "small_pct")
# Column order for the independent pixel and anchor check against the field ledger.
COUNTS = ("area", "profiles", "multi", "four", "wall", "multi_wall", "four_wall")


def digest(values):
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":")).encode()
    ).hexdigest()


def replay(root, data):
    """Re-run the archived solver on eligible fields, without supplying any wall measurements."""
    from yummer.tumor import pairs

    check_local(root, data)
    folder = root / "results/yummer/tumor"

    def read(name):
        with (folder / name).open() as stream:
            return list(csv.DictReader(stream, delimiter="\t"))

    fields = read("fields.tsv")
    limits = pairs.ADDED["calipers"]
    require(
        list(limits) == list(FEATURES) and pairs.MAIN == list(SAMPLES), "match columns"
    )
    for t in fields:
        eligible = int(t["area"]) >= 24000 and float(t["cells"]) > 0
        require(eligible == (t["eligible"] == "True"), "patch eligibility")
    sides = [
        [t for t in fields if t["sample"] == s and t["eligible"] == "True"]
        for s in SAMPLES
    ]
    scaled = [
        np.array([[float(t[k]) / limits[k] for k in FEATURES] for t in side])
        for side in sides
    ]
    admissible = (
        np.max(abs(scaled[0][:, None] - scaled[1][None, :]), axis=2) <= 1 + 1e-12
    )
    left, right, cost = pairs.match(*scaled)
    ledger = [r for r in read("pairs.tsv") if r["scenario"] == "rna"]
    (summary,) = [r for r in read("matching.tsv") if r["scenario"] == "rna"]
    require(int(summary["pairs"]) == len(ledger) == len(left), "assignment count")
    values, counts = [], []
    for rank, (row, i, j, link) in enumerate(
        zip(ledger, left, right, data["tumor"]["pairs"], strict=True)
    ):
        require(
            int(row["rank"]) == rank and np.isclose(float(row["cost"]), cost[rank]),
            "assignment order",
        )
        pair, outcome = [], []
        for side, (index, tile, prefix) in enumerate(
            zip((i, j), link, ("s_", "r_"), strict=True)
        ):
            field = sides[side][index]
            sample = data["samples"][side]
            atlas = dict(zip(data["keys"], sample["tiles"][tile], strict=True))
            for key, coord in (("row", "y_um"), ("col", "x_um")):
                require(
                    int(field[key]) == int(row[prefix + key]) == atlas[coord] // 200,
                    "patch identity",
                )
            for key in ("area", *FEATURES, *DENSITY, *COVERAGE):
                require(
                    np.isclose(float(field[key]), float(row[prefix + key]), rtol=1e-12),
                    "paired " + key,
                )
            pair.append([float(field[k]) for k in FEATURES])
            outcome.append([int(field[k]) for k in COUNTS])
        values.append(pair)
        counts.append(outcome)
    for metric in (*DENSITY, *COVERAGE):
        a, b = np.array(
            [[float(r[p + metric]) for p in ("s_", "r_")] for r in ledger]
        ).T
        diff = b - a
        for col, val in (
            ("s_" + metric, a.mean()),
            ("r_" + metric, b.mean()),
            (metric + "_median", np.median(diff)),
            (metric + "_delta", diff.mean()),
            (metric + "_positive", (diff > 0).sum()),
            (metric + "_tied", (diff == 0).sum()),
        ):
            require(
                np.isclose(val, float(summary[col]), rtol=1e-12), "pair summary " + col
            )
    # Store the six matching values in archive order, without locations, IDs or vessel outcomes.
    return {
        "source": data["tumor"]["version"],
        "roster_sha256": digest(data["tumor"]["pairs"]),
        "counts_sha256": digest(counts),
        "threshold": json.loads((folder / "boundary.json").read_text())["thresholds"][
            "disk"
        ],
        "eligible": list(map(len, sides)),
        "admissible": int(admissible.sum()),
        "blocks": [int(summary[s + "_blocks"]) for s in "sr"],
        "features": list(FEATURES),
        "values": values,
    }


def load(root, data, limits):
    """Verify the restricted presentation record without requiring the private HPC3 checkout."""
    raw = (root / RECORD).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == RECORD_SHA, "matching record")
    record = json.loads(raw)
    links = data["tumor"]["pairs"]
    require(record["source"] == data["tumor"]["version"], "tumor source")
    require(record["features"] == list(FEATURES) == list(limits), "feature order")
    require(
        digest(links) == record["roster_sha256"] and len(links) == 32,
        "archived pair order",
    )
    for side, ids in enumerate(zip(*links, strict=True)):
        require(len(set(ids)) == len(links), "reused patch")
        tiles = data["samples"][side]["tiles"]
        blocks = {
            (
                tiles[i][data["keys"].index("x_um")] // 800,
                tiles[i][data["keys"].index("y_um")] // 800,
            )
            for i in ids
        }
        require(len(blocks) == record["blocks"][side], "spatial support")
    values = np.asarray(record["values"])
    require(
        values.shape == (len(links), 2, len(FEATURES)) and np.isfinite(values).all(),
        "match data",
    )
    gaps = abs(values[:, 0] - values[:, 1]) / list(limits.values())
    require(np.all(gaps <= 1 + 1e-12), "caliper violation")
    return {
        **record,
        "pairs": links,
        "limits": list(limits.values()),
        "start": int(np.argmin((gaps**2).sum(axis=1))),
    }


def paired_summary(values):
    diff = values[:, 1] - values[:, 0]
    return {
        "values": values.tolist(),
        "means": values.mean(axis=0).tolist(),
        "difference": float(diff.mean()),
        "median": float(np.median(diff)),
        "higher": int((diff > 0).sum()),
        "lower": int((diff < 0).sum()),
        "tied": int((diff == 0).sum()),
    }


def outcomes(record, fields, main):
    """Use in-mask areas, anchored components and intersecting wall pixels from the archive."""
    counts = [
        [side[i]["counts"] for i, side in zip(link, fields, strict=True)]
        for link in record["pairs"]
    ]
    require(digest(counts) == record["counts_sha256"], "paired pixel or anchor counts")
    area, *numerators = np.moveaxis(np.asarray(counts), 2, 0)
    require((area >= 24000).all() and (area <= 40000).all(), "paired tumor area")
    metrics = {}
    for key, nums in zip((*DENSITY, *COVERAGE), numerators, strict=True):
        values = nums * (1e6 if key in DENSITY else 100) / area
        metric = paired_summary(values)
        original = main["pairing", "rna", key]
        require(
            original["family"] == "pairing" and original["scenario"] == "rna",
            "paired " + key,
        )
        expected = [original[n] for n in SAMPLES] + [
            original[n + "_mm2"] for n in SAMPLES
        ]
        expected += [original["resistant_minus_sensitive"], original["pairs"]]
        actual = [
            *metric["means"],
            *(area.sum(axis=0) / 1e6),
            metric["difference"],
            len(values),
        ]
        require(
            np.allclose(actual, np.asarray(expected, float), atol=1e-10, rtol=1e-10),
            "paired " + key,
        )
        metrics[key] = metric
    # The 1–3 group is a derived complement. Subtract integers first so exact ties stay ties.
    metrics["small_mm2"] = paired_summary((numerators[0] - numerators[2]) * 1e6 / area)
    metrics["small_pct"] = paired_summary((numerators[3] - numerators[5]) * 100 / area)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Restore the missing display record only."
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = replay(root, verify(root))
    target = root / RECORD
    if args.write and not target.exists():
        with target.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    require(
        hashlib.sha256(target.read_bytes()).hexdigest() == RECORD_SHA
        and json.loads(target.read_text()) == result,
        "local match replay",
    )
    print(
        f"Verified {len(result['values'])} six-feature matches from {result['admissible']} admissible links."
    )
