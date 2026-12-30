"""Refine the integration grid on the illustration while holding all contours fixed."""

from pathlib import Path

import numpy as np

from arborst.common import digest, hash_files, require, sha, verify
from refinement import records

from . import allocation as trial
from . import allocation_tile as display
from . import geometry as geo

OUT = trial.OUT / "geometry_qc.json"


def redraw():
    """Recover the same private field and verify its complete public payload."""
    study = records.receipt(display.SUMMARY)
    tile = records.receipt(display.TILE)
    require(
        study["status"] == "verified"
        and not study["stage_ii_allowed"]
        and study["scope"] == tile["scope"] == "geometry_only"
        and study["outputs"] == hash_files([display.TILE]),
        "Wrong geometric illustration",
    )
    verify(study["sources"])
    _, roster, _ = trial.setup()
    receipts = [trial.CACHE / f"{i:02d}.json" for i in range(len(roster))]
    require(
        digest([sha(p) for p in receipts]) == study["private_receipts_sha256"],
        "Allocation receipts changed",
    )
    for file, row in zip(receipts, roster, strict=True):
        frozen = trial.Frozen()
        profiles, cells, mask, origin = trial.load(frozen, row)
        used = records.receipt(file)["inputs"]
        require(all(h == used[k] for k, h in frozen.inputs.items()), "Field input mismatch")
        part = geo.Partition(profiles, mask, section="unlabeled", origin_um=origin)
        windows = display.windows(part)
        if windows:
            _, x, y = windows[0]
            check = display.tile(part, cells, x, y)
            require(digest(tile) == digest(check), "Different field reconstructed")
            return part, x, y, tile
    raise ValueError("Unable to recover the illustration")


def classify(part, xy):
    trace = part.query(xy)
    eligible = trace.owner >= 0
    primary = eligible & (trace.distance <= 40)
    shell = np.searchsorted(geo.CUTS, trace.distance, side="left")
    return trace.owner, eligible, primary, shell


def quadrature(part, x, y, *, side=display.SIDE, factors=(2, 4, 8)):
    """Integrate by midpoint rule over the same squares at several resolutions.

    Disagreement compares each refined sample with its parent pixel assignment.
    All subpixels share the original pixel's viability and connected component.
    """
    require(
        part.pitch == 1
        and min(x, y) >= 0
        and side > 0
        and (part.labels.shape[0] >= y + side and part.labels.shape[1] >= x + side),
        "Invalid integration window",
    )
    rows, cols = np.indices((side, side))
    xy = part.coords(rows.ravel() + y, cols.ravel() + x)
    owner, ok, near, shell = classify(part, xy)
    base = {
        "assigned_um2": float(ok.sum()),
        "primary_um2": float(near.sum()),
        "pitch_um": 1.0,
        "area_um2": side**2,
    }
    n = len(part.table)
    original = np.bincount(owner[near], minlength=n)
    comparison = []
    for factor in factors:
        require(isinstance(factor, int) and factor >= 2, "Invalid refinement factor")
        delta = (np.arange(factor) + 0.5) / factor - 0.5
        refined = np.zeros(n, dtype=np.int64)
        counts = {}
        for dx in delta:
            for dy in delta:
                who, valid, primary, band = classify(part, xy + [dx, dy])
                common = ok & valid
                common_near = near & primary
                refined += np.bincount(who[primary], minlength=n)
                for key, event in (
                    ("assigned", valid),
                    ("primary", primary),
                    ("common_assigned", common),
                    ("common_primary", common_near),
                    ("assigned_disagreement", ok != valid),
                    ("primary_disagreement", near != primary),
                    ("owner_changed", common & (who != owner)),
                    ("primary_owner_changed", common_near & (who != owner)),
                    ("shell_changed", common & (band != shell)),
                ):
                    counts[key] = counts.get(key, 0) + int(event.sum())
        weight = factor**-2
        row = {key + "_um2": value * weight for key, value in counts.items()}
        row["pitch_um"] = 1.0 / factor
        row["factor"] = factor
        row["primary_delta_um2"] = row["primary_um2"] - base["primary_um2"]
        row["profile_primary_l1_um2"] = float(np.abs(refined * weight - original).sum())
        for name in ("assigned", "primary"):
            area = name + "_um2"
            require(
                np.isclose(
                    row[area] + base[area] - 2 * row["common_" + area],
                    row[name + "_disagreement_um2"],
                    atol=1e-8,
                    rtol=1e-12,
                ),
                "Area overlap identity failed",
            )
        require(
            np.isclose(refined.sum() * weight, row["primary_um2"])
            and abs(row["primary_delta_um2"]) <= row["profile_primary_l1_um2"] + 1e-8
            and row["primary_owner_changed_um2"]
            <= row["owner_changed_um2"]
            <= row["common_assigned_um2"],
            "Inconsistent owner totals",
        )
        comparison.append(row)
    return {"base": base, "comparison": comparison}


def main():
    pins = hash_files([Path("biology/geometry_qc.py"), display.SUMMARY, display.TILE])
    part, x, y, tile = redraw()
    result = quadrature(part, x, y)
    require(
        result["base"]["assigned_um2"] == tile["assigned_pixels"]
        and result["base"]["primary_um2"] == tile["primary_pixels"],
        "Grid and illustration disagree",
    )
    verify(pins)
    records.seal(
        OUT,
        {
            "status": "verified",
            "scope": "geometry_only",
            "stage_ii_allowed": False,
            "sources": pins,
            "description": (
                "One selected display field. Re-evaluate the original exterior contours on "
                "regular subpixel centers with unchanged support. Compare each sample with "
                "its parent 1 µm center. Primary means assigned distance in (0, 40] µm. "
                "Disagreement includes gains and losses. Owner changes require assignment "
                "on both grids. The refined values remain numerical approximations."
            ),
            **result,
        },
    )
    print("Verified illustration quadrature", result)


if __name__ == "__main__":
    main()
