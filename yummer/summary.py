"""One machine-readable table of the two observed regions and 200 µm comparisons."""

import numpy as np
import pandas as pd

from arborst.common import require

from .core import SAMPLES

DESIGNS = {
    "whole": "All supported main tissue",
    "eligible": "200 µm squares with at least 60% tissue and one cell",
    "overlap": "Planned common bins for edge and marker fractions",
    "context": "Balanced mean edge distance and immune and matrix fractions",
    "density": "Tissue means plus local cell density",
    "same_support": "Area weighting limited to fields from common bins",
    "edge": "Only mask edge bins",
    "composition": "Only marker fraction bins",
    "pairs": "1 to 1 tissue comparison",
    "technical": "1 to 1 tissue comparison with cell density and RNA calipers",
    "activity": "Tissue means plus cycling fraction",
    "depth": "Tissue means plus cell density and median RNA",
    "expanded": "Tissue means plus cell density, median RNA and cycling fraction",
}
METRICS = {
    "wall_pct": ("Wall coverage", "%"),
    "profile_mm2": ("All profiles", "profiles/mm²"),
    "multi_mm2": ("Multicell profiles", "profiles/mm²"),
    "multi_pct": ("Multicell wall coverage", "%"),
    "single_mm2": ("Single-cell profiles", "profiles/mm²"),
    "single_pct": ("Single-cell wall coverage", "%"),
    "direct_pct": ("Retained direct wall coverage", "%"),
    "link_pct": ("Added link coverage", "%"),
    "unknown_pct": ("Uncertain area", "%"),
    "ec_mm2": ("Candidate cell density", "cells/mm²"),
    "contour_mm_mm2": ("Outer contour per tissue area", "mm/mm²"),
    "mean_area": ("Mean area of anchored profiles", "µm²/profile"),
    "mean_cells": ("Mean source cells per anchored profile", "cells/profile"),
    "singleton_pct": ("Share of profiles with one source cell", "%"),
}


def extended(est, shape):
    return {
        **est,
        "single_mm2": est["profile_mm2"] - est["multi_mm2"],
        "single_pct": est["wall_pct"] - est["multi_pct"],
        "link_pct": est["wall_pct"] - est["direct_pct"],
        "mean_area": shape["mean_area"],
        "mean_cells": shape["mean_cells"],
        "singleton_pct": 100 * shape["singleton_fraction"],
    }


def comparison(entries, parts):
    require(set(DESIGNS) == set(entries), "Missing comparison design")
    rows = []
    for key, desc in DESIGNS.items():
        estimates = entries[key]["estimates"]
        views = [extended(a, p["shape"][key]) for a, p in zip(estimates, parts, strict=True)]
        for name, (label, unit) in METRICS.items():
            s, r = [v[name] for v in views]
            require(np.isfinite([s, r]).all() and min(s, r) >= 0, "Invalid measurement")
            record = {
                "design": key,
                "description": desc,
                "measure": label,
                "unit": unit,
                SAMPLES[0]: s,
                SAMPLES[1]: r,
                "resistant_minus_sensitive": r - s,
                "difference_unit": "percentage points" if unit == "%" else unit,
                "resistant_over_sensitive": r / s if s else None,
            }
            for sample, estimate in zip(SAMPLES, estimates, strict=True):
                record[sample + "_supported_mm2"] = estimate["area_mm2"]
                record[sample + "_fields"] = estimate["tiles"]
                record[sample + "_effective_fields"] = estimate["effective_tiles"]
            rows.append(record)
    df = pd.DataFrame(rows)
    require(
        len(df) == len(DESIGNS) * len(METRICS) and not df.duplicated(["design", "measure"]).any(),
        "Incomplete translation to section table",
    )
    return df
