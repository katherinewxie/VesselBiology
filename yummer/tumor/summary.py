"""Generate the report's aggregate comparisons and check all linked estimates."""

import numpy as np
import pandas as pd

from arborst.common import require, tsv

from .domains import LABELS
from .matrices import MAIN, O
from .measure import EV
from .spatial import DESIGNS

BASE_METRICS = {
    "wall_pct": ("Overall wall area fraction", "%", "percentage points"),
    "profile_mm2": ("All profiles", "profiles/mm²", "profiles/mm²"),
    "multi_pct": ("Wall area from ≥2 cells", "%", "percentage points"),
    "multi_mm2": ("Profiles from ≥2 cells", "profiles/mm²", "profiles/mm²"),
    "four_pct": ("Wall area from ≥4 cells", "%", "percentage points"),
    "four_mm2": ("Profiles from ≥4 cells", "profiles/mm²", "profiles/mm²"),
    "direct_pct": ("Direct wall area fraction", "%", "percentage points"),
}
EXTRA = {
    "near50_pct": ("Within 50 µm of any wall", "%", "percentage points"),
    "near_multi_pct": ("Within 50 µm of a ≥2-cell wall", "%", "percentage points"),
    "far100_pct": ("Over 100 µm from a wall", "%", "percentage points"),
    "average_um": ("Mean distance to wall", "µm", "µm"),
    "ec_mm2": ("Candidate cells", "cells/mm²", "cells/mm²"),
    "ec_held_mm2": ("Called cells with corroborating RNA", "cells/mm²", "cells/mm²"),
}
MATCHES = {
    "location": "Boundary distance",
    "signal": "Add tumor score",
    "density": "Add cell density",
    "composition": "Also match immune and matrix",
    "rna": "Also match RNA yield",
    "strict": "Tighter windows on all six features",
    "no_strip": "Five features excluding bright band",
    "rna_no_strip": "Six features excluding bright band",
}
POSITION = {
    "no_bright": "Exclude high nuclear signal",
    "no_strip": "Exclude bright band plus 50 µm",
    "no_decile": "Drop upper decile",
    "middle": "Drop outer deciles",
}


def read(name):
    return pd.read_csv(O / name, sep="\t")


def load_pair(file):
    return pd.concat([read(n + "/" + file) for n in MAIN], ignore_index=True)


def contrasts(equalized):
    rows = []

    def record(group, key, label, est, support, extra=True):
        for m, (title, unit, diff) in (BASE_METRICS | EXTRA if extra else BASE_METRICS).items():
            s, r = [v.get(m, np.nan) for v in est]
            rows.append(
                dict(
                    family=group,
                    scenario=key,
                    description=label,
                    metric=m,
                    measure=title,
                    unit=unit,
                    yummer_tumor=s,
                    yummer_resistance=r,
                    resistant_minus_sensitive=r - s,
                    difference_unit=diff,
                    resistant_over_sensitive=r / s if s > 0 else None,
                    **support,
                )
            )

    def areas(sides):
        return {n + "_mm2": v["area"] / 1e6 for n, v in zip(MAIN, sides, strict=True)}

    whole = load_pair("measured.tsv").set_index(["sample", "region"])
    for k, label in {**LABELS, "piece1": "Largest contiguous region"}.items():
        a = [whole.loc[(n, k)] for n in MAIN]
        record("domain", k, label, a, areas(a))
    vascular = load_pair("sensitivity.tsv").set_index(["sample", "region", "variant"])
    for k, label in list(EV.items())[1:]:
        a = [vascular.loc[(n, "main", k)] for n in MAIN]
        record("markers", k, label, a, areas(a), False)
    brightness = read("position.tsv").set_index(["sample", "scenario"])
    for k, label in POSITION.items():
        a = [brightness.loc[(n, k)] for n in MAIN]
        record("image", k, label, a, areas(a))
    standard = read("weighted.tsv").set_index(["sample", "design"])
    for k, label in DESIGNS.items():
        a = [standard.loc[(n, k)] for n in MAIN]
        record(
            "weighting",
            k,
            label,
            a,
            areas(a)
            | {
                n + "_effective_fields": v.get("effective", np.nan) for n, v in zip(MAIN, a, strict=True)
            },
        )
    matches = read("matching.tsv").set_index("scenario")
    for key, label in MATCHES.items():
        t = matches.loc[key]
        a = [{metric: t[p + "_" + metric] for metric in BASE_METRICS | EXTRA} for p in ["s", "r"]]
        record(
            "pairing",
            key,
            label,
            a,
            {"pairs": t.pairs, "yummer_tumor_mm2": t.s_area, "yummer_resistance_mm2": t.r_area},
        )
    a = [equalized[equalized["sample"] == n].mean(numeric_only=True) for n in MAIN]
    record(
        "markers", "matched", "Equalize within-region RNA depth · mean over 20 draws", a, areas(a), False
    )
    df = pd.DataFrame(rows)
    require(not df.duplicated(["family", "scenario", "metric"]).any(), "Duplicate contrasts")
    return df


def mixture():
    whole = load_pair("measured.tsv").set_index(["sample", "region"])
    rows = []
    for k in BASE_METRICS:
        fractions = []
        inside = []
        outside = []
        total = []
        for n in MAIN:
            f = whole.loc[(n, "main"), "area"] / whole.loc[(n, "whole"), "area"]
            fractions.append(f)
            inside.append(whole.loc[(n, "main"), k])
            outside.append(whole.loc[(n, "other"), k])
            total.append(whole.loc[(n, "whole"), k])
            require(np.isclose(f * inside[-1] + (1 - f) * outside[-1], total[-1]), "Mixture identity")
        within = inside[1] - inside[0]
        remainder = outside[1] - outside[0]
        offset = [
            (1 - f) * (other - core) for f, other, core in zip(fractions, outside, inside, strict=True)
        ]
        difference = total[1] - total[0]
        require(np.isclose(difference, within + offset[1] - offset[0]), "Section composition mismatch")
        rows.append(
            {
                "metric": k,
                "section_delta": difference,
                "inside_delta": within,
                "other_delta": remainder,
                "difference_of_differences": within - remainder,
                "s_offset": offset[0],
                "r_offset": offset[1],
            }
        )
    return pd.DataFrame(rows)


def summarize(equalized):
    data = contrasts(equalized)
    tsv(data, O / "contrasts.tsv")
    tsv(mixture(), O / "decomposition.tsv")
    print(
        "Ledger",
        len(data),
        "estimates over",
        len(data[["family", "scenario"]].drop_duplicates()),
        "scenarios",
    )
    return data
