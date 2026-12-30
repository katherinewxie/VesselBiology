"""Compact derived tables. No recalibration, pooling of animals or significance testing."""

import numpy as np
import pandas as pd

from arborst.common import readtsv, require, tsv, writej

from ...core import SAMPLES
from .base import GATES, READS, SAVE, P, ratio
from .leads import EXCLUSIVE
from .public import LIBRARIES

KEYS = [
    "mural",
    "channel",
    "contractile",
    "clean_mural",
    "independent_mural",
    "fibro",
    "clean_fibro",
    "fibro_only",
]
READOUTS = [
    "mural_anchor",
    "channel_pair",
    "contractility",
    "Pdgfrb",
    "Cspg4",
    "collagen_I",
    "collagen_VI",
    "Postn",
    "Thbs2",
    "Tnc",
    "Fn1",
    "basement",
    "IFN",
    "Cxcl12",
    "Ccl2",
    "Ccl7",
    "Cxcl9",
    "Cxcl10",
    "reactive_ECM",
]


def table(name, key):
    return readtsv(SAVE / name / (key + ".tsv"))


def source_gradients():
    """Allocate each near-minus-outer difference by the assignments in leads.py."""
    rows = []
    frames = [table(name, "leads").set_index(["group", "band", "gene"]) for name in SAMPLES]
    for gene in ["Igfbp3", "Serpine2", "Robo1", "Aplnr", "Ccl2", "Ccl7", "Cxcl9", "Cxcl10"]:

        def change(group, gene=gene):
            return np.asarray(
                [
                    x.loc[(group, "near", gene), "contribution"]
                    - x.loc[(group, "outer", gene), "contribution"]
                    for x in frames
                ]
            )

        total = change("all")
        require(np.allclose(sum(change(k) for k in EXCLUSIVE), total), "Gradient allocation fails")
        for group in ["all", *EXCLUSIVE, "mural", "fibro", "clean_mural", "clean_fibro", "neither"]:
            vals = change(group)
            rows.append(
                {
                    "gene": gene,
                    "group": group,
                    "partition": group in EXCLUSIVE,
                    "s": vals[0],
                    "r": vals[1],
                    "r_minus_s": vals[1] - vals[0],
                    "percent_of_change": ratio(vals[1] - vals[0], total[1] - total[0], 100),
                }
            )
    return pd.DataFrame(rows)


def reference():
    rows = pd.concat([table("public", name) for name in LIBRARIES], ignore_index=True)
    keys = ["source", "group"]
    numeric = [k for k in rows if k not in ("group", "library", "source", "omitted", "shared")]
    agg = rows.groupby(keys, as_index=False)[numeric].sum()
    require(
        agg.query("source=='GSE208205' and group=='all'").n.item() == 44817,
        "Tumor reference QC mismatch",
    )
    require((agg.mural <= agg.n).all() and (agg.fibro <= agg.n).all(), "Reference group sizes")
    return agg


def compact(name, omit):
    cells = table(name, "cells").set_index(["band", "group"])
    expr = table(name, "expression").query("metric=='count'").set_index(["band", "group"])
    profiles = table(name, "profiles").query("not exclusive").set_index(["radius_um", "subset", "group"])
    native = table(name, "native").set_index(["min_sides", "subset", "group"])
    depth = table(name, "depth").query("subset=='multi' and radius_um==10 and group=='mural'")
    boundary = table(name, "territory_profiles").query(
        "radius_um==10 and subset=='multi' and group=='mural'"
    )
    sensitivity = table(name, "variants").query("gate=='primary' and group=='mural' and band=='near'")
    loci = omit.query("sample==@name and kind=='profile_pct' and marker=='mural'")

    def pick(df, idx, metrics):
        v = df.loc[idx]
        return {k: v[k] for k in metrics}

    def per10k(band, k):
        r = expr.loc[(band, k)]
        return {g: ratio(r[g], r.library, 1e4) for g in READOUTS}

    summary = {
        "territory_um2": int(cells.loc[("all", "all"), "area_um2"]),
        "cells": int(cells.loc[("all", "all"), "n"]),
        "multi_10um": {
            k: pick(
                profiles,
                (10, "multi", k),
                ["profiles", "supported", "pct", "supported_mm2", "expected_pct_400"],
            )
            for k in KEYS
        },
        "native_multi_5sides": {
            k: pick(native, (5, "multi", k), ["profiles", "supported", "pct", "expected_pct", "both"])
            for k in KEYS
        },
        "mural_profile_omit_pct": [loci.omit_low.min(), loci.omit_high.max()],
        "mural_density_near": {
            r.region + "_" + r.wall: ratio(r.n, r.area_um2, 1e6) for r in sensitivity.itertuples()
        },
        "mural_profile_depth_pct": {
            key: [f.pct.min(), f.pct.mean(), f.pct.max()] for key, f in depth.groupby("rule")
        },
        "mural_geography": {
            r.region: {"profiles": int(r.profiles), "supported": int(r.supported), "pct": r.pct}
            for r in boundary.itertuples()
            if r.scope == "same" or r.region == "whole"
        },
        "all_per10k": {
            k: per10k("all", k)
            for k in ["all", "tumor", "blood", "mural", "fibro", "fibro_only", "contractile"]
        },
        "near_per10k": {k: per10k("near", k) for k in ["all", "mural", "fibro_only"]},
    }
    rows = []

    def add(endpoint, group, band, marker, num, den, scale):
        rows.append(
            {
                "group": group,
                "endpoint": endpoint,
                "band": band,
                "marker": marker,
                "scale": scale,
                "num": int(num),
                "den": int(den),
                "value": ratio(num, den, scale),
            }
        )

    for k in KEYS:
        for band in ["all", "near", "outer", "immediate"]:
            x = cells.loc[(band, k)]
            add("density_mm2", k, band, "cells", x.n, x.area_um2, 1e6)
        for subset in ["all", "one", "multi", "four"]:
            x = profiles.loc[(10, subset, k)]
            add("centroid_pct", k, subset, "10um", x.supported, x.profiles, 100)
            y = native.loc[(5, subset, k)]
            add("native_pct", k, subset, "five_sides", y.supported, y.profiles, 100)
    for k in ["all", "eligible", "mural", "fibro", "fibro_only", "tumor", "blood", "contractile"]:
        for band in ["all", "near", "outer"]:
            x = expr.loc[(band, k)]
            for gene in READOUTS:
                add("rate_per10k", k, band, gene, x[gene], x.library, 1e4)
    return summary, pd.DataFrame(rows)


def overlap():
    rows = []
    for k, spec in GATES.items():
        used = set(spec["genes"].split())
        for outcome, symbols in READS.items():
            shared = sorted(used & set(symbols))
            if shared:
                rows.append({"gate": k, "outcome": outcome, "shared": " ".join(shared)})
    return pd.DataFrame(rows)


def summarize():
    omit = readtsv(SAVE / "omissions.tsv")
    data = {}
    result = []
    for name in SAMPLES:
        data[name], frame = compact(name, omit)
        result.append(frame.set_index(["group", "endpoint", "band", "marker", "scale"]))
    s, r = result
    require(s.index.equals(r.index) and s.index.is_unique, "Comparison ledger mismatch")
    comparison = s.add_prefix("s_").join(r.add_prefix("r_"))
    comparison["r_minus_s"] = comparison.r_value - comparison.s_value
    comparison["r_over_s"] = comparison.r_value / comparison.s_value.replace(0, np.nan)
    tables = {
        "focus": comparison.reset_index(),
        "source_gradients": source_gradients(),
        "public": reference(),
        "overlap_genes": overlap(),
    }
    files = []
    for k, v in tables.items():
        path = SAVE / f"{k}.tsv"
        tsv(v, path)
        files.append(path)
    matched = readtsv(SAVE / "matched.tsv").query(
        "design=='neighborhood' and radius_um==10 and subset=='multi'"
    )
    out = {
        "study": P["id"],
        "order": SAMPLES,
        "samples": data,
        "matched": {
            r.group: {"pairs": r.pairs, "s": r.s_hits, "r": r.r_hits} for r in matched.itertuples()
        },
        "scope": P["scope"],
        "units": "Densities per square millimetre, molecule fractions per 10000 assigned genic molecules and profile support as percentage of anchored profiles. Each depth diagnostic gives the minimum, mean and maximum over draws.",
    }
    writej(SAVE / "summary.json", out)
    return [*files, SAVE / "summary.json"]
