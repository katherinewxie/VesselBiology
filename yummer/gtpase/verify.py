"""Independent numerical, design and input checks for the mouse RNA reanalysis."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, false_discovery_control, spearmanr

from arborst.common import readj, require, sha

from ..core import ROOT, raw
from ..response.base import GROUPS, check, sign
from .base import DEST, HERE, SAMPLES_SKIN, TARGETS, WORK, div, finish, get_spatial, loadtab, native_path
from .launch import BASE

EXTRA = ["profiles", "roles", "probe_skin", "micro", "marker_check", "balance"]
RECORDS = [
    *BASE,
    *EXTRA,
    "sorted_test",
    "fibroblast",
    "paired_source",
    "paired_test",
    "response_source",
    "transfer_test",
    "projection",
    "serial_source",
    "serial_test",
    "synthesis",
    "regional",
    "geography",
    "multiplex",
    "myeloid_context",
    "myeloid_mix",
    "notch",
    "stroma",
    "metabolic",
    "cycle",
    "synthesis_rates",
]
DISPLAY = ["skin_bulk.npz", "map_S.npz", "map_R.npz"]


def same(x, y, label="Count or rate mismatch"):
    require(np.allclose(x, y, rtol=1e-9, atol=1e-10, equal_nan=True), label)


def verify_records():
    """Check every input, receipt, output and cached binary once, including references."""
    records = {}
    entries = {}
    public = set()
    for stage in RECORDS:
        path = DEST / (stage + ".json")
        r = readj(path)
        require(
            r["stage"] == stage and r["study"] == "mouse-gtpase-1" and r["status"] == "verified", stage
        )
        records[stage] = r
        public.add(path)
        for kind in ["files", "inputs", "cache"]:
            for name, digest in r[kind].items():
                p = ROOT / name
                require(p.resolve().is_relative_to(ROOT.resolve()), "Nonlocal signature")
                require(entries.setdefault(name, digest) == digest, "Conflicting hashes " + name)
                if kind == "files":
                    public.add(p)
    require(len(records) == len(RECORDS), "Duplicated stage")
    check(entries)
    for name, h in sign(public).items():
        require(h == entries.get(name, h), "Receipt changed " + name)
    print("Source receipts and analyses", len(entries), flush=True)
    return records, sorted(public), len(entries)


def audit_skin(r):
    atlas = r["skin_intake"]
    origin = loadtab("atlas_origin")
    qc = loadtab("skin_qc")
    z = loadtab("skin_groups")
    require(
        sha(native_path()) == atlas["input_sha256"] == r["provenance"]["input_sha256"], "Atlas changed"
    )
    require(
        set(origin["sample"]) == set(SAMPLES_SKIN)
        and len(origin) == origin.gsm.nunique() == 16
        and origin.gse.nunique() == 5
        and origin.technology.str.startswith("10x").all(),
        "Library assignment",
    )
    same(origin.matched_cells, origin.atlas_cells)
    same(origin.retained_genes * origin.atlas_cells, origin.checked_entries)
    same(origin.differences + origin.target_differences, 0)
    merged = origin.merge(qc, on=["study", "sample", "sub_sample", "batch"], validate="1:1")
    require(len(merged) == 16, "Missing library")
    same(merged.atlas_cells, merged.cells)
    same(merged.atlas_counts, merged.UMI)
    same(merged.common_counts, merged.common)
    with np.load(WORK / "skin_bulk.npz") as a:
        symbols = pd.Index(a["genes"])
        counts = a["counts"]
        hits = a["detected"]
        common = a["common"]
        shared = a["shared"]
        batch = a["retained"]
        assignments = a["group"]
    features = loadtab("skin_features")
    require(
        list(symbols) == list(features.gene)
        and symbols.is_unique
        and len(symbols) == 21485
        and np.array_equal(common, batch.all(axis=0))
        and np.array_equal(shared, common & features.on_xenium)
        and common.sum() == 13781
        and shared.sum() == 3621
        and np.array_equal(batch, features[["batch_" + str(j) for j in range(7)]].values.T),
        "Feature sets changed",
    )
    require(
        np.issubdtype(counts.dtype, np.integer)
        and (counts >= hits).all()
        and (hits >= 0).all()
        and (hits <= z.n.values[:, None]).all()
        and np.array_equal(counts > 0, hits > 0),
        "Count cells",
    )
    for j in range(7):
        require((counts[z.batch == j][:, ~batch[j]] == 0).all(), "Unretained gene")
    same(counts.sum(1), z.total)
    same(counts[:, common].sum(1), z.common)
    same(counts[:, shared].sum(1), z.shared)
    same(np.bincount(assignments), z.n)
    require(
        len(assignments) == origin.atlas_cells.sum() == atlas["n_cells"] == 107778
        and origin.atlas_nnz.sum() == hits.sum()
        and counts.sum() == atlas["molecules"] == 483369145,
        "Atlas totals",
    )
    expr = loadtab("skin_expression")
    # Every published sample, lineage, subtype and library count starts from disjoint strata.
    keys = {"sample": "sample", "library": "sub_sample", "lineage": "lineage", "subtype": "leiden_sub"}
    size = 0
    for (level, unit), frame in expr.groupby(["level", "unit"]):
        keep = [k for k in keys if k in (unit, level) or (k == "sample" and unit == "library")]
        require(keep, "Empty key")
        index = z.groupby([keys[k] for k in keep]).indices
        for key, t in frame.groupby(keep):
            idx = index[key if len(keep) > 1 else key[0]]
            genes = symbols.get_indexer(t.gene)
            require((genes >= 0).all() and common[genes].all(), "Missing or unretained expression")
            measured = counts[np.ix_(idx, genes)].sum(0)
            n = z.n.values[idx].sum()
            detected = hits[np.ix_(idx, genes)].sum(0)
            same(t.cells, n)
            same(t["count"], measured)
            same(t.detected, detected)
            same(t.pct, 100 * detected / n)
            same(t.cpm, 1e6 * measured / z.common.values[idx].sum())
            size += len(t)
    require(size == len(expr), "Lost sample summaries")
    return {
        "cells": len(assignments),
        "features": len(symbols),
        "common": common.sum(),
        "shared": shared.sum(),
        "strata": len(z),
        "counts": counts.sum(),
        "detected": hits.sum(),
        "libraries": len(qc),
        "groups": len(SAMPLES_SKIN),
        "checked_entries": origin.checked_entries.sum(),
        "checked_rates": size,
        "studies": origin.gse.nunique(),
    }


def permutation(values, wounded):
    """Enumerate label assignments directly using differences of sample means."""
    y = np.asarray(values, float)
    cases = np.asarray(wounded, bool)
    n = len(y)
    require(len(cases) == n and 0 < sum(cases) < n, "Both groups required")

    def delta(i):
        return y[i].mean(0) - y[~i].mean(0)

    obs = delta(cases)
    null = np.array(
        [delta(np.isin(np.arange(n), idx)) for idx in combinations(range(n), int(sum(cases)))]
    )
    return obs, null


def join_delta(x, y):
    return ((x[0] + y[0]) / 2, np.add.outer(x[1], y[1]).ravel() / 2)


def check_exact(test, row, column):
    actual, null = test
    same(actual, row[column], "Estimated contrast")
    same(np.mean(abs(null) >= abs(actual) - 1e-10), row["p"], "Exact label test")
    if "permutations" in row:
        same(len(null), row["permutations"])


def check_fdr(df, n, p="p", q="q"):
    t = df[df[q].notna()]
    require(len(t) == n, "Multiplicity family size")
    same(false_discovery_control(t[p].fillna(1).to_numpy()), t[q], "Adjusted probabilities")


def audit_contrasts():
    early = loadtab("skin_early").set_index(["lineage", "gene"])
    held = loadtab("validation_tests").dropna(subset=["q"]).set_index(["group", "gene"])
    test = loadtab("balance_tests").query("method=='atlas' and offset==0.5")
    data = loadtab("balance_libraries").query("method=='atlas' and study!='GSE297449'")
    require(len(early) == len(held) == 12 and len(test) == 24, "Test scope")
    for _, r in test.iterrows():
        label, gene = r["lineage"], r["gene"]
        d = data[data.group == label]
        require(not d.library.duplicated().any() and d.cells.min() >= 10, "Study unit")

        def estimate(t, gene=gene):
            if gene in TARGETS:
                y = np.log2(1 + 1e6 * t[gene] / t.common)
            else:
                a, b = gene.split("/")
                y = np.log2((t[a] + 0.5) / (t[b] + 0.5))
            return permutation(y, t.day > 0)

        a, b = [estimate(d[d.study == k]) for k in ["H20", "P20"]]
        ext = d[d.study == "GSE280067"]
        f, m = [estimate(ext[ext.sex == k]) for k in ["Female", "Male"]]
        atlas = join_delta(a, b)
        external = join_delta(f, m)
        same([a[0], b[0], external[0]], [r["h20"], r["p20"], r["held"]])
        combined = (
            (2 * atlas[0] + external[0]) / 3,
            (atlas[1][:, None] * 2 + external[1][None, :]).ravel() / 3,
        )
        check_exact(combined, r, "joint")
        if gene in TARGETS:
            check_exact(atlas, early.loc[label, gene], "combined")
            check_exact(external, held.loc[label, gene], "delta")
    check_fdr(early, 12)
    check_fdr(held, 12)
    check_fdr(test, 24)
    check_fdr(loadtab("balance_tests").query("method=='total'"), 24)
    tests = loadtab("culture_tests")
    check_fdr(tests, 8)
    check_fdr(tests, 8, "p_suffix", "q_suffix")
    programs = loadtab("external_programs")
    genes = loadtab("external_genes")
    check_fdr(programs, 4)
    check_fdr(genes, 160)
    require(
        (programs.q.dropna() >= 0.05).all() and not readj(DEST / "replicate.json")["positive"],
        "Review follow-up claims",
    )
    return {
        "early": len(early),
        "held": len(held),
        "joint": len(test),
        "programs": int(programs.q.notna().sum()),
        "external_genes": len(genes),
        "external_pass": (genes.q < 0.05).sum(),
        "concordant_pass": (genes.concordant & (genes.q < 0.05)).sum(),
        "culture": len(tests),
    }


def audit_spatial(records):
    data = loadtab("spatial_groups")
    totals = loadtab("spatial_tiles").query("group=='tumor'")
    require("Rhoq" not in set(data.gene), "Rhoq was not assayed")
    same(data.rate, div(data["count"], data.denominator, 1e4))
    same(data.pct, div(data.positive, data.cells, 100))
    same(data.per_cell, div(data["count"], data.cells))
    require(
        (data.positive <= data.cells).all() and (data["count"] <= data.denominator).all(),
        "Spatial bounds",
    )
    details = {}
    for side in "SR":
        rec = records["native_" + side]
        folder, book = raw(rec["name"])
        for key, digest in rec["raw"].items():
            p = {
                "workbook": book,
                "masks": folder / "cells.zarr.zip",
                "transcripts": folder / "transcripts.parquet",
            }.get(key, folder / key)
            require(sha(p) == digest, "Xenium source drift " + side + " " + key)
        c, g, z = get_spatial(side)
        ref = loadtab("native_" + side).set_index("gene")
        require(
            len(ref) == 5006
            and ref.index.is_unique
            and set(TARGETS) & set(ref.index) == {"Rhoj", "Cdc42"}
            and rec["absent"] == ["Rhoq"],
            "Gene panel",
        )
        tumor = c.region & c.group.eq("tumor")
        tab = data[data.side.eq(side)]
        t = tab[tab["mode"].eq("Q20")].set_index(["group", "gene"])
        eq = ["cells", "count", "positive", "denominator"]
        same(t.loc[list(GROUPS), eq].groupby(level=1).sum(), t.loc["all", eq].sort_index())
        for choice, qual in [("entire", np.ones(len(c), bool)), ("all", c.region), ("tumor", tumor)]:
            part = tab[tab.group == choice]
            for how, u in part.groupby("mode"):
                counts = z[how][np.asarray(qual)]
                depth = c.loc[qual, how].sum()
                same(u.cells, sum(qual))
                same(u.denominator, depth)
                v = u[u.gene.isin(g)]
                subset = counts[:, g.get_indexer(v.gene)]
                same(v["count"], subset.sum(0))
                same(v.positive, (subset > 0).sum(0))
        for sel, name in [
            ("Q20", "tumor"),
            ("nuclear", "tumor_nuclear"),
            ("interior", "tumor_interior"),
        ]:
            same(ref.loc[g, name], z[sel][tumor].sum(0))
            same(ref[name].sum(), c.loc[tumor, sel].sum())
        with np.load(WORK / ("map_" + side + ".npz")) as m:
            v = totals[totals.side.eq(side)]
            coords = c.loc[tumor]
            y = (coords.y_um // 100).astype(int) * 1000 + (coords.x_um // 100).astype(int)
            same(m["ids"], v.y * 1000 + v.x)
            same(y.value_counts().sort_index(), v.cells)
            same(m["counts"].sum(1), v.total)
            same(m["counts"].sum(0), ref.loc[m["genes"], "tumor"])
            require(list(m["genes"]) == list(ref.index), "Panel order")
        details[side] = {
            "cells": len(c),
            "molecules": ref.assigned.sum(),
            "tiles": len(v),
            "tumor_cells": tumor.sum(),
            "tumor_molecules": ref.tumor.sum(),
            "targets": len(ref),
            "region": c.region.sum(),
        }
    intervals = loadtab("spatial_intervals")
    for col, side in [("s", "S"), ("r", "R")]:
        df = intervals.merge(
            data[data.side == side], on=["group", "gene", "mode"], how="left", validate="m:1"
        )
        same(df[col], df.rate)
    same(intervals.delta, intervals.r - intervals.s)
    near = loadtab("near_sections")
    summary = loadtab("near_difference")
    same(near.delta, near.near - near.far)
    same(summary.change, summary.r - summary.s)
    same(summary.ratio, div(summary.r_fold, summary.s_fold))
    for col, side in [("s", "S"), ("r", "R")]:
        df = summary.merge(near[near.side == side], on=["gene", "rule"], validate="1:1")
        require(len(df) == len(summary), "Missing near comparison")
        same(df[col], df.delta)
        same(df[col + "_fold"], df.fold)
    return details


def paired_null(x):
    n = len(x)
    flips = 2 * ((np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1) - 1
    return x.mean(0), flips @ x / n


def audit_fibroblast():
    # Re-enumerate all sorted, paired and combined label assignments by an independent route.
    m = loadtab("sorted_profiles").query("primary")
    sorted_tests = loadtab("sorted_tests").set_index("study")
    d = loadtab("paired_summary").query("rule=='main' and mouse!='P1'")
    source = loadtab("paired_origin")
    require(
        len(source) == 23
        and source.geo_conflict.sum() == 1
        and source.cells.sum() == 78670
        and source[source.primary].cells.sum() == 71933,
        "Paired origin audit",
    )
    a, b = [d[d.condition == key].set_index("mouse").sort_index() for key in ["intact", "wound"]]
    keep = (a.n >= 20) & (b.n >= 20)
    require(keep.sum() == 5 and set(a.index[~keep]) == {"M3"} and a.loc["M3", "n"] == 19, "Pair minimum")
    studies = loadtab("synthesis_studies").set_index(["study", "gene"])
    synthesis = loadtab("synthesis_joint").set_index(["family", "gene"])
    libs = loadtab("balance_libraries").query(
        "group=='Fibroblast' and method=='atlas' and study!='GSE297449'"
    )
    for ratio in ["Rhoq/Cdc42", "Rhoj/Cdc42", "Rhoq/Rhoj"]:
        first, last = ratio.split("/")

        def z(df, offset=0, first=first, last=last):
            return np.log2((df[first].to_numpy() + offset) / (df[last].to_numpy() + offset))

        h, p = [
            permutation(z(u, 0.5), u.day > 0)
            for _, u in libs[libs.study.isin(["H20", "P20"])].groupby("study")
        ]
        mouse = join_delta(
            *[
                permutation(z(t, 0.5), t.day > 0)
                for _, t in libs[libs.study.eq("GSE280067")].groupby("sex")
            ]
        )
        discovery = np.add.outer((h[1][:, None] + p[1]).ravel(), mouse[1]).flatten()
        x, y = [permutation(z(u), u.day > 0) for _, u in m.groupby("study")]
        sorted_pair = join_delta(x, y)
        paired = paired_null(z(b[keep]) - z(a[keep]))
        if ratio == "Rhoq/Cdc42":
            check_exact(sorted_pair, sorted_tests.loc["equal"], "effect")
            check_exact(paired, loadtab("paired_tests").set_index("rule").loc["main"], "effect")
        for key, part in zip(
            ["H20", "P20", "GSE280067", "GSE134789", "GSE278333", "GSE267091"],
            [h, p, mouse, x, y, paired],
            strict=True,
        ):
            check_exact(part, studies.loc[key, ratio], "delta")
        # Count tails by indexing the *larger* group in sorted order.
        new = np.add.outer(sorted_pair[1] * 2, paired[1]).ravel()
        r = synthesis.loc["all", ratio]
        same(r["mean"], (h[0] + p[0] + mouse[0] + x[0] + y[0] + paired[0]) / 6)
        cutoff = abs(r["mean"]) * 6 - 1e-10
        discovery.sort()
        tail = np.searchsorted(discovery, -cutoff - new, side="right").sum()
        tail += np.sum(len(discovery) - np.searchsorted(discovery, cutoff - new, side="left"))
        require(
            tail == r["tail"] and len(new) * len(discovery) == r["assignments"] == 3225600000,
            "Combined ratio assignments",
        )
        same(r["p"], tail / r["assignments"])
    for name, f in loadtab("synthesis_joint").groupby("family"):
        check_fdr(f, 3)
        check_fdr(f, 3, "sign_p", "sign_q")
    independent = loadtab("independent_tests")
    same(independent.p, [0.22, 0.0625])
    same(independent.holm, [0.22, 0.125])
    return {
        "sorted_n": len(m),
        "primary_pairs": int(keep.sum()),
        "wound_series": 6,
        "combined_assignments": 3225600000,
    }


def audit_models():
    m = loadtab("transfer_samples")
    results = loadtab("transfer_bulk")
    summary = results[results.analysis == "both"].set_index("gene")
    require(
        len(m) == 115
        and len(summary) == 13
        and set(summary.index[summary.q.isna()]) == {"Rhoj"}
        and m[m.response.isin(["responder", "nonresponder"])].gsm.nunique() == 64,
        "Bulk series membership",
    )
    check_fdr(summary, 12)
    local = loadtab("culture_projection")
    require(local.gene.nunique() == 500 and local.arm.eq("high").sum() == 250, "Signature genes")
    cols = summary.index
    stats = []
    for key in ["M4", "Study#2", "Study#3"]:
        t = m[m.block.eq(key) & m.response.isin(["responder", "nonresponder"])]
        v = t[cols].to_numpy()
        case = t.response.eq("nonresponder").to_numpy()
        z = (v[case].mean(0) - v[~case].mean(0)) / v.std(0, ddof=1)
        same(z, results[results.analysis == key].set_index("gene").loc[cols, "standardized"])
        stats.append(z)
    same(summary.standardized, np.average(stats, weights=[0.5, 0.25, 0.25], axis=0))
    same(np.rint(summary.p * 100000) / 100000, summary.p)
    series = loadtab("serial_profiles").query("scale=='CPM'")
    a, b = [series[series.timepoint == s].set_index("animal").sort_index() for s in ["pre", "late"]]
    require(len(a) == 17 and a.index.equals(b.index) and a.index.is_unique, "Serial pairs")
    same(series.high - series.low, series.local)
    d = loadtab("serial_tests").query("scale=='CPM'").set_index("gene")
    require(set(d.index[d.q.isna()]) == {"local"} and len(d) == 12, "Serial decision family")
    check_fdr(d, 11)
    obs, null = paired_null((b[d.index] - a[d.index]).to_numpy())
    same(d.effect, obs)
    same(d.p, (abs(null) >= abs(obs) - 1e-12).mean(0))
    require((d.flips == 131072).all(), "Serial permutations")
    return {"response_mice": 64, "series": 2, "blocks": 3, "serial_pairs": 17, "score_genes": 500}


def audit_fields():
    fields = loadtab("regional_fields")
    estimates = loadtab("regional_estimates").set_index(["side", "anchor"])
    variants = loadtab("regional_variants")
    primary = variants.query("scenario=='main' and second=='glycolysis_hypoxia'").set_index(
        ["side", "first"]
    )
    require(len(primary) == 14 and not fields.duplicated(["side", "x", "y"]).any(), "Region design")
    for (side, gene), row in primary.iterrows():
        a = fields[fields.side == side]
        same(a.block, (a.x // 4) + (a.y // 4) * 1000)
        require(a.A_cells.min() >= 10 and a.B_cells.min() >= 10, "Regions too small")
        same(row.cells, (a.A_cells + a.B_cells).sum())
        point = estimates.loc[(side, gene)]
        same([point.fields, point.blocks], [len(a), a.block.nunique()])

        def correlation(k, h, a=a, gene=gene):
            return spearmanr(
                a[k + "_" + gene] / a[k + "_total"],
                a[h + "_glycolysis_hypoxia"] / a[h + "_total"],
            ).statistic

        ab, ba = correlation("A", "B"), correlation("B", "A")
        same([row.ab, row.ba, point.rho], [ab, ba, (ab + ba) / 2])
        if side == "S":
            same(estimates.loc[("R-S", gene), "rho"], estimates.loc[("R", gene), "rho"] - point.rho)
    return {"disjoint_fields": len(fields), "rank_correlations": len(primary) * 2}


def audit_geography():
    profiles = loadtab("geography_profiles").set_index("gsm", verify_integrity=True)
    pairs = loadtab("geography_pairs")
    r = loadtab("geography_results")
    c = loadtab("geography_correlations").set_index("gsm")
    require(
        len(profiles) == 30
        and len(pairs) == 12
        and c.shape == (6, 6)
        and c.index.equals(c.columns)
        and c.index.equals(profiles.index[:6]),
        "Skin challenges",
    )
    same(c, c.T)
    same(np.diag(c), 1)
    require(min(c.iloc[i, i + 1] for i in range(0, 6, 2)) > 0.998, "Check technical similarity")
    for key in ["Rhoq/Rhoj", "Rhoq/Cdc42", "Rhoj/Cdc42"]:
        a, b = key.split("/")
        same(profiles[a] / profiles[b], profiles[key])
    keys = pairs.columns[4:]
    require(
        len(r) == len(keys) * 5 and not r.duplicated(["study", "region", "measure"]).any(),
        "Regional design",
    )
    for k in ["control", "wound"]:
        u = profiles.loc[pairs[k]]
        require(
            np.array_equal(u.region, pairs.site)
            and np.array_equal(u.library, pairs.library)
            and u.condition.eq("intact" if k == "control" else "wound").all(),
            "Region pairing",
        )
    same(
        pairs[keys],
        profiles.loc[pairs.wound, keys].to_numpy() / profiles.loc[pairs.control, keys].to_numpy(),
    )
    for row in r.itertuples():
        region = profiles[profiles.region == row.region]
        ref = region if row.matched else profiles[profiles.region == "Unwounded"]
        a = ref[ref.condition == "intact"][row.measure].to_numpy()
        b = region[region.condition == "wound"][row.measure].to_numpy()
        require(len(a) == row.n_intact and len(b) == row.n_wound, "Library count")
        la, lb = np.log(a), np.log(b)
        same(
            [row.control, row.wound, row.fold, row.delta],
            [
                np.exp(la.mean()),
                np.exp(lb.mean()),
                np.exp(lb.mean() - la.mean()),
                (lb.mean() - la.mean()) / np.log(2),
            ],
        )
        if row.matched:
            z = np.log(pairs.loc[pairs.site == row.region, row.measure].to_numpy())
            same(row.positive, (z > 0).sum())
            drops = [np.delete(z, i).mean() for i in range(len(z))]
        else:
            drops = [np.delete(lb, i).mean() - la.mean() for i in range(len(lb))] + [
                lb.mean() - np.delete(la, i).mean() for i in range(len(la))
            ]
        same([row.omit_low, row.omit_high], np.exp([min(drops), max(drops)]))
    return {"wound_regions": len(c), "site_pairs": len(pairs)}


def audit_treated():
    t = loadtab("multiplex_rates")
    tags = loadtab("multiplex_tags")
    runs = loadtab("multiplex_runs").set_index("run", verify_integrity=True)
    require(
        set(runs.index) == {"short", "long"}
        and len(tags) == 36
        and not t.duplicated(["run", "scheme", "tag", "group", "gene"]).any(),
        "Run identity",
    )
    same(t.cpm, div(t["count"], t.total, 1e6))
    same(t.pct, div(t.detected, t.cells, 100))
    require((t.detected <= t.cells).all() and (t.detected <= t["count"]).all(), "Cells")
    keys = ["cells", "total", "count", "detected"]
    for run, q in t.groupby("run"):
        for scheme, v in tags[tags.run == run].groupby("scheme"):
            same(
                [v.cells.sum(), v.passed.sum(), v.declared.sum()],
                [runs.loc[run, "cells"], runs.loc[run, "cells_qc"], 4],
            )
            s = q[q.scheme == scheme]
            named = s[s.tag != "declared"].groupby(["group", "gene"])[keys].sum()
            grouped = s[s.tag == "declared"].set_index(["group", "gene"])
            same(named, grouped.loc[named.index, keys])
            for j in v[v.declared].itertuples():
                a = s[(s.tag == j.tag) & (s.gene == "Rhoq")].set_index("group")
                same(
                    [
                        a.loc["all", "cells"],
                        a.loc["all", "total"],
                        a.loc["myeloid", "cells"],
                        a.loc["tumor", "cells"],
                    ],
                    [j.passed, j.total_rna, j.myeloid, j.tumor],
                )
        for mode, col in [("main", "cells_qc"), ("mt10", "cells_mt10")]:
            a = q[q.scheme == mode]
            allcells = a[a.group == "all"].set_index("gene")[keys]
            same(allcells.cells, runs.loc[run, col])
            same(
                a[~a.group.isin(["all", "exclusive"])].groupby("gene")[keys].sum().loc[allcells.index],
                allcells,
            )
    return {
        "pooled_runs": len(runs),
        "pre_tag_qc": int(runs.cells_qc.sum()),
        "tag_combinations": len(tags),
    }


def audit_myeloid():
    t = loadtab("myeloid_contrasts")
    s = loadtab("myeloid_summary")
    keys = ["source", "rule", "contrast", "gene"]
    require(
        not t.duplicated([*keys, "unit"]).any() and not s.duplicated(keys).any(), "Repeated association"
    )
    require(
        t.groupby("source").unit.nunique().to_dict()
        == {"GSE208205": 6, "GSE306115": 2, "Xenium": 2, "skin": 16}
        and t.query("source=='Xenium' and gene=='Rhoq'").empty,
        "Myeloid units",
    )
    same(t.delta, t.yes_cpm - t.no_cpm)
    same(t.fold, div(t.yes_cpm, t.no_cpm))
    same(t.eligible, (t.yes_cells >= 20) & (t.no_cells >= 20) & (t.yes_umi + t.no_umi >= 20))
    require(
        (
            (t.yes_cells + t.no_cells <= t.retained)
            & (t.yes_umi + t.no_umi <= t["count"])
            & (t.yes_positive + t.no_positive <= t.detected)
            & (t.yes_cells <= t.yes_raw)
            & (t.no_cells <= t.no_raw)
        ).all(),
        "Overlapping strata",
    )
    summary = s.set_index(keys)
    for k, g in t.groupby(keys):
        a = summary.loc[k]
        b = g[g.eligible]
        same(
            [a.units, a.eligible, a.higher, a.lower, a.finite],
            [len(g), len(b), (b.delta > 0).sum(), (b.delta < 0).sum(), b.fold.notna().sum()],
        )
        if a.finite:
            same([a.minimum, a["median"], a.maximum], [b.fold.min(), b.fold.median(), b.fold.max()])
        if k == ("GSE208205", "main", "Ccr2", "Rhoq") and a.higher + a.lower == 6:
            y = np.array([sum((i >> j) & 1 for j in range(6)) for i in range(64)])
            same(a.p, (abs(y - 3) >= abs(a.higher - 3)).mean())
        else:
            require(pd.isna(a.p), "Unplanned test")
    return {"myeloid_units": t.unit.nunique(), "myeloid_contrasts": len(t)}


def audit_mixture():
    d = loadtab("mix_myeloid")
    m = loadtab("mix_matched")
    context = (
        loadtab("myeloid_contrasts")
        .query("source=='Xenium' and rule=='main' and gene=='Cdc42'")
        .set_index(["unit", "contrast"])
    )
    ref = loadtab("micro_rates").query("mode=='Q20' and group=='myeloid'").set_index(["side", "gene"])
    require(
        len(d) == 140 and len(m) == 56 and not d.duplicated(["rule", "group", "gene"]).any(),
        "Myeloid composition design",
    )
    for side in "SR":
        total = d[side + "_total"]
        same(d[side + "_share"], total / total.groupby([d.rule, d.gene]).transform("sum"))
        same(d[side + "_rate"], 1e4 * d[side + "_count"] / total)
        cells = context.loc[(side, "Ccr2"), "n"]
        c = context.loc[(side, "Ccr2"), "yes_raw"]
        w = context.loc[(side, "trio"), "yes_raw"]
        single = context.loc[(side, "exclusive"), "yes_raw"]
        paired = d[(d.rule == "main") & (d.gene == "three_wound")].set_index("group")
        same(paired.loc[[0, 1], side + "_cells"], [cells - c, c])
        same(paired.loc[[0, 1], side + "_any"], [w - c + single, c - single])
        same(paired[side + "_multi"].sum(), ref.loc[(side, "three_wound"), "positive"])
        for g, block in d[d.rule == "main"].groupby("gene"):
            same(
                [block[side + "_" + k].sum() for k in ["cells", "total", "count"]],
                ref.loc[(side, g), ["cells", "total", "count"]].to_numpy(float),
            )
    same(d.fold, div(d.R_rate, d.S_rate))
    same(d.within, (d.R_rate - d.S_rate) * (d.S_share + d.R_share) / 2)
    same(d.composition, (d.R_share - d.S_share) * (d.S_rate + d.R_rate) / 2)
    for col in ["within", "composition"]:
        same(d["sum_" + col], d.groupby(["rule", "gene"])[col].transform("sum"))
    same(d.delta, d.sum_within + d.sum_composition)
    for _, block in m.groupby(["side", "design", "group"]):
        a = block.set_index("gene")
        same(a.loc["three_wound", "rate"], a.loc[["Acp5", "Egln3", "Fam20c"], "rate"].sum())
    return {"myeloid_partitions": d.rule.nunique(), "accounting_rows": len(d)}


def audit_notch():
    a = loadtab("notch_samples")
    d = loadtab("notch_interventions").set_index(["tissue", "treatment", "gene"])
    require(
        len(a) == 30 and a.gsm.is_unique and a.column.is_unique and len(d) == 90,
        "Mouse endothelial design",
    )
    mapping = readj(HERE / "notch_mapping.json")["mapping"]
    require(
        a.set_index("gsm")[["column", "experiment", "run"]].to_dict("index") == mapping,
        "SRA and GEO sample linkage",
    )
    for (site, drug, g), row in d.iterrows():
        q = a[(a.tissue == site) & (a.treatment == drug)]
        x = q[q.arm == "Control"][g].to_numpy()
        y = q[q.arm == drug][g].to_numpy()
        same([len(x), len(y)], [row.controls, row.interventions])
        if np.isnan(x).all() and np.isnan(y).all():
            require(pd.isna(row.fold), "Never zero-fill missing genes")
            continue

        def fold(u, v):
            return np.prod(1 + v) ** (1 / len(v)) / np.prod(1 + u) ** (1 / len(u))

        removed = [fold(np.delete(x, i), y) for i in range(len(x))] + [
            fold(x, np.delete(y, j)) for j in range(len(y))
        ]
        same(
            [row.control, row.treated, row.fold, row.omit_min, row.omit_max],
            [np.mean(x), np.mean(y), fold(x, y), min(removed), max(removed)],
        )
    panel = ["Hes1", "Hey1", "Hey2", "Nrarp"]
    same(a[panel].sum(1, min_count=4), a.response)
    local = loadtab("notch_local")
    p = loadtab("notch_spatial").set_index(["rule", "group", "mode", "gene"])
    require(
        "Rhoq" not in set(local.gene) and local["count"].le(local.total).all(), "Spatial measurements"
    )
    same(1e4 * local["count"] / local.total, local.rate)
    for side in "SR":
        v = local[local.side == side].set_index(p.index.names, verify_integrity=True)
        same(v.loc[p.index, "rate"], p[side])
        prev = loadtab("spatial_groups").query(
            "side==@side and group in ['tumor','endothelial'] and mode in ['Q20','nuclear']"
        )
        join = prev.merge(
            local.query("side==@side and rule=='group'"),
            on=["gene", "group", "mode"],
            validate="1:1",
            suffixes=("_earlier", "_new"),
        )
        require(len(join) >= 24, "Prior spatial overlap")
        same(join.count_earlier, join.count_new)
        same(join.rate_earlier, join.rate_new)
        for _, f in v.reset_index().groupby(["rule", "group", "mode"]):
            g = f.set_index("gene")["count"]
            same(g.response, g[panel].sum())
            for k in panel:
                same(g.response - g[k], g["without_" + k])
    same(p.fold, div(p.R, p.S))
    same(p.delta, p.R - p.S)
    ec = loadtab("notch_endothelium")
    old = loadtab("sorted_ec").rename(columns={"sample": "label"})
    joined = ec[ec.source == "GSE319704"].merge(old, on=["label", "gene"], validate="1:1")
    require(len(joined) >= 60, "Sorted reference")
    same(joined.cpm_x, joined.cpm_y)
    same(ec.cpm, div(ec["count"], ec.total, 1e6))
    skin = loadtab("skin_expression").query(
        "unit=='sample' and level=='lineage' and lineage=='Endothelial'"
    )
    r = ec.query("source=='skin' and unit=='sample' and gene in ['Cdc42','Rhoj','Rhoq']").merge(
        skin, left_on=["label", "gene"], right_on=["sample", "gene"], validate="1:1"
    )
    require(len(r) == 24, "Skin EC target overlap")
    same(r.cpm_x, r.cpm_y)
    u = loadtab("notch_pools")
    v = loadtab("notch_blockade")
    require(u.gsm.nunique() == 16 and len(u) == 720 and len(v) == 360, "Endothelial assays")
    same(u.cpm, div(u["count"], u.total, 1e6))
    sums = u.pivot(index=["gsm", "rule"], columns="gene", values="count")
    same(sums[panel].sum(1), sums.response)
    gate = u.pivot(index=["gsm", "gene"], columns="rule", values="cells")
    require(((gate.strict <= gate.main) & (gate.main <= gate.permissive)).all(), "Nested labels")
    base = u.set_index(["tissue", "hour", "rule", "gene", "arm"])
    for item in v.itertuples():
        one, two = [
            base.loc[(item.tissue, item.hour, item.rule, item.gene, key)]
            for key in (item.control, item.block)
        ]
        same(
            [one.cpm, two.cpm, two.cpm - one.cpm, div(two.cpm, one.cpm).item()],
            [item.base_cpm, item.block_cpm, item.delta, item.fold],
        )
        require(
            item.supported
            == bool(min(one.cells, two.cells) >= 20 and one["count"] + two["count"] >= 10),
            "Pool limits",
        )
    return {
        "sorted_interventions": len(a),
        "ec_pools": u.gsm.nunique(),
        "notch_spatial": len(p),
        "ec_controls": len(joined),
    }


def audit_stroma():

    from ..tumor.matrices import PUBLIC
    from . import stroma_cells as sc

    roster = loadtab("stroma_inventory")
    d = loadtab("stroma_effects")
    test = loadtab("stroma_test").iloc[0]
    ids = ["source", "unit", "variant"]
    require(
        len(roster) == 58
        and not roster.duplicated(ids).any()
        and not d.duplicated([*ids, "design", "comparison"]).any(),
        "Stromal design",
    )
    merged = d[d.design != "singleton"].merge(roster, on=ids, validate="m:1")
    require(
        (merged.cells == merged.eligible).all() and len(merged) == sum(d.design != "singleton"),
        "Stromal overlap populations",
    )
    same(d.delta, d.chem - d.inter)
    same(d.chem, d.left_chem - d.right_chem)
    same(d.inter, d.left_inter - d.right_inter)
    eligible = (d.cells >= 20) & (d.left >= 5) & (d.right >= 5) & (d.mass >= 3 - 1.0e-10)
    require(
        d.supported.equals(eligible)
        and eligible.equals(d.delta.notna())
        and (
            (d.matched_left <= d.left) & (d.matched_right <= d.right) & ((d.left + d.right) <= d.cells)
        ).all(),
        "Stromal eligibility",
    )
    # Replay each primary tumor contrast using scalar sums within each depth stratum.
    main = d.query(
        "source=='GSE208205' and variant=='main' and design=='depth' and comparison=='Rhoq vs Rhoj'"
    ).set_index("unit")
    require(
        len(main) == 6 and set(main.index) == set(PUBLIC) and main.cells.sum() == 5253,
        "Matrix intersections",
    )
    for i, unit in enumerate(PUBLIC):
        a = sc.read(i).query("label=='matrix' and other>=100").copy()
        v = main.loc[unit]
        total, mass, n = np.zeros(4), 0.0, 0
        for _, f in a.groupby(np.floor(5 * np.log2(a.other))):
            left = f[(f.Rhoq > 0) & (f.Rhoj == 0)]
            right = f[(f.Rhoq == 0) & (f.Rhoj > 0)]
            if min(len(left), len(right)) == 0:
                continue
            n += 1
            w = 1.0 / (1 / len(left) + 1 / len(right))
            mass += w
            for j, b in enumerate([left, right]):
                for k, g in enumerate(["chemokine", "interstitial"]):
                    vals = b[["marker_" + gene for gene in sc.SETS[g]]].sum(1)
                    total[2 * j + k] += w * np.log1p(10000 * vals / b.other).mean()
        same(total / mass, [v.left_chem, v.left_inter, v.right_chem, v.right_inter])
        same([v.mass, v.strata, v.cells], [mass, n, len(a)])
    npos = int((main.delta > 0).sum())
    same(
        [npos, test.eligible, test.positive, test.negative, test.p],
        [4, 6, 4, 2, binomtest(npos, 6).pvalue],
    )
    require(not test.success, "Revisit stromal comparison")
    # Single-marker comparisons must agree with independent analyses before the contrast was proposed.
    original = loadtab("marker_sensitivity").query(
        "selection=='marker' and terms=='depth' and score=='joint'"
    )
    unpaired = d[
        d.source.isin(["atlas", "GSE280067", "GSE297449"])
        & d.comparison.isin(TARGETS)
        & (d.variant == "main")
        & (d.design == "depth")
        & d.supported
    ]
    for panel, col in [("chemokine", "chem"), ("interstitial", "inter")]:
        old = original[original.panel == panel]
        check = old.merge(
            unpaired,
            left_on=["source", "library", "gene"],
            right_on=["source", "unit", "comparison"],
            how="inner",
            validate="1:1",
            suffixes=("_old", "_new"),
        )
        require(len(check) == len(old) == len(unpaired), "Stromal comparison coverage")
        same(check.delta_old, check[col])
    counts = loadtab("stroma_check")
    detail = loadtab("stroma_details")
    all_sources = loadtab("stroma_sources")
    require(
        len(counts) == 648 and len(detail) == 324 and len(all_sources) == 6 * len(GROUPS) * 18,
        "Source completeness",
    )
    same(counts.rate, div(counts["count"], counts.total, 1e4))
    same(all_sources.share, div(all_sources["count"], all_sources.region_count))
    for side in "SR":
        m = counts[counts.side == side]
        idx = ["mode", "rule", "gene"]
        keys = ["side", "mode", "gene"]
        same(m.set_index(idx).sort_index().rate, detail.set_index(idx).sort_index()[side])
        st = m[m.rule == "main"].set_index(keys).sort_index()
        ref = (
            all_sources[(all_sources.side == side) & (all_sources.group == "stromal")]
            .set_index(keys)
            .sort_index()
        )
        for col in ["cells", "count", "total"]:
            same(st[col], ref[col])
    same(
        all_sources.groupby(["side", "mode", "gene"])["count"].sum(),
        all_sources.groupby(["side", "mode", "gene"]).region_count.first(),
    )
    for field in ["fold", "delta"]:
        keep = detail.supported & (detail[field + "_n"] >= 4750)
        val = div(detail.R, detail.S) if field == "fold" else detail.R - detail.S
        same(detail[field], np.where(keep, val, np.nan))
    return {
        "stroma_comparisons": len(d),
        "stroma_gates": len(roster),
        "stroma_local": len(detail),
        "stroma_replay": len(unpaired),
        "stroma_positive": npos,
    }


def audit_metabolism(records):
    origin = loadtab("metabolic_sources")
    raw = loadtab("metabolic_samples")
    estimates = loadtab("metabolic_tests")
    a = raw[raw.scenario == "main"]
    prim = a[a.eligible]
    model = a[a.source == "GSE208205"]
    geo = a[a.source == "GSE279468"].set_index("sample")
    atlas = a[a.source == "Xenium"].set_index("sample")
    require(
        len(a) == a["sample"].nunique() == 23
        and len(origin) == 17
        and len(geo) == 15
        and origin.cells.sum() == 32611
        and origin.lanes.sum() == 166
        and (origin.cells == 0).sum() == 2
        and (origin.cells == 35).sum() == 1,
        "Braf cell selection",
    )
    same(geo.n, origin.set_index("sample").loc[geo.index, "cells"])
    require(
        (geo.eligible == (geo.kind.eq("primary") & (geo.n >= 200))).all()
        and (geo.kind == "transplant").sum() == 6
        and len(prim) == 8
        and prim.n.sum() == 22410
        and len(model) == 6
        and model.n.sum() == 18659
        and atlas.Rhoq_positive.isna().all()
        and atlas.Rhoq_synthesis.isna().all(),
        "Braf and YUMMER units",
    )
    same(atlas.loc[["S", "R"], "n"], [56809, 32677])
    same(raw.gap, raw.Rhoj_glycolysis - raw.Cdc42_glycolysis)
    old = loadtab("melanoma_context")
    for r in pd.concat([model, atlas.reset_index()]).itertuples():
        q = old[old["sample"] == r.sample]
        same(q.cells, r.n)
        for gene in q.anchor.unique():
            same(q[q.anchor == gene].detected_x, getattr(r, gene + "_positive"))
    for r in estimates.itertuples():
        key = "gap" if r.anchor == "Rhoj minus Cdc42" else r.anchor + "_" + r.panel
        data = raw[raw.eligible & (raw.scenario == r.scenario)]
        v = data[key].dropna().to_numpy()
        require(
            len(v) == r.n and (v < 0).sum() == r.negative and (v > 0).sum() == r.positive, "Effect signs"
        )
        loo = (v.sum() - v) / (len(v) - 1)
        same(
            [r.mean, r.median, r.low, r.high, r.loo_low, r.loo_high],
            [v.mean(), np.median(v), v.min(), v.max(), loo.min(), loo.max()],
        )
        if r.family != "sensitivity":
            signed = np.array([0.0])
            for value in v:
                signed = np.r_[signed + value, signed - value]
            same(r.p, np.mean(np.abs(signed) >= abs(v.sum()) - 1e-12))
            same(r.sign_p, binomtest(int((v < 0).sum()), int((v != 0).sum())).pvalue)
            same([r.assignments, r.tail], [2 ** len(v), round(r.p * len(signed))])
    require(
        len(estimates) == 18
        and estimates.family.eq("primary").sum() == 1
        and not records["metabolic"]["transferred"],
        "Single state prediction failed",
    )
    same(prim.gap.mean(), 0.07024197589183147)
    require((model.gap < 0).all() and (prim.gap < 0).sum() == 1, "Contradictory metabolic directions")
    secondary = estimates[estimates.family == "secondary"]
    require(len(secondary) == 6, "Secondary panel")
    same(secondary.q, false_discovery_control(secondary.p.to_numpy()))
    for gene in ["Rhoj", "Rhoq"]:
        require(
            (model[gene + "_synthesis"] < 0).all() and (prim[gene + "_synthesis"] < 0).all(),
            "RNA synthesis direction",
        )
    return {
        "braf_cells": int(prim.n.sum()),
        "braf_primary": len(prim),
        "metabolic_contrasts": len(estimates),
    }


def audit_cycle():
    rates = loadtab("cycle_strata")
    mix = loadtab("cycle_mix")
    for r in mix.itertuples():
        q = rates[(rates.gene == r.gene) & (rates["mode"] == r.mode)].sort_values("breadth")
        require(
            q.breadth.tolist() == [0, 1, 2]
            and r.draws == 5000
            and r.S_blocks == 24
            and r.R_blocks == 18,
            "Spatial classes",
        )
        same([q.S_cells.sum(), q.R_cells.sum()], [56809, 32677])
        for side, label in [("S", r.s), ("R", r.r)]:
            total = q[side + "_total"]
            count = q[side + "_count"]
            same(q[side + "_weight"], total / total.sum())
            same(q[side + "_rate"], 1e4 * count / total)
            same(label, 1e4 * count.sum() / total.sum())
        same(q.fold, q.R_rate / q.S_rate)
        same(r.fold, r.r / r.s)
        same(r.difference, r.r - r.s)
        same(r.within, 0.5 * ((q.R_rate - q.S_rate) * (q.S_weight + q.R_weight)).sum())
        same(r.mix, 0.5 * ((q.R_rate + q.S_rate) * (q.R_weight - q.S_weight)).sum())
        same(r.difference, r.within + r.mix)
    require(len(mix) == 8 and len(rates) == 24, "Spatial cycle totals")
    omitted = loadtab("cycle_omissions")
    reference = loadtab("metabolic_samples").query("scenario=='main' and eligible").set_index("sample")
    for gene in ["Cdc42", "Rhoj", "Rhoq"]:
        full = omitted[(omitted.omitted == "none") & (omitted.gene == gene)].set_index("sample")
        same(full.loc[reference.index, "r"], reference[gene + "_synthesis"])
    require(len(omitted) == 264 and omitted.omitted.nunique() == 11, "Omitted-marker analysis")
    states = loadtab("cycle_links")
    meta = loadtab("cycle_units")
    controls = loadtab("cycle_reference")
    summary = loadtab("cycle_summary")
    keys = ["source", "sample", "population", "subset", "gene"]
    base = states[states.adjust == "complexity"].set_index(keys, verify_integrity=True)
    require(
        len(controls) == 99 * len(base) and controls.groupby(keys).control.nunique().eq(99).all(),
        "Detection matching",
    )
    selected = meta[meta.supported].set_index(keys, verify_integrity=True).loc[base.index]
    same(base.positive, selected.positive)
    require(
        len(base) == meta.supported.sum()
        and (base.cells >= 200).all()
        and (base.positive >= 10).all()
        and ((base.cells - base.positive) >= 10).all(),
        "Matched samples",
    )
    ref = controls.merge(base.reset_index()[keys + ["target_r"]], on=keys, validate="many_to_one")
    pct = (ref.r < ref.target_r).astype(float) + 0.5 * (ref.r == ref.target_r)
    ref["pct"] = pct.where(ref.r.notna() & ref.target_r.notna())
    same(ref.groupby(keys).pct.mean().reindex(base.index), base.percentile)
    same(ref.groupby(keys).r.median().reindex(base.index), base.control_r)
    inds = ["source", "population", "subset", "gene", "adjust"]
    gp = states.groupby(inds)
    h = summary.set_index(inds, verify_integrity=True).sort_index()
    same(gp.target_r.median(), h["median"])
    same(gp.percentile.median(), h.percentile)
    same(gp.target_r.count(), h.usable)
    same(
        states.assign(negative=states.target_r < 0, lower=states.percentile <= 0.1)
        .groupby(inds)[["negative", "lower"]]
        .sum(),
        h[["negative", "lower_tenth"]],
    )
    return {
        "cycle_groups": len(summary),
        "cycle_controls": len(controls),
        "cycle_decompositions": len(mix),
    }


def audit_reporter():
    reporter = loadtab("culture_reporter")
    transcripts = loadtab("culture_isoforms")
    libs = ["C1", "C2", "Q1", "Q2"]
    source = loadtab("culture_origin")
    counts = loadtab("culture_annotation")
    require(
        sorted(source.library) == libs
        and source.accession.nunique() == 4
        and len(counts) == 3
        and counts.higher_in_C.eq(10).all()
        and set(reporter.version) == {24, 36, 47},
        "Reporter sample identity",
    )
    raw = transcripts.groupby(["version", "gene"])[libs].sum()
    totals = reporter.set_index(["version", "gene"], verify_integrity=True).sort_index()
    same(raw, totals[libs])
    same(raw[libs[:2]].mean(axis=1), totals.cycling)
    same(raw[libs[2:]].mean(axis=1), totals.quiescent)
    same(totals.quiescent / totals.cycling, totals.Q_over_C)
    require(
        len(reporter) == 39
        and (totals.Q_above_C == (raw[libs[:2]].max(axis=1) < raw[libs[2:]].min(axis=1))).all()
        and totals.matched.eq(200).all(),
        "Reporter contrasts",
    )
    for k in ("CDC42", "RHOJ", "RHOQ"):
        z = reporter[reporter.gene == k]
        require(
            z.Q_above_C.eq(k != "CDC42").all() and z[libs].nunique().eq(1).all(), "Reporter outcomes"
        )
    return {
        "reporter_assayed": 185299,
        "reporter_mapped": int(counts[counts.version == 36].mapped.item()),
    }


def audit_synthesis_rates():
    rates = loadtab("synthesis_rates")
    strata = loadtab("synthesis_bins")
    units = loadtab("cycle_units").query("subset=='main'").rename(columns={"population": "group"})
    keys = ["source", "sample", "group", "gene", "method"]
    main = rates[rates.method == "complexity"]
    joined = main.merge(units, on=keys[:4], validate="one_to_one", suffixes=("", "_check"))
    require(len(main) == len(units) == len(joined), "Synthesis arm units")
    same(joined.cells, joined.cells_check)
    same(joined.positive, joined.positive_check)
    same(joined.high_cells, joined.several_markers)
    same(joined.low_cells, joined.cells - joined.with_marker)
    same(rates.cells, rates.low_cells + rates.one + rates.high_cells)
    require(not strata.duplicated([*keys, "stratum"]).any(), "Ambiguous detection bin")
    s = strata.copy()
    q = s.low_n * s.high_n / (s.low_n + s.high_n).replace(0, np.nan)
    s["support"] = q.fillna(0)
    z = s.groupby(keys).support.transform("sum")
    same(s.weight, (s.support / z).fillna(0))
    s = s[s.weight > 0].copy()
    matched = rates[rates.strata > 0].set_index(keys, verify_integrity=True).sort_index()
    require((s.groupby(keys).size() == matched.strata).all(), "Common strata")
    for k in ["low", "high"]:
        size = s[k + "_n"]
        s["fraction"] = s.weight * s[k + "_positive"] / size
        s["uncertainty"] = s.weight.pow(2) / size
        s["absolute"] = s.weight * s[k + "_molecules"] / size
        grouped = s.groupby(keys)
        same(matched[k + "_kept"], grouped[k + "_n"].sum())
        same(matched[k + "_percent"], 100 * grouped.fraction.sum())
        same(matched[k + "_effective"], 1 / grouped.uncertainty.sum())
        same(matched[k + "_mean"], grouped.absolute.sum(min_count=1))
    same(rates.difference, rates.high_percent - rates.low_percent)
    allowed = (
        (rates.cells >= 200)
        & (rates.positive >= 10)
        & (rates.cells - rates.positive >= 10)
        & (rates.low_effective >= 20 - 1e-9)
        & (rates.high_effective >= 20 - 1e-9)
    )
    require(allowed.equals(rates.supported), "Synthesis effect eligibility")
    return {"marker_pairs": len(rates), "marker_strata": len(strata)}


def audit_additional(records):
    require(
        not any(
            records[k]["success"]
            for k in [
                "sorted_test",
                "paired_test",
                "transfer_test",
                "serial_test",
                "geography",
                "multiplex",
                "notch",
                "stroma",
            ]
        ),
        "Revisit failed tests",
    )
    return (
        audit_fibroblast()
        | audit_models()
        | audit_fields()
        | audit_geography()
        | audit_treated()
        | audit_myeloid()
        | audit_mixture()
        | audit_notch()
        | audit_stroma()
        | audit_metabolism(records)
        | audit_cycle()
        | audit_reporter()
        | audit_synthesis_rates()
    )


def main():
    records, paths, checked = verify_records()
    print("Checking raw input SHA-256, all registered rates and calibrated tests", flush=True)
    summary = {
        "skin": audit_skin(records),
        "spatial": audit_spatial(records),
        "tests": audit_contrasts(),
        "additional": audit_additional(records),
    }
    print("Readback", summary, flush=True)
    sources = [
        Path(__file__),
        HERE / "launch.py",
        HERE / "run.sh",
        HERE.parent / "run.sbatch",
        *HERE.glob("*.json"),
    ]
    finish(
        "verify",
        paths,
        sources,
        [WORK / p for p in DISPLAY],
        stages=RECORDS,
        checked=checked,
        summary=summary,
        jobs={k: r["job"] for k, r in records.items()},
    )


if __name__ == "__main__":
    main()
