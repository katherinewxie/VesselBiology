"""Compare two label sets on exactly the same YUMMER cells, retaining only aggregate outputs.

Run on the authorized checkout after the 15-section pipeline and yummer.gtpase.verify.
The two analyses are sensitivity checks on one pair of sections, never independent cohorts.
"""

from __future__ import annotations

import json
from functools import cache
from math import comb, isclose
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import false_discovery_control

from arborst.common import readj, require, sha
from yummer.gtpase.base import DEST, SEED, SIDES, before, get_spatial, loadtab
from yummer.gtpase.regional import resample_corr
from yummer.gtpase.spatial import blocks, group_reduce
from yummer.response.base import MODULES, matrix

if __package__:
    from .common import CACHE, GENES, MIN_TX, OUT, ROOT, SAMPLES, STATES, folder
    from .cross_checks import distance_check, skin
    from .pathway_sets import checked_modules
    from .states import state_decomposition
else:
    from common import CACHE, GENES, MIN_TX, OUT, ROOT, SAMPLES, STATES, folder
    from cross_checks import distance_check, skin
    from pathway_sets import checked_modules
    from states import state_decomposition

HERE = Path(__file__).resolve().parent
TARGETS = ("Rhoj", "Cdc42", "Cdc42ep4", "Pak1", "Foxc2", "Igf2bp1")
COMPARE = "Yummer1.7 resistant / sensitive"
SCREENS = (
    "Hallmark: Interferon gamma response",
    "Cell cycle",
    "Hallmark: E2F targets",
    "Hallmark: Hypoxia",
    "Hallmark: Glycolysis",
    "mTORC1 / S6 output",
    "Hallmark: mTORC1 signaling",
    "Reactome: mTORC1 mediated signalling",
    "Reactome: mTOR signalling",
    "Reactome: RHOJ GTPase cycle",
    "Reactome: CDC42 GTPase cycle",
    "Tip-cell and sprouting",
)
MODULE_KEYS = ("IFN", "division", "synthesis", "glycolysis_hypoxia", "pigment", "ERK_feedback")
STUDY = "gtpase_skin_tumor"
CODE = (
    "common.py",
    "inputs.py",
    "extract.py",
    "typing_cells.py",
    "stats.py",
    "robustness.py",
    "within.py",
    "states.py",
    "pathways.py",
    "pathway_sets.py",
    "pathway_coverage.json",
    "reconcile.py",
    "cross_checks.py",
)
UPSTREAM = (
    "extraction",
    "typing_validation",
    "recount",
    "robustness",
    "sections",
    "lineages",
    "contrasts",
    "decomposition",
    "depth",
    "vessel_distance",
    "codetection",
    "within",
    "quality_correlation",
    "states",
    "state_decomposition",
    "module_levels",
    "module_contrasts",
    "module_association",
)
OUTPUTS = (
    "scopes",
    "cross_labels",
    "programs",
    "block_sensitivity",
    "agreement",
    "map_bins",
    "background",
    "scale_check",
    "shared_states",
    "landmarks",
    "skin_labels",
    "skin_reference",
)


def table(name):
    return pd.read_csv(OUT / (name + ".tsv"), sep="\t", keep_default_na=False, na_values=[""])


def exact_order(expected, observed):
    expected, observed = pd.Index(expected), pd.Index(observed)
    require(
        len(expected) == len(observed)
        and expected.is_unique
        and observed.is_unique
        and expected.notna().all()
        and observed.notna().all(),
        "Nonbijective axes",
    )
    order = observed.get_indexer(expected)
    require((order >= 0).all(), "Mismatched cell or feature identifiers")
    return order


def verify_sources(name, side, inputs, signature):
    a = inputs["sections"][name]
    anchor = before("native_" + side, cache=True)
    raw = readj(anchor)
    require(
        raw["name"] == name
        and raw["workbook_row"] == a["row"]
        and a["agent"] == "unspecified"
        and a["group"] == "YUMMER"
        and raw["n_cells"] == a["cells"]
        and raw["n_q20"] == a["counts"]["tx_total"]
        and raw["absent"] == ["Rhoq"]
        and raw["genes"] == 5006
        and raw["raw"]["workbook"] == inputs["workbooks"][a["workbook"]]["sha256"]
        and sha(anchor) == signature["files"][anchor.relative_to(ROOT).as_posix()],
        "YUMMER provenance mismatch",
    )
    for k in (
        "cells.parquet",
        "gene_panel.json",
        "cell_feature_matrix.h5",
        "experiment.xenium",
        "transcripts.parquet",
    ):
        require(
            raw["raw"][k.removesuffix(".parquet") if k == "transcripts.parquet" else k]
            == a["source_sha256"][k],
            f"Different sources for {k}",
        )
    return a


def align(name, side, panel, typed, audit):
    c, native_genes, z = get_spatial(side)
    x, obs, genes = matrix(name)
    t = pd.read_parquet(CACHE / f"{name}.cells.parquet")
    y = sparse.load_npz(CACHE / f"{name}.npz")
    p = folder(name) / "cell_feature_matrix.h5"
    require(sha(p) == audit["source_sha256"][p.name], "Source matrix changed")
    with h5py.File(p) as f:
        bc = f["matrix/barcodes"].asstr()[:]
    rows = exact_order(obs.cell_id, bc)
    cols = exact_order(genes, panel)
    require(
        y.shape == (len(t), len(panel)) and (x != y[rows][:, cols]).nnz == 0,
        "Cell-by-gene mismatch after alignment",
    )
    j = genes.get_indexer(native_genes)
    require(
        (j >= 0).all() and np.array_equal(x[:, j].toarray(), z["Q20"]), "Native recount does not agree"
    )
    t0 = t.iloc[rows]
    for k, field in (("x_um", "x"), ("y_um", "y"), ("depth", "total"), ("nuclear", "nuc_total")):
        require(np.array_equal(c[k], t0[field]), f"Count or centroid mismatch in {field}")
    for gene in GENES:
        for key, col in (("Q20", gene), ("nuclear", "nuc_" + gene)):
            require(np.array_equal(z[key][:, native_genes.get_loc(gene)], t0[col]), f"Recount {col}")
    a = typed.loc[typed.region.eq(name)].sort_values("row")
    good = np.flatnonzero(t.total.to_numpy() >= MIN_TX)
    require(
        np.array_equal(a.row, good)
        and all(np.array_equal(a[k], t[k].to_numpy()[good]) for k in t)
        and np.array_equal(a.post >= 0.9, a.type != "Ambiguous"),
        "Unmatched classifier row",
    )
    call = np.full(len(t), "Below 50", object)
    call[good] = a.type
    states = np.full(len(t), "Below 50", object)
    states[good] = a.state
    c = c.assign(profile=call[rows], state=states[rows])
    ref = loadtab("native_" + side).set_index("gene").loc[genes]
    require(
        np.array_equal(x.sum(axis=0).A1, ref.assigned)
        and np.array_equal(x[(c.region & c.group.eq("tumor")).to_numpy()].sum(axis=0).A1, ref.tumor),
        "Full panel does not match the independently stored counts",
    )
    print(name, "matched", x.shape, int(x.sum()), "assigned Q20 transcripts", flush=True)
    return c, x[:, exact_order(panel, genes)].tocsr(), ref.loc[panel]


def masks(c):
    """Explicit scope of each numerator and denominator. All masks include zero-count cells if eligible."""
    roi, main, eligible = (a.to_numpy(dtype=bool) for a in (c.region, c.main, c.depth >= MIN_TX))
    gate = c.group.eq("tumor").to_numpy() & roi
    fit = c.profile.eq("Tumor").to_numpy()
    require(not np.any(roi & ~main) and not np.any(fit & ~eligible), "Unexpected label support")
    m = {
        "assigned": np.ones(len(c), bool),
        "eligible": eligible,
        "region": roi,
        "region50": roi & eligible,
        "outside": ~roi,
        "outside_supported": main & ~roi,
        "profile": fit,
        "profile_region": fit & roi,
        "gate": gate,
        "gate50": gate & eligible,
        "intersection": fit & gate,
        "profile_only": fit & ~gate,
        "gate_only": gate & ~fit,
        "profile_only_region": fit & roi & ~gate,
        "gate_only50": gate & eligible & ~fit,
        "union": fit | gate,
        "far_intersection": fit & gate & (c.wall_um.to_numpy() > 50),
    }
    for g, label in (("stromal", "Fibroblast"), ("endothelial", "Endothelial"), ("myeloid", "Myeloid")):
        p, q = c.profile.eq(label).to_numpy(), c.group.eq(g).to_numpy()
        m.update(
            {
                g + "_profile": p,
                g + "_profile_region": p & roi,
                g + "_profile_outside": p & ~roi,
                g + "_gate": q & roi,
                g + "_both": p & q & roi,
                g + "_both_outside": p & q & ~roi,
            }
        )
    return m


def summary(side, c, x, panel, ref, inputs):
    m = masks(c)
    j = pd.Index(panel).get_indexer(TARGETS)
    require(j.min() >= 0, "Absent target")
    signal = x[:, j].toarray().astype(np.int64)
    d = c.depth.to_numpy(dtype=np.int64)
    rows = []
    totals = ref["all"].to_numpy()
    unassigned = totals - ref.assigned.to_numpy()
    require(
        np.all(unassigned >= 0) and int(totals.sum()) == inputs["counts"]["tx_total"],
        "Unassigned count reconciliation",
    )
    for field, counts in [("all_q20", totals), ("unassigned", unassigned)]:
        for gene, n in zip(TARGETS, counts[j], strict=True):
            rows.append(
                {
                    "side": side,
                    "scope": field,
                    "gene": gene,
                    "cells": None,
                    "molecules": int(n),
                    "denominator": int(counts.sum()),
                    "detected": None,
                }
            )
    for field, use in m.items():
        val = signal[use]
        for gene, n, positive in zip(TARGETS, val.sum(0), (val > 0).sum(0), strict=True):
            rows.append(
                {
                    "side": side,
                    "scope": field,
                    "gene": gene,
                    "cells": int(use.sum()),
                    "molecules": int(n),
                    "denominator": int(d[use].sum()),
                    "detected": int(positive),
                }
            )
    rates = pd.DataFrame(rows)
    rates["cpm"] = 1e6 * rates.molecules / rates.denominator.where(rates.denominator > 0)
    rates["per10k"] = rates.cpm / 100
    # Partition every single cell once. Outside means all centroids outside the fixed region,
    # which includes cells outside the prior supported tissue boundary.
    cross = pd.DataFrame(
        dict(
            side=side,
            area=np.where(c.region, "region", np.where(c.main, "other_supported", "unsupported")),
            marker=c.group,
            profile=c.profile,
            denominator=d,
            cells=1,
            **dict(zip(TARGETS, signal.T, strict=True)),
        )
    )
    cross = cross.groupby(["side", "area", "marker", "profile"], observed=True, as_index=False).sum()
    require(
        cross.cells.sum() == len(c)
        and cross.denominator.sum() == d.sum()
        and np.array_equal(cross[list(TARGETS)].sum(), signal.sum(0)),
        "Label partition counts",
    )
    return rates, cross, m, signal


def agreement(side, c):
    rows = []
    for scope, use in (("whole", np.ones(len(c), bool)), ("region", c.region.to_numpy())):
        for a, b in (
            ("tumor", "Tumor"),
            ("stromal", "Fibroblast"),
            ("endothelial", "Endothelial"),
            ("myeloid", "Myeloid"),
        ):
            for eligible in (0, MIN_TX):
                keep = use & (c.depth.to_numpy() >= eligible)
                mark = (c.group.eq(a).to_numpy() & c.region.to_numpy()) & keep
                fit = c.profile.eq(b).to_numpy() & keep
                joint = int((mark & fit).sum())
                union = int((mark | fit).sum())
                rows.append(
                    {
                        "side": side,
                        "scope": scope,
                        "min_tx": eligible,
                        "marker": a,
                        "profile": b,
                        "cells": int(keep.sum()),
                        "n_marker": int(mark.sum()),
                        "n_profile": int(fit.sum()),
                        "intersection": joint,
                        "union": union,
                        "jaccard": joint / union if union else None,
                    }
                )
    return pd.DataFrame(rows)


def programs(side, x, panel, mods, select):
    """Exact unrounded transcript fractions. The 15-section contrast screen adds 0.5 per group."""
    names = {k: pd.Index(panel).get_indexer(MODULES[k]) for k in MODULE_KEYS}
    names.update({k: mods[k] for k in SCREENS})
    manual = names["mTORC1 / S6 output"]
    overlap = np.isin(panel[manual], STATES["Tumor"]["Hypoxic / glycolytic"].split())
    names["mTOR list, hypoxic state overlap"] = manual[overlap]
    names["mTOR list, remainder"] = manual[~overlap]
    for k in panel[manual]:
        names[k] = np.flatnonzero(panel == k)
    rows = []
    require(
        all(len(ix) and ix.min() >= 0 and len(np.unique(ix)) == len(ix) for ix in names.values()),
        "Changed gene set coverage",
    )
    for key in ("profile", "gate", "profile_region", "gate50", "intersection", "far_intersection"):
        sums = x[select[key]].sum(axis=0).A1.astype(np.int64)
        for name, ix in names.items():
            n = int(sums[ix].sum())
            rows.append(
                {
                    "side": side,
                    "scope": key,
                    "program": name,
                    "genes": len(ix),
                    "molecules": n,
                    "denominator": int(sums.sum()),
                    "cpm": n * 1e6 / sums.sum(),
                }
            )
    return pd.DataFrame(rows)


def spatial_draws(c, signal, select, side):
    """Bootstrap occupied blocks separately for each section and scope."""
    out = {}
    grid = blocks(c)
    for i, scope in enumerate(
        (
            "assigned",
            "eligible",
            "region",
            "region50",
            "profile",
            "profile_region",
            "gate",
            "gate50",
            "intersection",
            "far_intersection",
            "stromal_profile",
            "stromal_profile_region",
            "stromal_gate",
            "stromal_both",
            "endothelial_profile",
            "endothelial_gate",
        )
    ):
        use = select[scope]
        ids, v = group_reduce(grid[use], np.column_stack((c.depth.to_numpy(), signal))[use])
        n = len(ids)
        require(n >= 5, f"Too few blocks for {scope}")
        rng = np.random.default_rng([SEED, ord(side), i])
        q = (
            np.vstack(
                [np.ones(n), np.ones(n) - np.eye(n), rng.multinomial(n, np.full(n, 1 / n), size=5000)]
            )
            @ v
        )
        rate = np.divide(
            1e6 * q[:, 1:], q[:, [0]], where=q[:, [0]] > 0, out=np.full_like(q[:, 1:], np.nan)
        )
        out[scope] = (n, rate[0], rate[1 : n + 1], rate[1 + n :])
    return out


def intervals(results):
    out = []
    for scope, (ns, s, so, sd) in results["S"].items():
        nr, r, ro, rd = results["R"][scope]
        for i, gene in enumerate(TARGETS):
            if s[i] <= 0:
                continue
            valid = (sd[:, i] > 0) & np.isfinite(rd[:, i])
            if not valid.any():
                continue
            ratios = rd[valid, i] / sd[valid, i]
            lo, hi = np.quantile(ratios, [0.025, 0.975])
            # Omit one occupied square at a time in just one of the two sections.
            omit = np.concatenate([r[i] / so[so[:, i] > 0, i], ro[:, i] / s[i]])
            out.append(
                {
                    "scope": scope,
                    "gene": gene,
                    "blocks_s": ns,
                    "blocks_r": nr,
                    "cpm_s": s[i],
                    "cpm_r": r[i],
                    "fold": r[i] / s[i],
                    "low": lo,
                    "high": hi,
                    "draws": len(sd),
                    "finite": int(valid.sum()),
                    "omit_low": np.nanmin(omit),
                    "omit_high": np.nanmax(omit),
                    "omit_finite": int(np.isfinite(omit).sum()),
                }
            )
    return pd.DataFrame(out)


def scales(side, c, x, panel, mods, select):
    """Hold genes, cell support and scale separately. Same-cell effect and split-field rank are different units."""
    sets = {
        "glycolysis_hypoxia": pd.Index(panel).get_indexer(MODULES["glycolysis_hypoxia"]),
        "Hallmark: Hypoxia": mods["Hallmark: Hypoxia"],
    }
    sets["Hallmark excluding eight-gene set"] = np.setdiff1d(
        sets["Hallmark: Hypoxia"], sets["glycolysis_hypoxia"]
    )
    target = x[:, list(panel).index("Rhoj")].toarray().ravel().astype(int)
    vals = np.column_stack([x[:, ix].sum(axis=1).A1 for ix in sets.values()])
    raw = np.column_stack([np.ones(len(c), int), c.depth.to_numpy(), target, vals])
    rng = np.random.default_rng(SEED + 2 * ord(side))
    size = int(select["gate"].sum())
    rng.integers(2, size=size)
    tag = np.full(len(c), -1)
    tag[select["gate"]] = rng.integers(2, size=size)
    tag[tag < 0] = rng.integers(2, size=int((tag < 0).sum()))
    grid = blocks(c, 200)
    rows = []
    for scope in ("gate", "profile", "intersection"):
        use = select[scope]
        b, m = group_reduce(grid[use], np.hstack([raw[use] * (tag[use, None] == k) for k in (0, 1)]))
        m = m.reshape(len(b), 2, -1)
        ok = (m[:, :, 0].min(1) >= 10) & (m[:, :, 1].min(1) > 0)
        b, m = b[ok], m[ok]
        require(len(m) >= 12, "Insufficient spatial fields")
        v = m[:, :, 2:] / m[:, :, [1]]
        parent = (b // 1000 // 4) * 1000 + b % 1000 // 4
        ids, idx = np.unique(parent, return_inverse=True)
        n = len(ids)
        gen = np.random.default_rng(SEED + 211 * ord(side))
        weights = np.vstack([np.ones(n), gen.multinomial(n, np.full(n, 1 / n), size=5000)])[:, idx]
        # Match the 15-section within-cell screen. Omit the tested gene in both depth and exposure.
        depth = c.depth.to_numpy() - target
        bins = np.searchsorted([50, 100, 200, 400, 800], depth, side="right")
        pairs = []
        for code in range(1, 6):
            groups = [use & (bins == code) & ((target > 0) == k) for k in [False, True]]
            exp = np.array([depth[k].sum() for k in groups])
            if exp.min() <= 20000:
                continue
            counts = np.vstack([vals[k].sum(0) for k in groups])
            pairs.append(
                (
                    np.log2(((counts[1] + 0.5) / exp[1]) / ((counts[0] + 0.5) / exp[0])),
                    exp.min(),
                    [int(k.sum()) for k in groups],
                )
            )
        require(len(pairs) > 0, "Missing eligible depth bins")
        eff = np.average([p[0] for p in pairs], axis=0, weights=[p[1] for p in pairs])
        neg, pos = np.sum([p[2] for p in pairs], axis=0)
        for j, (program, ix) in enumerate(sets.items(), 1):
            corr = (
                resample_corr(v[:, 0, 0], v[:, 1, j], weights)
                + resample_corr(v[:, 0, j], v[:, 1, 0], weights)
            ) / 2
            low, high = np.quantile(corr[1:], [0.025, 0.975])
            rows.append(
                {
                    "side": side,
                    "scope": scope,
                    "program": program,
                    "genes": len(ix),
                    "cells_negative": neg,
                    "cells_positive": pos,
                    "bins": len(pairs),
                    "cell_log2": eff[j - 1],
                    "fields": len(b),
                    "field_cells": int(m[:, :, 0].sum()),
                    "blocks": n,
                    "split_rho": corr[0],
                    "low": low,
                    "high": high,
                }
            )
    return pd.DataFrame(rows)


def map_data(audit):
    maps = []
    for name in SAMPLES:
        m = pd.read_parquet(CACHE / f"{name}.bins.parquet")[["bx", "by", "total", "Cdc42", "Rhoj"]]
        require(
            not m.duplicated(["bx", "by"]).any()
            and (m.total > 0).all()
            and (m >= 0).all().all()
            and np.array_equal(m, m.astype(int)),
            "Tile counts or positions",
        )
        for key in ("total", *GENES):
            require(m[key].sum() == audit["sections"][name]["counts"]["tx_" + key], "Map denominator")
        maps.append(m.assign(region=name, bx=m.bx - m.bx.min(), by=m.by - m.by.min()))
    bg = pd.read_parquet(CACHE / "typed_B16.parquet")
    bg = bg.groupby(["region", "type"], as_index=False).agg(
        cells=("total", "size"), assigned=("total", "sum"), genomic=("genomic", "sum")
    )
    return pd.concat(maps, ignore_index=True), bg


def verify_detection():
    """Independently recalculate every det50 value using integer combination counts."""
    sections = table("sections").set_index("region", verify_integrity=True)
    groups = table("lineages").set_index(["region", "type", "gene"], verify_integrity=True)

    @cache
    def probability(n, k):
        require(n >= MIN_TX and 0 <= k <= n, "Invalid fixed-depth counts")
        denom = comb(n, MIN_TX)
        return (denom - comb(n - k, MIN_TX)) / denom

    def check(observed, expected):
        # Six significant figures are stored in the atlas tables. Require exact zeros.
        require(
            0 <= observed <= 1 and isclose(observed, expected, rel_tol=5.1e-6),
            "Fixed-depth detection rate",
        )

    keys = set()
    zero = 0
    for model in sorted({sample[1] for sample in SAMPLES.values()}):
        cells = pd.read_parquet(
            CACHE / f"typed_{model}.parquet", columns=["region", "type", "total", *GENES]
        )
        expected = {name for name, sample in SAMPLES.items() if sample[1] == model}
        require(set(cells.region) == expected, "Missing section in fixed-depth counts")
        for name, t in cells.groupby("region", observed=True):
            require(len(t) == sections.at[name, "cells50"], "Fixed-depth cell count")
            for gene in GENES:
                values = np.fromiter(map(probability, t.total, t[gene]), dtype=float, count=len(t))
                check(sections.at[name, gene + "_det50"], values.mean())
                for kind, ix in t.groupby("type", observed=True).indices.items():
                    key = (name, kind, gene)
                    keys.add(key)
                    require(
                        len(ix) == groups.at[key, "cells"]
                        and t[gene].iloc[ix].sum() == groups.at[key, "n"],
                        "Fixed-depth lineage totals",
                    )
                    check(groups.at[key, "det50"], values[ix].mean())
                    zero += int(groups.at[key, "n"] == 0)
    require(keys == set(groups.index) and set(sections.index) == set(SAMPLES), "Detection coverage")
    return {
        "draw_size": MIN_TX,
        "section_rates": len(sections) * len(GENES),
        "lineage_rates": len(keys),
        "zero_lineage_rates": zero,
    }


def verify_results(inputs, data):
    ref = loadtab("spatial_groups").query("mode=='Q20'").set_index(["side", "group", "gene"])
    legacy = loadtab("regional_estimates").set_index(["side", "anchor"])
    typed = table("lineages").set_index(["region", "type", "gene"])
    a = data["scopes"].set_index(["side", "scope", "gene"])
    p = data["programs"].set_index(["side", "scope", "program"])
    z = data["scale_check"].set_index(["side", "scope", "program"])
    e = table("extraction").set_index("region")
    v = table("recount").set_index("region")
    for key in ("total", *GENES):
        require(
            np.array_equal(e.loc[list(SAMPLES), "cell_" + key], v.loc[list(SAMPLES), key]),
            "Vendor count mismatch",
        )
    for name, side in SIDES.items():
        for src, dest in (
            ("assigned", "entire"),
            ("region", "all"),
            ("gate", "tumor"),
            ("stromal_gate", "stromal"),
            ("endothelial_gate", "endothelial"),
            ("myeloid_gate", "myeloid"),
        ):
            for gene in TARGETS:
                q, row = a.loc[side, src, gene], ref.loc[side, dest, gene]
                require(
                    (q.cells, q.denominator, q.molecules, q.detected)
                    == (row.cells, row.denominator, row["count"], row.positive)
                    and np.isclose(q.per10k, row.rate),
                    f"Prior gate disagree {src} {gene}",
                )
        for src, dest in (
            ("profile", "Tumor"),
            ("stromal_profile", "Fibroblast"),
            ("endothelial_profile", "Endothelial"),
            ("myeloid_profile", "Myeloid"),
        ):
            for gene in GENES:
                q, row = a.loc[side, src, gene], typed.loc[name, dest, gene]
                require(
                    (q.cells, q.denominator, q.molecules) == (row.cells, row.exposure, row.n),
                    "Profile call or denominator mismatch",
                )
        for k in MODULE_KEYS:
            require(
                p.loc[side, "gate", k].molecules == ref.loc[side, "tumor", k]["count"],
                "Panel program disagreement",
            )
        for gene in GENES:
            require(
                a.loc[side, "all_q20", gene].molecules
                == inputs["sections"][name]["counts"]["tx_" + gene],
                "Total section target mismatch",
            )
        l = legacy.loc[side, "Rhoj"]
        fresh = z.loc[side, "gate", "glycolysis_hypoxia"]
        require(
            fresh.fields == l.fields
            and np.allclose(fresh[["split_rho", "low", "high"]], l[["rho", "low", "high"]]),
            "Disjoint-field replay",
        )
        ass = table("module_association")
        s = ass[
            (ass.region == name)
            & (ass.type == "Tumor")
            & (ass.module == "Hallmark: Hypoxia")
            & (ass.variant == "all cells")
            & (ass.gene == "Rhoj")
        ].iloc[0]
        require(
            np.isclose(z.loc[side, "profile", "Hallmark: Hypoxia"].cell_log2, s.log2fc, atol=1e-10),
            "Within-cell replay",
        )
    for row in table("module_contrasts").itertuples():
        if (
            row.contrast == COMPARE
            and row.type == "Tumor"
            and row.variant == "all cells"
            and row.module in SCREENS
        ):
            s, r = (p.loc[side, "profile", row.module] for side in "SR")
            require(
                s.molecules == row.n_ref
                and r.molecules == row.n_test
                and np.isclose(
                    np.log2((r.molecules + 0.5) * s.denominator / ((s.molecules + 0.5) * r.denominator)),
                    row.log2fc,
                ),
                "Program ratio mismatch",
            )
    for label in ("module_contrasts", "module_association"):
        h = table(label)
        require(
            np.allclose(h.p_empirical, (1 + h.extreme) / (1 + h.draws), rtol=1e-10, atol=1e-12)
            and (h.draws == 400).all(),
            "Reference tail calculation",
        )
        for key in ("", "_empirical"):
            adj = h["padj" + key]
            require(
                adj.between(0, 1).all()
                and np.allclose(adj, false_discovery_control(h["p" + key].to_numpy()), atol=1e-10),
                "Adjusted reference tails",
            )
    for label, scope in (
        (table("state_decomposition"), "profile"),
        (data["shared_states"], "intersection"),
    ):
        for gene, group in label.groupby("gene"):
            for side in "SR":
                r = a.loc[side, scope, gene]
                require(
                    all(
                        group[k + "_" + side.lower()].sum() == r[v]
                        for k, v in (("cells", "cells"), ("exposure", "denominator"), ("n", "molecules"))
                    ),
                    "State mass balance",
                )
            require(
                np.isclose(
                    group.composition.sum() + group.within.sum(),
                    a.loc["R", scope, gene].cpm - a.loc["S", scope, gene].cpm,
                ),
                "State rate mismatch",
            )


def main():
    audit = readj(OUT / "inputs.json")
    signature = readj(DEST / "verify.json")
    require(
        audit["status"] == signature["status"] == "verified"
        and set(audit["sections"]) == set(SAMPLES)
        and sha(OUT / "extraction.tsv") == audit["extraction_sha256"]
        and all(sha(HERE / name) == digest for name, digest in audit["code_sha256"].items()),
        "Unverified input",
    )
    for stage in ("spatial", "regional", "skin", "skin_intake", "nearness"):
        p = before(stage, cache=stage == "skin_intake")
        require(sha(p) == signature["files"][p.relative_to(ROOT).as_posix()], f"Unverified {stage}")
    panel = np.load(CACHE / "genes.npy")
    mods = checked_modules(panel)
    typed = pd.read_parquet(CACHE / "typed_YUMMER.parquet")
    states = pd.read_parquet(CACHE / "states_YUMMER.parquet")
    require(
        typed.reset_index(drop=True).equals(states[typed.columns].reset_index(drop=True)),
        "Different state and parent cells",
    )
    partial, draws, common_states = [], {}, []
    for name, side in SIDES.items():
        a = verify_sources(name, side, audit, signature)
        c, x, ref = align(name, side, panel, states, a)
        rates, cross, select, signal = summary(side, c, x, panel, ref, a)
        partial.append(
            {
                "scopes": rates,
                "cross_labels": cross,
                "agreement": agreement(side, c),
                "landmarks": distance_check(side, c, select, signal),
                "programs": programs(side, x, panel, mods, select),
                "scale_check": scales(side, c, x, panel, mods, select),
            }
        )
        draws[side] = spatial_draws(c, signal, select, side)
        joint = select["intersection"]
        common_states.append(
            pd.DataFrame(
                {
                    "region": name,
                    "type": "Tumor",
                    "total": c.depth.to_numpy()[joint],
                    "state": c.state.to_numpy()[joint],
                    "Rhoj": signal[joint, 0],
                    "Cdc42": signal[joint, 1],
                }
            )
        )
    data = {k: pd.concat([d[k] for d in partial], ignore_index=True) for k in partial[0]}
    data["block_sensitivity"] = intervals(draws)
    data["skin_labels"], data["skin_reference"] = skin(panel, table("sections"))
    data["shared_states"] = state_decomposition(pd.concat(common_states, ignore_index=True))
    data["map_bins"], data["background"] = map_data(audit)
    require(set(data) == set(OUTPUTS), "Incomplete set")
    verify_results(audit, data)
    detection = verify_detection()
    print("Verified fixed-depth detection", detection, flush=True)
    for name, frame in data.items():
        frame.to_csv(OUT / f"{name}.tsv", sep="\t", index=False, float_format="%.12g")
    paths = (
        [HERE / name for name in CODE]
        + [OUT / "inputs.json"]
        + [OUT / f"{k}.tsv" for k in (*UPSTREAM, *OUTPUTS)]
    )
    record = {
        "status": "verified",
        "schema": 1,
        "prior_sha256": sha(DEST / "verify.json"),
        "files": {p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
        "paired_sections": 2,
        "genes": len(panel),
        "detection": detection,
        "aligned_cells": sum(audit["sections"][k]["cells"] for k in SIDES),
        "overlap_cycle": len(np.intersect1d(mods[SCREENS[-3]], mods[SCREENS[-2]])),
        "bootstrap": {
            "draws": 5000,
            "width_um": 800,
            "seed": SEED,
            "unit": "occupied square within one section",
        },
        "rows": {name: len(frame) for name, frame in data.items()},
    }
    (OUT / "verify.json").write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print("Verified comparison", record["rows"], flush=True)


if __name__ == "__main__":
    main()
