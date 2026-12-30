"""Separate the effects of landmark choice and tissue sampling from RNA denominators."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

from arborst.common import require
from yummer.gtpase.base import SEED, WORK, get_spatial, loadtab
from yummer.gtpase.nearness import design, match
from yummer.gtpase.spatial import blocks, group_reduce

if __package__:
    from .common import CACHE, GENES
else:
    from common import CACHE, GENES


def skin(panel, sections):
    """Keep assays and sections separate, using only common genes in a second denominator.

    Counts in Rhoq rows are available for the atlas only. They have no shared-panel rate.
    """
    features = loadtab("skin_features")
    mask = features.common & features.on_xenium
    genes = features.loc[mask, "gene"]
    ix = pd.Index(panel).get_indexer(genes)
    require(
        len(ix) == 3621 and ix.min() >= 0 and set(GENES).issubset(genes) and "Rhoq" not in panel,
        "Changed intersection of measured RNA",
    )
    # Leave two abundant collagen genes out of the denominator as a post hoc check.
    collagen = ["Col1a1", "Col1a2"]
    ci = pd.Index(panel).get_indexer(collagen)
    require(set(collagen).issubset(genes), "Collagen coverage")
    groups = loadtab("skin_groups")
    with np.load(WORK / "skin_bulk.npz") as z:
        require(
            np.array_equal(z["genes"], features.gene)
            and np.array_equal(z["shared"], mask)
            and np.array_equal(groups["shared"], z["counts"][:, mask].sum(axis=1)),
            "Atlas bulk order",
        )
        bulk = z["counts"][:, features.common].astype(np.int64)
    require(np.array_equal(bulk.sum(1), groups.common), "Atlas count alignment")
    subset = pd.Index(features.gene[features.common])
    membership = subset.isin(genes)
    col_ix = subset.get_indexer(collagen)
    atlas = loadtab("skin_expression")
    a = atlas[
        (atlas.unit == "library")
        & (atlas.level == "lineage")
        & atlas.lineage.isin(["Fibroblast", "Epidermal"])
        & atlas.gene.isin([*GENES, "Rhoq"])
    ]
    qc = loadtab("skin_qc")
    require(qc.sub_sample.nunique() == len(qc) == 16 and qc.cells.sum() == 107778, "Changed atlas units")
    lib = a.set_index(["library", "gene", "lineage"], verify_integrity=True)
    pairs = []
    sums = {}
    for q in qc.itertuples():
        for f, lab in (("fib", "Fibroblast"), ("epi", "Epidermal")):
            sums[q.sub_sample, f] = bulk[
                (groups.sub_sample == q.sub_sample) & (groups.lineage == lab)
            ].sum(0)
        for g in (*GENES, "Rhoq"):
            entry = {
                "assay": "atlas",
                "batch": q.study,
                "sample": q.sample,
                "unit": q.sub_sample,
                "gene": g,
            }
            for f, lab in (("fib", "Fibroblast"), ("epi", "Epidermal")):
                vec = sums[q.sub_sample, f]
                entry[f + "_collagen"] = int(vec[col_ix].sum())
                if (q.sub_sample, g, lab) in lib.index:
                    row = lib.loc[(q.sub_sample, g, lab)]
                    require(
                        row["sample"] == q.sample
                        and vec[subset.get_loc(g)] == row["count"]
                        and vec[membership].sum() == row.shared
                        and np.isclose(row["count"] * 1e6 / row.common, row.cpm),
                        "Atlas count mismatch",
                    )
                    entry.update(
                        {
                            f + "_cells": row.cells,
                            f + "_n": row["count"],
                            f + "_total": row.common,
                            f + "_shared": row.shared,
                        }
                    )
                else:
                    entry.update({f + "_" + k: 0 for k in ("cells", "n", "total", "shared")})
            pairs.append(entry)
    typed = pd.read_parquet(CACHE / "typed_Skin.parquet")
    for q in sections.loc[sections.group.eq("Skin")].itertuples():
        t = typed[typed.region == q.region]
        x = sparse.load_npz(CACHE / f"{q.region}.npz")[t.row.to_numpy()]
        require(np.array_equal(x.sum(1).A1, t.total), "Skin cell alignment")
        for g in GENES:
            require(
                np.array_equal(x[:, list(panel).index(g)].toarray().ravel(), t[g]), "Skin target counts"
            )
            entry = {"assay": "Xenium", "batch": q.tier, "sample": q.label, "unit": q.region, "gene": g}
            for f, lab in (("fib", "Fibroblast"), ("epi", "Epidermis")):
                j = t.type.eq(lab).to_numpy()
                entry.update(
                    {
                        f + "_cells": int(j.sum()),
                        f + "_n": int(t.loc[j, g].sum()),
                        f + "_total": int(t.loc[j, "total"].sum()),
                        f + "_shared": int(x[j][:, ix].sum(dtype=np.int64)),
                        f + "_collagen": int(x[j][:, ci].sum(dtype=np.int64)),
                    }
                )
            pairs.append(entry)
    data = pd.DataFrame(pairs)
    data["eligible"] = (
        (data[["fib_cells", "epi_cells"]].min(axis=1) >= 40)
        & (data[["fib_shared", "epi_shared"]].min(axis=1) >= 5000)
        & (data.batch != "C")
    )
    for f in ("fib", "epi"):
        data[f + "_without_pair"] = data[f + "_shared"] - data[f + "_collagen"]
        for key, suffix in (
            ("total", "cpm"),
            ("shared", "shared_cpm"),
            ("without_pair", "without_pair_cpm"),
        ):
            ok = data[f + "_" + key] > 0
            if key != "total":
                ok &= data.gene != "Rhoq"
            data[f + "_" + suffix] = 1e6 * data[f + "_n"] / data[f + "_" + key].where(ok)
    # Keep target counts and library membership fixed. These draws vary denominator
    # membership only and cannot reproduce probe chemistry or spatial sampling.
    units = list(data.loc[data.eligible & data.assay.eq("atlas") & data.gene.eq("Cdc42"), "unit"])
    arrays = np.stack([sums[u, k] for u in units for k in ("fib", "epi")])
    labels = data[data.eligible & data.assay.eq("atlas")].set_index(["unit", "gene"])
    random = reference_panels(bulk.sum(0), membership, subset.isin(GENES), 1000)
    totals = (random @ arrays.T).reshape((random.shape[0], len(units), 2))
    require(np.all(totals > 0), "Empty denominator")
    ref = []
    for g in GENES:
        counts = np.stack([labels.loc[(u, g), ["fib_n", "epi_n"]].to_numpy(dtype=float) for u in units])
        prop = counts[None, :, :] / totals
        higher = (prop[:, :, 0] > prop[:, :, 1]).sum(axis=1)
        for k, count in enumerate(np.bincount(higher, minlength=len(units) + 1)):
            ref.append({"gene": g, "eligible": len(units), "higher": k, "panels": int(count)})
    return data, pd.DataFrame(ref)


def reference_panels(abundance, observed, fixed, draws):
    """Sample distinct genes by pooled atlas abundance decile, always holding both targets."""
    require(
        observed.dtype == fixed.dtype == bool and not (fixed & ~observed).any() and fixed.sum() == 2,
        "Focal genes must be in the overlap",
    )
    decile = pd.qcut(pd.Series(abundance).rank(method="first"), 10, labels=False).to_numpy()
    rng = np.random.default_rng([SEED, 3621])
    panel = np.tile(fixed, (draws, 1))
    for i in range(10):
        pool = np.flatnonzero((decile == i) & ~fixed)
        n = observed[pool].sum()
        for row in panel:
            row[rng.choice(pool, size=n, replace=False)] = True
        require((panel[:, pool].sum(1) == n).all(), "Incorrect panel decile size")
    return panel


def distance_check(side, c, select, signal):
    """Swap the landmark on the same tumor calls, with fixed bands, strata and exposure.

    Compare all tumor-like cells and their label intersection. Never identify a vessel
    from an RNA-defined centroid, and keep distances relative to each landmark separate.
    """
    _, g, z = get_spatial(side)
    main, fields, _ = design(c, g, z)
    require(np.array_equal(main, select["gate"]), "Prior gate support")
    xy = c[["x_um", "y_um"]].to_numpy()
    landmarks = {"wall": c.wall_um.to_numpy(), "multicell_wall": c.multi_um.to_numpy()}
    for name, sel in (
        ("marker_center", c.main & c.group.eq("endothelial")),
        ("profile_center", c.profile.eq("Endothelial")),
    ):
        landmarks[name] = cKDTree(xy[sel.to_numpy()]).query(xy)[0]
    clear = ~(c.source | c.ambiguous | c.has_endothelial).to_numpy()
    data = np.column_stack([c.depth, signal[:, :2]])
    ledger = loadtab("near_sections").set_index(["side", "rule", "gene"])
    rows = []
    rng = np.random.default_rng([SEED, ord(side), 800])
    for cohort, use in (
        ("gate", main),
        ("gate_clear", main & clear),
        ("intersection", select["intersection"]),
        ("intersection_clear", select["intersection"] & clear),
    ):
        for name, d in landmarks.items():
            near = use & (d <= 25)
            far = use & (d > 50) & (d <= 100)
            idx, w, n = match(near, far, fields, "local depth area")
            status = near[idx]
            # The weights remain fixed for spatial resampling within one section.
            agg = np.hstack([data[idx] * (w * (status == k))[:, None] for k in [True, False]])
            ids, counts = group_reduce(blocks(c)[idx], agg)
            size = len(ids)
            draws = np.vstack([np.ones(size), rng.multinomial(size, np.full(size, 1 / size), size=5000)])
            totals = (draws @ counts).reshape(len(draws), 2, -1)
            rates = 1e6 * totals[:, :, 1:] / totals[:, :, [0]]
            require(np.isfinite(rates).all(), "Invalid matched distance comparison")
            for j, gene in enumerate(["Rhoj", "Cdc42"]):
                f = rates[:, 0, j] / rates[:, 1, j]
                require(np.isfinite(f).all() and (f > 0).all(), "Empty distance bin")
                low, high = np.quantile(f[1:], [0.025, 0.975])
                row = {
                    "side": side,
                    "cohort": cohort,
                    "landmark": name,
                    "gene": gene,
                    "near_candidates": int(near.sum()),
                    "far_candidates": int(far.sum()),
                    "near_used": int(status.sum()),
                    "far_used": int((~status).sum()),
                    "strata": n,
                    "blocks": size,
                    "near_cpm": rates[0, 0, j],
                    "far_cpm": rates[0, 1, j],
                    "fold": f[0],
                    "low": low,
                    "high": high,
                }
                old = {
                    ("gate", "wall"): "main",
                    ("gate", "multicell_wall"): "multi",
                    ("gate_clear", "marker_center"): "ec",
                }.get((cohort, name))
                if old:
                    known = ledger.loc[side, old, gene]
                    require(
                        np.allclose(
                            [row["near_cpm"], row["far_cpm"], row["near_used"], row["far_used"]],
                            [known.near * 100, known.far * 100, known.near_used, known.far_used],
                        ),
                        "Landmark replay",
                    )
                rows.append(row)
    return pd.DataFrame(rows)
