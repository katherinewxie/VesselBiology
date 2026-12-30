"""Cell-source attribution, equal-depth detection and library-level wound comparisons."""

import functools
import operator
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

from arborst.common import require

from .base import (
    COMPARISONS,
    FAMILIES,
    SAMPLES_SKIN,
    TARGETS,
    WORK,
    before,
    bh,
    div,
    finish,
    get_skin,
    loadtab,
    tab,
)

DEPTH = 500


def rarefied(lib, y, depth=DEPTH):
    """Mean probability of one or more target molecules without replacement."""
    lib, y = np.broadcast_arrays(np.asarray(lib, dtype="i8"), np.asarray(y, dtype="i8"))
    require(((y >= 0) & (y <= lib)).all(), "Inconsistent counts")
    can = lib >= depth
    idx = can & (lib - y >= depth) & (y > 0)
    result = np.full(lib.shape, np.nan)
    result[can] = 1
    result[can & (y == 0)] = 0
    n = lib[idx]
    k = y[idx]
    result[idx] = -np.expm1(
        gammaln(n - k + 1) - gammaln(n - k - depth + 1) + gammaln(n - depth + 1) - gammaln(n + 1)
    )
    return result


def summarize(c, genes, z):
    take = np.flatnonzero(z["common"])
    g = genes[take]
    y = z["counts"][:, take].astype("i8")
    den = c.common.to_numpy()
    rare = rarefied(den[:, None], y[:, :3])
    out = []
    for by in [
        ["sample"],
        ["sub_sample"],
        ["sample", "lineage"],
        ["sub_sample", "lineage"],
        ["sample", "leiden_sub"],
        ["lineage"],
        ["leiden_sub"],
    ]:
        for ix in c.groupby(by, observed=True, sort=False).indices.values():
            b = c.iloc[ix]
            level = "subtype" if "leiden_sub" in by else "lineage" if "lineage" in by else "all"
            broad = b.lineage.iloc[0] if level != "all" else "all"
            subtype = b.leiden_sub.iloc[0] if level == "subtype" else "all"
            unit = "library" if "sub_sample" in by else "sample" if "sample" in by else "atlas"
            v = {
                "level": level,
                "unit": unit,
                "sample": b["sample"].iloc[0] if unit != "atlas" else "all",
                "library": b.sub_sample.iloc[0] if unit == "library" else "all",
                "lineage": broad,
                "subtype": subtype,
                "cells": len(ix),
                "libraries": b.sub_sample.nunique(),
                "common": den[ix].sum(),
                "total": b.total.sum(),
                "nonrp": b.nonrp.sum(),
                "shared": b.shared.sum(),
                "qc_cells": b.qc.sum(),
                "qc_common": b.common[b.qc].sum(),
                "cells_500": (den[ix] >= DEPTH).sum(),
                "median": np.median(den[ix]),
            }
            q = y[ix]
            count = q.sum(0)
            hits = (q > 0).sum(0)
            qc = q[b.qc.to_numpy()].sum(0)
            equal = (q / den[ix, None]).mean(0) * 1e6
            expected = div(np.nansum(rare[ix], axis=0), v["cells_500"], 100.0)
            for j, k in enumerate(g if (level != "subtype" and unit != "library") else g[:3]):
                out.append(
                    dict(
                        **v,
                        gene=k,
                        count=count[j],
                        detected=hits[j],
                        pct=100 * hits[j] / len(ix),
                        cpm=count[j] * 1e6 / v["common"],
                        per_all=count[j] * 1e6 / v["total"],
                        per_nonrp=count[j] * 1e6 / v["nonrp"],
                        per_shared=div(count[j], v["shared"], 1e6).item(),
                        equal_cell=equal[j],
                        qc_cpm=div(qc[j], v["qc_common"], 1e6).item(),
                        pct_500=expected[j] if j < 3 else None,
                    )
                )
    return pd.DataFrame(out)


def designs(n0, n1):
    """All allocations within one source. First n0 libraries are unwounded."""
    w = []
    for control in combinations(range(n0 + n1), n0):
        v = np.ones(n0 + n1) / n1
        v[list(control)] = -1 / n0
        w.append(v)
    return np.array(w)


def loo(v, n):
    a = np.asarray(v)
    return np.concatenate(
        [
            a[n:].mean(0)[None, :] - (a[:n].sum(0) - a[:n]) / (n - 1),
            (a[n:].sum(0) - a[n:]) / (len(a) - n - 1) - a[:n].mean(0),
        ]
    )


def randomization(values):
    """Rows in order UW H, SW H, UW P, SW P. Use an equal weight for each study."""
    a, b = values[:5], values[5:]
    u, v = designs(2, 3) @ a, designs(3, 3) @ b
    null = (u[:, None, :] + v[None, :, :]).reshape(200, values.shape[1]) / 2
    observed = null[0]
    p = (np.abs(null) >= np.abs(observed) - 1e-11).mean(0)
    limits = np.concatenate([(loo(a, 2) + v[0]) / 2, (loo(b, 3) + u[0]) / 2])
    return {
        "d4": u[0],
        "d7": v[0],
        "combined": observed,
        "p": p,
        "omit_low": limits.min(0),
        "omit_high": limits.max(0),
    }


def early(df):
    units = df[(df.unit == "library") & (df.level == "lineage")]
    genes = TARGETS
    full = []
    ordered = [s for pair in COMPARISONS[:2] for s in pair]
    require(ordered == ["UW P49", "SW PWD4", "UW P21", "SW PWD7"], "Group ordering")
    keys = [sorted(units.library[units["sample"].eq(s)].unique()) for s in ordered]
    require([len(k) for k in keys] == [2, 3, 3, 3], "Library rosters")
    for group in FAMILIES:
        t = units[units.lineage.eq(group)]

        def value(field, t=t):
            return (
                t.pivot(index="library", columns="gene", values=field)
                .reindex(index=functools.reduce(operator.iadd, keys, []), columns=genes)
                .to_numpy()
            )

        n = value("cells")
        if not (n >= 20).all():
            continue
        counts = value("count").sum(0)
        base = randomization(np.log2(value("cpm") + 1))
        extra = {}
        for key in ["qc_cpm", "per_all", "per_nonrp", "per_shared", "equal_cell", "pct_500"]:
            a = value(key)
            if np.isfinite(a).all():
                r = randomization(np.log2(a + 1) if key != "pct_500" else a)
                for k in ["d4", "d7", "combined"]:
                    extra[key + "_" + k] = r[k]
        for j, gene in enumerate(genes):
            if counts[j] < 10:
                continue
            full.append(
                dict(
                    lineage=group,
                    gene=gene,
                    counts=int(counts[j]),
                    min_cells=int(n[:, j].min()),
                    **{k: v[j] for k, v in (base | extra).items()},
                )
            )
    df = pd.DataFrame(full)
    if len(df):
        df["q"] = bh(df.p)
    return df


def standardize(rows, level, a, b):
    t = rows[(rows.unit == "sample") & (rows.level == level) & rows.gene.isin(TARGETS)]
    out = []
    for group in ["all"] if level == "lineage" else FAMILIES:
        r = t if group == "all" else t[t.lineage.eq(group)]
        for gene in TARGETS:
            data = r[r.gene.eq(gene)]
            parts = [data[data["sample"].eq(k)].set_index(level) for k in (a, b)]
            if any(v.empty for v in parts):
                continue
            keys = parts[0].index.intersection(parts[1].index)
            keys = [k for k in keys if min(p.loc[k, "cells"] for p in parts) >= 20]
            if not keys:
                continue
            s, e = [p.loc[keys] for p in parts]
            w = s.common * e.common / (s.common + e.common)
            w = w / w.sum()
            d = {
                "lineage": group,
                "gene": gene,
                "control": a,
                "case": b,
                "n_classes": len(w),
                "support": "|".join(keys),
                "largest_weight": w.max(),
            }
            for k, p, q in zip(("control", "case"), parts, [s, e], strict=True):
                d[k + "_raw"] = p["count"].sum() * 1e6 / p.common.sum()
                d[k + "_overlap"] = q["count"].sum() * 1e6 / q.common.sum()
                d[k + "_matched"] = (q.cpm * w).sum()
                d[k + "_coverage"] = q.common.sum() / p.common.sum()
                d[k + "_cells_kept"] = q.cells.sum()
            out.append(d)
    return out


def genome_screen():
    """All symbols with retained status. Preserve pooled and unit-specific sums offline."""
    k = loadtab("skin_groups")
    with np.load(WORK / "skin_bulk.npz") as z:
        genes = pd.Index(z["genes"])
        common = z["common"]
        shared = z["shared"]
        y = z["counts"].astype("i8")
        d = z["detected"].astype("i8")
        retained = z["retained"]
    require((y.sum(1) == k.total).all() and (y[:, common].sum(1) == k.common).all(), "Bulk counts")
    units = loadtab("skin_qc")
    library = []
    met = []
    pooled = []
    for sub, ds in k.groupby("sub_sample", sort=False):
        for group in ["all", *sorted(ds.lineage.unique())]:
            b = ds if group == "all" else ds[ds.lineage.eq(group)]
            library.append(y[b.index].sum(0))
            met.append(
                {
                    "library": sub,
                    "sample": b["sample"].iloc[0],
                    "lineage": group,
                    "total": b.total.sum(),
                    "common": b.common.sum(),
                    "cells": b.n.sum(),
                    "batch": b.batch.iloc[0],
                }
            )
    lib = np.array(library)
    meta = pd.DataFrame(met)
    for s in SAMPLES_SKIN:
        b = k[k["sample"] == s]
        cnt = y[b.index].sum(0)
        detected = d[b.index].sum(0)
        included = retained[int(b.batch.iloc[0])]
        require(
            (cnt[~included] == 0).all() and b.n.sum() == units.cells[units["sample"].eq(s)].sum(),
            "Unavailable symbols or cells",
        )
        pooled.append(
            pd.DataFrame(
                {
                    "sample": s,
                    "gene": genes,
                    "count": np.where(included, cnt, np.nan),
                    "detected": np.where(included, detected, np.nan),
                    "retained": included,
                    "cpm": np.where(common, 1e6 * cnt / b.common.sum(), np.nan),
                }
            )
        )
    path = WORK / "skin_units.npz"
    np.savez_compressed(
        path,
        genes=genes.to_numpy(dtype="U"),
        common=common,
        shared=shared,
        counts=lib,
        retained=retained,
    )
    return path, tab("skin_units", meta), tab("skin_genes", pd.concat(pooled, ignore_index=True))


def main():
    p = before("skin_intake", True)
    c, g, z = get_skin()
    require(list(g[:3]) == TARGETS and z["common"][:3].all(), "Unmeasured targets")
    s = summarize(c, g, z)
    a = early(s)
    st = pd.DataFrame(
        [
            r
            for pair in COMPARISONS
            for level in ["lineage", "subtype"]
            for r in standardize(s, level, *pair)
        ]
    )
    path, meta, allgenes = genome_screen()
    primary = s[(s.level == "all") & (s.unit == "sample") & s.gene.isin(TARGETS)]
    print(
        primary[["sample", "gene", "cells", "count", "cpm", "per_all", "pct", "pct_500"]]
        .round(2)
        .to_string(index=False)
    )
    print(a.round(3).to_string(index=False))
    print(st.query('lineage=="all"').round(2).to_string(index=False))
    print(
        s[(s.unit == "atlas") & (s.level == "lineage") & s.gene.isin(TARGETS)]
        .pivot(index="lineage", columns="gene", values="cpm")
        .round(1)
        .to_string()
    )
    files = [tab("skin_expression", s), tab("skin_early", a), tab("skin_mix", st), meta, allgenes]
    finish(
        "skin",
        files,
        [p, Path(__file__)],
        [path],
        rows=len(s),
        n_tests=len(a),
        depth=DEPTH,
        n_groups=8,
        n_libraries=16,
        permutations=200,
    )


if __name__ == "__main__":
    main()
