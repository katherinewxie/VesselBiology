"""Pool band counts, derive conditional proximity and retain native field ledgers."""

import numpy as np
import pandas as pd
from scipy import sparse

from arborst.common import require, tsv

from .base import BANDS, PLAN, RESULTS, SIDES, bands, fields, sample, save
from .data import FACTORS, load, sensitivities


def sums(a, idx, n):
    require(np.all(idx >= 0) and np.all(idx < n), "Unmapped group")
    z = sparse.csr_matrix((np.ones(len(idx), np.int64), (idx, np.arange(len(idx)))), shape=(n, len(idx)))
    return z @ a


def band_counts(c, table, f, region, band):
    area = f[BANDS].to_numpy()
    idx = pd.Index(f.field).get_indexer(fields(c.x_um[region], c.y_um[region]))
    require(idx.min() >= 0, "Invalid field map")
    reduced = sums(table.to_numpy()[region], 4 * idx + band[region], 4 * len(f))
    w = pd.DataFrame(reduced, columns=table.columns)
    w.insert(0, "area", area.ravel())
    w.insert(0, "band", np.tile(BANDS, len(f)))
    w.insert(0, "field", np.repeat(f.field.to_numpy(), 4))
    require(np.array_equal(w[table.columns].sum(), table.loc[region].sum()), "Sum error")
    return w


def long(t, keys, areas, case):
    num = pd.Index(t.columns)
    k = pd.DataFrame(
        [(*key, *tags) for key, tags in keys.items()], columns=["group", "marker", "unit", "y", "z", "n"]
    )
    require(k.y.isin(num).all() and k.n.isin(num).all() and k.z.isin(num).all(), "Key mismatch")
    output = []
    for _, row in t.iterrows():
        a = k[["group", "marker", "unit"]].copy()
        a["case"] = case
        a["band"] = row["band"]
        a["area_um2"] = int(row["area"])
        for column in ("n", "y", "z"):
            a[column] = row[k[column]].to_numpy(dtype="i8")
        a["value"] = a.y * a.unit.map(FACTORS) / a.z.where(a.z > 0)
        if case == "no_strip":
            a = a[a.unit != "density"]
        if case == "cell_guard":
            a = a[~a.marker.isin(["B", "stromal", "endothelial", "mixed", "T_M"])]
        output.append(a)
    require(np.array_equal(t.area, areas), "Band mismatch")
    return pd.concat(output, ignore_index=True)


def null_share(selected, near, population, stratum, gen, n_sim):
    # Conditional random labeling inside each stratum. The population can include all cells or a lineage.
    _, j = np.unique(stratum[population], return_inverse=True)
    n = np.bincount(j)
    marked = np.bincount(j[selected[population]], minlength=len(n))
    available = np.bincount(j[near[population]], minlength=len(n))
    require(np.all(selected <= population), "Invalid population")
    has = (marked > 0) & (marked < n) & (available > 0) & (available < n)
    expected = (marked * available / n).sum()
    actual = int((selected & near).sum())
    k = int(selected.sum())
    samples = np.array([], dtype=float)
    if n_sim and k:
        trials = gen.hypergeometric(
            available[has], (n - available)[has], marked[has], size=(n_sim, has.sum())
        ).sum(1)
        samples = (
            trials
            + marked[(n == available) & ~has].sum()
            + available[(marked == n) & (available < n)].sum()
        )
    return {
        "n": k,
        "near": actual,
        "available": int(available.sum()),
        "pool_n": int(n.sum()),
        "expected": expected,
        "null_lo": np.quantile(samples, 0.025) if len(samples) else None,
        "null_hi": np.quantile(samples, 0.975) if len(samples) else None,
        "share": actual / k if k else None,
        "baseline": available.sum() / n.sum(),
        "conditional": expected / k if k else None,
        "overlap_n": marked[has].sum(),
        "overlap_strata": has.sum(),
        "draws": len(samples),
    }


def exposure(data):
    c = data.c
    group = data.groups()
    eligible = c.region.to_numpy()
    keep = (~c.source & ~c.has_endothelial).to_numpy()
    gen = np.random.default_rng(PLAN["seed"] + len(c))
    rows = []
    for case, alt, ok, w, shift in [
        ("base", "base", eligible, 200, 0),
        ("multi", "multi", eligible, 200, 0),
        ("four", "four", eligible, 200, 0),
        ("no_blood", "base", eligible & keep, 200, 0),
        ("fine", "base", eligible, 100, 0),
        ("coarse", "base", eligible, 400, 0),
        ("shift", "base", eligible, 200, 100),
        ("interior", "base", c.inner.to_numpy(), 200, 0),
        ("immune", "immune", eligible, 200, 0),
        ("alternative", "alternative", eligible, 200, 0),
        ("edge", "base", eligible, 200, 0),
        ("composition", "base", eligible, 200, 0),
    ]:
        idx = fields(c.x_um, c.y_um, w, shift)
        if case == "edge":
            idx = 4 * idx + np.searchsorted([50, 100, 200], c.edge)
        if case == "composition":
            idx = (
                idx * 12
                + np.searchsorted([100, 250, 500], c.depth) * 3
                + np.searchsorted([50, 100], c.area_um2)
            )
        for radius in [25, 50, 100]:
            near = data.d[alt] <= radius
            for label in [
                "has_T",
                "CD8_T",
                "T_noM",
                "T",
                "T_guard",
                "myeloid",
                "myeloid_guard",
                "CCR2_M",
                "IFN_cycle",
                "Igf2bp1_tumor",
            ]:
                mask = group[label] & ok
                for pool in ["all"] + (
                    ["myeloid"]
                    if label == "CCR2_M"
                    else ["tumor"]
                    if label in ("IFN_cycle", "Igf2bp1_tumor")
                    else []
                ):
                    population = group[pool] & ok
                    n = 4999 if case == "base" and radius in (25, 50) else 0
                    rows.append(
                        dict(
                            case=case,
                            radius=radius,
                            label=label,
                            pool=pool,
                            **null_share(mask, near, population, idx, gen, n),
                        )
                    )
    return pd.DataFrame(rows)


def analyze(name):
    data = load(name)
    c = data.c
    out = RESULTS / name
    areas = pd.read_csv(out / "areas.tsv", sep="\t")
    f = pd.read_csv(out / "fields.tsv", sep="\t")
    tables = []
    key = None
    for case, variant, region, method, use in sensitivities(data):
        if key != method:
            table, definitions = data.counts(method)
            key = method
        band = bands(data.d[variant])
        area = areas[(areas.variant == variant) & (areas.region == region)].set_index("band").loc[BANDS]
        numbers = sums(table.to_numpy()[use], band[use], 4)
        reduced = pd.DataFrame(numbers, columns=table.columns)
        reduced.insert(0, "area", area.area_um2.to_numpy())
        reduced.insert(0, "band", BANDS)
        if case not in ("no_blood", "nonvascular", "no_strip"):
            require(np.array_equal(reduced.segment, area.cells), "Wrong band assignment")
        if case == "base":
            ledger = band_counts(c, table, f, use, band)
            require(
                np.array_equal(
                    ledger.groupby("band").sum().loc[BANDS, table.columns].to_numpy(), numbers
                ),
                "Cell accounting",
            )
            tsv(ledger, out / "ledger.tsv")
            print(
                name,
                reduced[
                    ["band", "area", "segment", "tumor", "has_T", "CD8_T", "myeloid", "CCR2_M"]
                ].to_string(index=False),
            )
        tables.append(long(reduced, definitions, area.area_um2, case))
    report = pd.concat(tables, ignore_index=True)
    tsv(report, out / "bands.tsv")
    expected = exposure(data)
    tsv(expected, out / "opportunity.tsv")
    print(
        expected.query(
            "case=='base' and radius==25 and label in ['has_T','myeloid','CCR2_M','IFN_cycle']"
        )
        .round(3)
        .to_string(index=False)
    )
    save(
        "measure",
        [out / k for k in ("ledger.tsv", "bands.tsv", "opportunity.tsv")],
        [*data.sources, out / "areas.tsv", out / "fields.tsv"],
        name,
        data.cache,
        rows=len(report),
        measures=len(definitions),
        cases=report.case.nunique(),
        side=SIDES[name],
    )


if __name__ == "__main__":
    analyze(sample())
