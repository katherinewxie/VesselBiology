"""Independent numerical replay of area, detection, local matching and single-block checks."""

import numpy as np
import pandas as pd
from scipy.special import betaln

from arborst.common import readj, require, sha

from ...core import SAMPLES, check
from . import HERE, MODES, RAW_CACHE, RESULTS
from .aggregate import GROUPS, MODULES, PLAN, SPOTS, Coordinates, load_main, offsets

GRID = ["width_um", "y_offset", "x_offset"]
DESIGN = GRID + ["definition", "myeloid_balance"]


def eq(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=2e-8, equal_nan=True, err_msg=label)


def data(name):
    """Read only verified ledgers, including the private pair and tile records."""
    base = RESULTS / name
    c = Coordinates.get(name)
    frame = load_main(name)
    for key, genes in MODULES.items():
        eq(frame[key], frame[genes].sum(axis=1), key)
    cover = readj(base / "coverage.json")
    spots = readj(base / "spots.json")
    require(
        cover["sample"] == spots["sample"] == name
        and cover["inputs"] == {n: sha(RESULTS / n / "aggregate.json") for n in SAMPLES}
        and cover["plan"] == sha(HERE / "plan.json")
        and cover["code"] == sha(HERE / "coverage.py")
        and cover["result"] == sha(base / "coverage.tsv")
        and spots["inputs"] == sha(base / "aggregate.json")
        and spots["private"] == sha(RAW_CACHE / name / "local_pairs.parquet"),
        "Stale coverage or spot data",
    )
    check(HERE, spots["code"])
    check(base, spots["files"])
    pairs = pd.read_parquet(RAW_CACHE / name / "local_pairs.parquet")
    tables = {k.stem: pd.read_csv(k, sep="\t") for k in base.glob("*.tsv")}
    require(
        set(tables) == {"totals", "quality", "genes", "coverage", "spots", "support", "omissions"},
        "Incomplete gene and spatial files",
    )
    return c, frame, pairs, tables


def count_audit(c, frame, tables):
    """Verify against raw direct-mask counts, then replay every archived mask and subset."""
    genes = tables["genes"].set_index("gene")
    require(c.genes.equals(genes.index), "Panel order")
    for key in MODES:
        eq(genes[key], c.grid["direct_" + key], "Independent direct native-position counts")
    eq(genes.assigned + genes.unassigned, genes.Q20, "Assignment partition")
    ready = c.masks["main"]
    eq(frame.x, c.grid["x"][ready] * 25, "Tile x")
    eq(frame.y, c.grid["y"][ready] * 25, "Tile y")
    eq(frame.area, c.grid["area"][ready], "Tile area")
    qc = tables["quality"].set_index(["mode", "region"])
    totals = tables["totals"].set_index(["mode", "region", "marker"]).sort_index()
    require(
        len(totals) == len(qc) * len(GROUPS) and totals.index.is_unique and qc.index.is_unique,
        "Unique estimates",
    )
    raw = c.load("Q20")
    ix = {k: c.genes.get_indexer(v) for k, v in GROUPS.items()}
    columns = np.unique(np.concatenate(list(ix.values())))
    dense = raw[:, columns].astype("i8")
    eq(frame[c.genes[columns]], dense[ready], "Tile-level marker counts")
    genic = raw.sum(axis=1, dtype="i8")
    eq(frame.genic, genic[ready], "Tile-level genic denominators")
    for (mode, region), row in qc.iterrows():
        take = c.masks[region]
        a = int(c.grid["area"][take].sum())
        require(a == row.area_um2, "Support area")
        if mode == "Q20":
            all_genes = np.zeros(len(c.genes), "i8")
            all_genes[columns] = dense[take].sum(axis=0)
            n = genic[take].sum()
            for k, v in c.grid.items():
                if k.startswith("control_"):
                    require(row[k] == v[take].sum(), "Control count mismatch")
        else:
            all_genes = genes[mode].to_numpy()
            n = all_genes.sum()
        group = totals.loc[(mode, region)].loc[list(GROUPS)]
        require(
            n == row.genic and group.genic.eq(n).all() and group.area_um2.eq(a).all(),
            "Regional genic or area denominator",
        )
        sums = np.array([all_genes[pos].sum() for pos in ix.values()])
        eq(group["count"], sums, "Regional counts")
        eq(group.per10k, 1e4 * sums / n, "Library rates")
        eq(group.mm2, 1e6 * sums / a, "Area rates")
    return len(totals)


def independent_grid(frame, width, oy, ox):
    if width == 25:
        return frame
    return (
        frame.assign(
            y=(frame.y + oy) // width * width - oy,
            x=(frame.x + ox) // width * width - ox,
        )
        .groupby(["y", "x"], as_index=False, sort=True)
        .sum()
    )


def no_selection(n, c, d):
    """Choose-ratio as a ratio of beta functions, zero when there is insufficient remainder."""
    missing = np.zeros_like(c, dtype=float)
    ok = n - c >= d
    missing[ok] = np.exp(betaln(n[ok] - d + 1, d) - betaln(n[ok] - c[ok] - d + 1, d))
    return missing


def verify_coverage(frame, q, width, p):
    q = q.set_index("marker")
    genes, area = frame.genic.to_numpy(), frame.area.to_numpy()
    d = PLAN["draw_per_um2"] * width**2
    ok = (genes >= d) & (area >= SPOTS["min_support"] * width**2)
    require(
        q.area_um2.eq(area.sum()).all()
        and q.n_squares.eq(len(area)).all()
        and q.eligible_um2.eq(area[ok].sum()).all()
        and q.eligible_squares.eq(ok.sum()).all()
        and q.draw.eq(d).all()
        and set(q.index) == set(GROUPS),
        "Occupancy support",
    )
    eq(q.retain, p, "Global retention")
    for key, panel in GROUPS.items():
        row = q.loc[key]
        g = frame[panel].to_numpy()
        pos = np.count_nonzero(g, axis=1) >= min(len(panel), 2)
        require(
            row.observed_squares == pos.sum()
            and row.observed_um2 == area[pos].sum()
            and row.counts_in_occupied == g[pos].sum(),
            "Observed occupancy counts",
        )
        eq(row.observed_pct, 100 * np.average(pos, weights=area), "Observed occupancy")
        none, single = np.ones(len(area)), np.zeros(len(area))
        for marker in g.T:
            absent = (1 - p) ** marker
            single = single * absent + none * (1 - absent)
            none *= absent
        hit = 1 - none if len(panel) == 1 else 1 - (none + single)
        eq(row.equal_pct, 100 * np.average(hit, weights=area), "Global retention recurrence")
        avail, selected = genes[ok], g[ok]
        total = selected.sum(axis=1)
        none = no_selection(avail, total, d)
        if len(panel) > 1:
            at_most_one = (
                sum(no_selection(avail, total - col, d) for col in selected.T) - (len(panel) - 1) * none
            )
        else:
            at_most_one = none
        eq(row.draw_pct, 100 * np.average(1 - at_most_one, weights=area[ok]), "Local rarefaction")


def verify_pair(f, r, record, pair, width, definition, adjusted):
    """Recover pairs without the assignment algorithm. Check every caliper, effect and omission."""
    keys = SPOTS["endpoints"]
    r = r.set_index("marker").loc[keys]
    area, n = f.area.to_numpy(), f.genic.to_numpy()
    eligible = (area >= width**2 * SPOTS["min_support"]) & (n >= width**2 * PLAN["draw_per_um2"])
    g = f[GROUPS[definition]].to_numpy()
    rich = (
        eligible
        & (np.count_nonzero(g, axis=1) >= SPOTS["min_T_genes"])
        & (g.sum(axis=1) >= SPOTS["min_T_counts"])
    )
    empty = eligible & (g.sum(axis=1) == 0)
    i, j = pair.rich_index.to_numpy(), pair.empty_index.to_numpy()
    require(
        record.squares == len(f)
        and record.eligible == eligible.sum()
        and record.rich == rich.sum()
        and record["empty"] == empty.sum()
        and record.pairs == len(pair)
        and len(set(i) | set(j)) == 2 * len(i)
        and rich[i].all()
        and empty[j].all(),
        "Spot matching support",
    )
    if not len(i):
        require(not record.supported, "No matched pairs")
        return
    centers = f[["x", "y"]].to_numpy() + width / 2
    positions = centers // SPOTS["block_um"]
    eq(positions[i], positions[j], "Match crosses block")
    blocks = [tuple(row) for row in positions[i]]
    counts = np.array([blocks.count(k) for k in set(blocks)])
    require(record.blocks == len(counts), "Block accounting")
    eq(record.effective_blocks, 1 / ((counts / len(i)) ** 2).sum(), "Effective blocks")
    dist = np.hypot(*(centers[i] - centers[j]).T)
    eq(pair.distance, dist, "Distances")
    require(max(dist) <= SPOTS["max_distance_um"], "Excess distance")
    d = n[i] * area[j] / (n[j] * area[i])
    require(np.maximum(d, 1 / d).max() <= SPOTS["max_density_ratio"] + 1e-10, "Excess genic difference")
    for marker in ["tumor12", "myeloid"] if adjusted else ["tumor12"]:
        value = f[marker].to_numpy()
        left, right = 1e4 * value[i] / n[i], 1e4 * value[j] / n[j]
        limit = "max_tumor_per10k_difference" if marker == "tumor12" else "max_myeloid_per10k_difference"
        require(np.max(np.abs(left - right)) <= SPOTS[limit] + 1e-10, "Matching caliper")
        eq(record[marker + "_rich"], left.mean(), "Matched balance")
        eq(record[marker + "_empty"], right.mean(), "Control balance")
    endpoints = f[keys].to_numpy()
    for label, use in [("rich", i), ("empty", j), ("wide_rich", rich), ("wide_empty", empty)]:
        sums = endpoints[use].sum(axis=0)
        eq(r[label + "_n"], sums, "Spot numerator")
        eq(r[label + "_genic"], n[use].sum(), "Spot denominator")
        eq(r[label + "_per10k"], 1e4 * sums / n[use].sum(), "Pooled spot rate")
        eq(r[label + "_mm2"], 1e6 * sums / area[use].sum(), "Areal spot rate")
    lhs = endpoints[i] * 1e4 / n[i, None]
    rhs = endpoints[j] * 1e4 / n[j, None]
    eq(r.rich_mean, lhs.mean(axis=0), "Rich mean")
    eq(r.empty_mean, rhs.mean(axis=0), "Empty mean")
    eq(r.mean_diff, (lhs - rhs).mean(axis=0), "Equal pair difference")
    eq(r.median_diff, np.median(lhs - rhs, axis=0), "Pair median")
    if len(counts) > 1:
        differences = lhs - rhs
        loo = np.array([differences[[b != k for b in blocks]].mean(axis=0) for k in set(blocks)])
        eq(r.loo_min, loo.min(axis=0), "Smallest omission")
        eq(r.loo_max, loo.max(axis=0), "Largest omission")


def replay(frame, pairs, tables, fraction):
    records = tables["support"].set_index(DESIGN)
    effects = tables["spots"].set_index(DESIGN).sort_index()
    matches = pairs.set_index(DESIGN).sort_index()
    coverage = tables["coverage"].set_index(GRID).sort_index()
    verified = 0
    for width in PLAN["widths_um"]:
        for oy, ox in offsets(width):
            f = independent_grid(frame, width, oy, ox)
            key = (width, oy, ox)
            verify_coverage(f, coverage.loc[key], width, fraction)
            for label, add in [("T_core", False), ("CD3", False), ("T_core", True)]:
                which = (*key, label, add)
                q = matches.loc[[which]] if which in matches.index else matches.iloc[:0]
                verify_pair(f, effects.loc[which], records.loc[which], q, width, label, add)
                verified += len(q)
    require(
        len(matches) == verified and len(records) == 27 and len(effects) == 27 * len(SPOTS["endpoints"]),
        "Spot design count",
    )
    for (width, oy, ox), values in tables["omissions"].groupby(["block_um", "y_offset", "x_offset"]):
        parts = independent_grid(frame, width, oy, ox)
        cols = ["area", "genic", *GROUPS]
        full = parts[cols].sum().to_numpy()
        left = np.vstack((full, full - parts[cols].to_numpy()))
        require(values.blocks.eq(len(parts)).all(), "Block partition")
        for name, j, scale in [("mm2", 0, 1e6), ("per10k", 1, 1e4)]:
            r = values[values.metric == name].set_index("marker").loc[list(GROUPS)]
            rates = left[:, 2:] * scale / left[:, j, None]
            eq(r.lo, rates.min(axis=0), "Omission lower")
            eq(r.hi, rates.max(axis=0), "Omission upper")
            eq(r.full, rates[0], "Omission reference")
    return {
        "pairs_replayed_including_variants": verified,
        "designs": len(records),
        "spot_contrasts": len(effects),
        "occupancy_rows": len(coverage),
        "omission_rows": len(tables["omissions"]),
    }
