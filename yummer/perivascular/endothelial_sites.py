"""Vary the endothelial identity panel and compare matched index-cell neighborhoods."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from arborst.common import require, tsv

from ..core import OUT
from .base import HERE, RESULTS, WORK, fields, prior, sample, save
from .compartments import read
from .data import PANELS, load
from .endothelium.common import exclude
from .paired_profiles import METRICS, assignment, effects, prepare

GROUPS = ["base", "held2", "clean", "disjoint", "exclusive", "dual"]
TARGETS = ["CXCL", "Aplnr"]
FEATURES = [
    "division",
    "IFN",
    "joint",
    "division_RNA",
    "mitosis_RNA",
    "gamma_RNA",
    "glycolysis_hypoxia_RNA",
]


def calibration(q, depth):
    # Match on detection, mean count and dependence on index RNA depth.
    binary = q > 0
    den = binary.mean(0)
    scaled = (depth - depth.mean()) / depth.std()
    corr = (scaled @ binary) / len(depth) / np.sqrt(np.maximum(1e-8, den * (1 - den)))
    return np.stack([den, q.mean(0), corr], axis=1)


def similar(genes, q, depth, signal, omit, number=60):
    pool = calibration(q, depth)
    aim = calibration(signal[:, None], depth)[0]
    choose = (~genes.isin(omit)) & (pool[:, 0] > 0) & (pool[:, 0] < 1)
    eligible = np.flatnonzero(choose)
    require(aim[0] > 0 and len(eligible) >= number, "Control support")
    gap = np.log2(pool[eligible, :2] / aim[None, :2])
    diff = np.sum(gap**2, axis=1) + ((pool[eligible, 2] - aim[2]) / 0.2) ** 2
    selected = np.argsort(diff, kind="stable")[:number]
    return eligible[selected], pool[eligible[selected]], aim


def pair_grid(ec, m):
    def delta(values):
        v = np.asarray(values, float)
        return np.abs(v[:, None] - v)

    def gap(values):
        return delta(np.log2(np.maximum(np.asarray(values), 1)))

    d = cdist(ec[["x_um", "y_um"]], ec[["x_um", "y_um"]])
    area = gap(ec.area_um2)
    source = gap(ec.depth)
    bg = gap(m.bg)
    outside = (delta(ec.profile) > 0) | (ec.profile.to_numpy()[:, None] < 0)
    allowed = (d <= 400) & (area <= np.log2(2.5)) & (source <= 1) & (bg <= 1) & outside
    cost = (d / 400) ** 2 + source**2 + area**2 + bg**2 + 0.25 * gap(m.sites) ** 2
    cost += (delta(ec.edge.clip(upper=500)) / 300) ** 2
    return allowed, cost, d


def match(grid, positive):
    left, right = np.flatnonzero(positive), np.flatnonzero(~positive)
    choose = np.ix_(left, right)
    allowed, cost, d = grid
    # Solve with the smaller arm as rows.
    if len(left) <= len(right):
        i, j = assignment(allowed[choose], cost[choose])
    else:
        j, i = assignment(allowed[choose].T, cost[choose].T)
    return left[i], right[j], d[left[i], right[j]]


def sites(ec, t, radius, ring):
    # Assignment is unique within a given rule and radius.
    d, i = cKDTree(ec[["x_um", "y_um"]].to_numpy()).query(t[["x_um", "y_um"]].to_numpy())
    use = (d <= radius) & ((d > 10) if ring else True)
    frame = t.loc[use, METRICS].copy()
    frame["distance"] = d[use]
    counts = frame.groupby(i[use]).sum().reindex(np.arange(len(ec)), fill_value=0)
    good = counts.sites.to_numpy() >= 5
    frame = counts.loc[good].reset_index(drop=True)
    metrics = frame.copy()
    for k in METRICS:
        if k != "sites":
            metrics[k] = frame[k] / np.maximum(1, frame.depth if k.endswith("_RNA") else frame.sites)
    select = ec.loc[good].reset_index(drop=True)
    metrics["source_depth"] = select.depth
    metrics["source_area"] = select.area_um2
    require(
        counts.sites.sum() == use.sum() and metrics.sites.sum() <= use.sum(), "Neighborhood coverage"
    )
    return select, metrics


def run(name):
    a = load(name)
    parents = [prior(k, name) for k in ("compartments", "paired_profiles", "background")]
    z, path = read(name, a)
    _, t, sources, cache = prepare(name, a, z)
    ec = WORK / "endothelium" / f"{name}.parquet"
    cache.extend([ec, path])
    f = pd.read_parquet(ec)
    all_ids = f["index"].to_numpy()
    require(np.array_equal(f.depth, a.c.depth.to_numpy()[all_ids]), "Source alignment")
    ledger = pd.read_parquet(OUT / name / "base/profiles.parquet")[
        ["local_id", "source_cell_ids"]
    ].explode("source_cell_ids")
    profile = np.full(len(t), -1, dtype="i4")
    profile[pd.Index(a.c.cell_id).get_indexer(ledger.source_cell_ids)] = ledger.local_id.to_numpy()
    f["profile"] = profile[all_ids]
    f["block"] = fields(f.x_um, f.y_um, 800)
    tumor = t.tumor.to_numpy().copy()
    tumor[all_ids] = False
    xy = a.c.loc[tumor, ["x_um", "y_um"]]
    subject = t.loc[tumor].copy()
    for k in xy:
        subject[k] = xy[k]
    panel = pd.read_csv(RESULTS / "panels.tsv", sep="\t")
    omit = exclude().union(*PANELS.values(), {"Cxcl9", "Cxcl10", "Aplnr"})
    for g in ["mitosis", "gamma", "induced_strict"]:
        omit.update(panel.query("panel==@g and method=='primary'").genes.item().split())
    output = []
    control = []
    for gate in GROUPS:
        selected = f[f["is_" + gate]].copy().reset_index(drop=True)
        require(selected.region.all(), "Out of region")
        for case, radius in [("main", 35), ("ring", 35), ("nuclear", 35), ("short", 25)]:
            sub, m = sites(selected, subject, radius, case == "ring")
            grid = pair_grid(sub, m)
            access = sub["index"].to_numpy()
            mode = "nuclear" if case == "nuclear" else "Q20"
            for k in TARGETS:
                marker = z[k, mode][access].sum(1)
                i, j, dist = match(grid, marker > 0)
                if not len(i):
                    continue
                results = effects(
                    m.to_numpy()[i], m.to_numpy()[j], sub.block.to_numpy()[i], sub.block.to_numpy()[j]
                )
                data = {
                    "gate": gate,
                    "case": case,
                    "marker": k,
                    "candidates": len(selected),
                    "used": len(sub),
                    "n_positive": int((marker > 0).sum()),
                    "pairs": len(i),
                    "n1": m.sites.iloc[i].sum(),
                    "n0": m.sites.iloc[j].sum(),
                    "median_separation": np.median(dist),
                }
                output.append(pd.DataFrame(dict(**data, outcome=list(m), **results)))
                if case != "main" or gate not in ("base", "disjoint"):
                    continue
                q = a.x[access].toarray()
                idx, cal, aim = similar(a.genes, q, sub.depth.to_numpy(), marker, omit)
                y = m[FEATURES].to_numpy()
                for g, match_stats in zip(idx, cal, strict=True):
                    ii, jj, _ = match(grid, q[:, g] > 0)
                    require(len(ii) > 0 and a.genes[g] not in omit, "Specificity controls")
                    ctrl = {
                        "gate": gate,
                        "marker": k,
                        "gene": a.genes[g],
                        "pairs": len(ii),
                        "target_frequency": aim[0],
                        "target_mean": aim[1],
                        "target_corr": aim[2],
                        "frequency": match_stats[0],
                        "mean": match_stats[1],
                        "corr": match_stats[2],
                    }
                    diff = (y[ii] - y[jj]).mean(axis=0)
                    control.append({**ctrl, **dict(zip(FEATURES, diff, strict=True))})
        print(name, gate, "completed", flush=True)
    values = pd.concat(output, ignore_index=True)
    tests = pd.DataFrame(control)
    summary = []
    for (gate, k), table in tests.groupby(["gate", "marker"]):
        for var in FEATURES:
            row = values[
                (values.gate == gate)
                & (values["case"] == "main")
                & (values.marker == k)
                & (values.outcome == var)
            ].iloc[0]
            u = table[var].to_numpy()
            summary.append(
                {
                    "gate": gate,
                    "marker": k,
                    "outcome": var,
                    "delta": row.delta,
                    "pairs": row.pairs,
                    "controls": len(u),
                    "control_025": np.quantile(u, 0.025),
                    "control_median": np.median(u),
                    "control_975": np.quantile(u, 0.975),
                    "higher_equal": np.sum(u >= row.delta),
                    "abs_ge": np.sum(np.abs(u) >= abs(row.delta)),
                    "freq": table.target_frequency.iloc[0],
                    "min_freq": table.frequency.min(),
                    "max_freq": table.frequency.max(),
                }
            )
    folder = RESULTS / name
    files = [folder / k for k in ["endothelial_sites.tsv", "similar_genes.tsv", "site_specificity.tsv"]]
    print(
        values.query("case=='main' and outcome in ('division','IFN')")[
            [
                "gate",
                "marker",
                "outcome",
                "pairs",
                "n1",
                "n0",
                "with_marker",
                "without",
                "delta",
                "drop_min",
                "drop_max",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    for obj, p in zip([values, tests, pd.DataFrame(summary)], files, strict=True):
        tsv(obj, p)
    save(
        "endothelial_sites",
        files,
        [
            *a.sources,
            *sources,
            *parents,
            HERE / "coincidence.json",
            HERE / "endothelial_sites.json",
            HERE / "paired_profiles.py",
            HERE / "compartments.py",
            HERE / "endothelium/common.py",
            HERE / "endothelium/plan.json",
            OUT / "tumor/boundary.json",
        ],
        name,
        [*a.cache, *cache],
    )


if __name__ == "__main__":
    run(sample())
