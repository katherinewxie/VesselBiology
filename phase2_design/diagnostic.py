"""Independent group recount and a descriptive CCL19 retention calculation."""

import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely as sg

from arborst.common import writej
from stage2_review.regions import polies

from .freeze import ATLAS, CACHE, OUT, ROOT, check, read, require, sha
from .support import paths, roster

SPEC = Path(__file__).with_name("diagnostic.json")


def validate():
    plan = check()
    spec = read(SPEC)
    require(
        sha(ROOT / "runs/phase2_design/v1/initial_support.json") == spec["support_sha256"],
        "Review changed counts",
    )
    return plan, spec


def at_least_two(counts, p):
    """Independent molecule loss with heterogeneous numbers of copies per cell."""
    p0, p1 = 1.0, 0.0
    for count in counts:
        absent = (1.0 - p) ** int(count)
        p0, p1 = p0 * absent, p1 * absent + p0 * (1.0 - absent)
    return max(0.0, 1.0 - p0 - p1)


def label_groups(cells, plan):
    flags = [
        cells.fine.isin(plan["venular"]),
        cells.broad.isin(plan["stromal"]),
        cells.broad.isin(["Pericyte", "SMC"]),
        cells.broad.eq("BEC"),
        cells.broad.eq("LEC"),
        cells.fine.str.startswith("KC_Sebocyte_Duct"),
        cells.broad.isin(["KC_adnexal", "KC", "Sweat"]),
    ]
    return np.select(flags, range(len(flags)), default=len(flags))


def linked(shapes, arm, max_gap, reach):
    """Build graph by union-find. Compute minimum from all candidate pairs in reach."""
    endo = np.flatnonzero(arm == 0)
    near = np.zeros(len(shapes), dtype=bool)
    if not len(endo):
        return {}, near
    tree = sg.STRtree(shapes[endo])
    cell, target = tree.query(shapes, predicate="dwithin", distance=reach)
    near[cell] = True
    dist = sg.distance(shapes[cell], shapes[endo[target]])
    shortest = np.full(len(shapes), np.inf)
    np.minimum.at(shortest, cell, dist)
    parent = np.arange(len(shapes))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for k in np.flatnonzero((arm[cell] == 0) & (dist <= max_gap)):
        u, v = root(cell[k]), root(endo[target[k]])
        parent[u] = v
    hits = defaultdict(set)
    for k in np.flatnonzero((arm[cell] == 1) & (dist == shortest[cell])):
        hits[cell[k]].add(root(endo[target[k]]))
    groups = defaultdict(lambda: ([], []))
    for i in endo:
        groups[root(i)][0].append(i)
    for j, owners in hits.items():
        if len(owners) == 1:
            groups[owners.pop()][1].append(j)
    return {r: (x, y) for r, (x, y) in groups.items() if len(x) >= 2 and len(y) >= 2}, near


def masked_counts(tx, cells, shapes):
    lookup = cells.cell_id.reset_index().set_index("cell_id")["index"]
    t = tx[tx.cell_id.isin(lookup.index)]
    rows = lookup.loc[t.cell_id].to_numpy()
    points = sg.points(t.x_location.values, t.y_location.values)
    nuc = t.overlaps_nucleus.values > 0
    inside = sg.within(points, shapes[rows])
    d = sg.distance(points, sg.boundary(shapes[rows]))
    sets = [np.ones(len(rows), bool), inside & (d >= 1), inside & (d >= 2), nuc, nuc & inside & (d >= 1)]
    return [np.bincount(rows[ix], minlength=len(cells)) for ix in sets]


def measure(c, polys, tx, plan):
    arm = label_groups(c, plan)
    groups, near = linked(polys, arm, plan["main_gap_um"], plan["exterior_um"])
    copies = masked_counts(tx, c, polys)
    require(np.array_equal(copies[0], c.CCL19.to_numpy()), "Raw assignments differ")
    out = {"support": len(groups), "masks": {}}
    for label, vec in zip(plan["masks"], copies, strict=True):
        p = []
        for a in (0, 1):
            total = int(copies[0][arm == a].sum())
            p.append(int(vec[arm == a].sum()) / total if total else 0.0)
        observed, expected = 0, 0.0
        for e, f in groups.values():
            observed += int(np.count_nonzero(vec[e]) >= 2 and np.count_nonzero(vec[f]) >= 2)
            expected += at_least_two(copies[0][e], p[0]) * at_least_two(copies[0][f], p[1])
        out["masks"][label] = {
            "observed": observed,
            "independent_loss": expected,
            "assigned": np.bincount(arm, weights=vec, minlength=8).astype(int),
            "near": np.bincount(arm[near], weights=vec[near], minlength=8).astype(int),
        }
    return out


def run(part):
    os.umask(0o077)
    plan, _ = validate()
    records, bundles = roster()
    tables = paths()
    for i in range(part, len(bundles), 10):
        b = bundles[i]
        pp, h1 = tables[b, "cell_boundaries.parquet"]
        tp, h2 = tables[b, "transcripts.parquet"]
        require(sha(pp) == h1 and sha(tp) == h2, "Acquisition changed")
        tx = pq.read_table(
            tp,
            columns=["cell_id", "x_location", "y_location", "overlaps_nucleus"],
            filters=[("feature_name", "=", "CCL19"), ("qv", ">=", 20)],
            use_threads=False,
        ).to_pandas()
        cells, _ = polies(pd.read_parquet(pp, columns=["cell_id", "vertex_x", "vertex_y", "label_id"]))
        values = {}
        for r in records:
            if r["bundle"] == b:
                d = ATLAS / "regions" / str(r["sid"])
                require(
                    read(d / "stats.json")["cells_digest"] == sha(d / "cells.parquet"),
                    "Changed annotations",
                )
                c = pd.read_parquet(d / "cells.parquet", columns=["cell_id", "broad", "fine", "CCL19"])
                c = c.reset_index(drop=True)
                values[str(r["sid"])] = measure(c, cells.loc[c.cell_id].to_numpy(), tx, plan)
        writej(
            CACHE / f"diagnostic/{i}.json",
            {"code": sha(__file__), "protocol": sha(SPEC), "values": values},
        )
        print("Checked acquisition", i)


def collect():
    plan, spec = validate()
    records, bundles = roster()
    items = [read(CACHE / f"diagnostic/{i}.json") for i in range(len(bundles))]
    require(
        all(r["code"] == sha(__file__) and r["protocol"] == sha(SPEC) for r in items),
        "Diagnostic changed",
    )
    values = {k: v for r in items for k, v in r["values"].items()}
    require(set(values) == {str(x["sid"]) for x in records}, "Missing region")
    base = read(OUT / "support.json")
    key = next(x for x in base["support"] if x["gap"] == 4 and x["design"] == "atlas venular")
    require(sum(x["support"] for x in values.values()) == key["supported"], "Topology mismatch")
    summary = {}
    for m in plan["masks"]:
        rows = [x["masks"][m] for x in values.values()]
        total = sum(r["observed"] for r in rows)
        require(total == key["positive"][m]["groups"][0][1], "Discordant technical counts")
        result = {"observed": total, "independent_loss": sum(r["independent_loss"] for r in rows)}
        result.update(
            {k: np.array([r[k] for r in rows]).sum(axis=0).tolist() for k in ("assigned", "near")}
        )
        require(
            result["assigned"][:2]
            == [base["retention"]["atlas venular"][arm]["molecules"][m][0] for arm in ("E", "F")],
            "Incorrect compartment",
        )
        summary[m] = result
    require(
        sum(summary["assigned"]["assigned"]) == base["selected"]["assigned"][0]
        and sum(summary["nuclear"]["assigned"]) == base["selected"]["nuclear"][0],
        "Failed mass balance",
    )
    doc = {
        "masks": summary,
        "groups": key["supported"],
        "labels": spec["labels"],
        "clinical_estimate": False,
        "source": sha(OUT / "support.json"),
        "code": sha(__file__),
        "scope": spec["role"],
        "design": sha(SPEC),
        "regions": len(values),
    }
    dest = OUT / "diagnostic.json"
    if dest.exists():
        require(doc == read(dest), "Recorded diagnostic changed")
    else:
        writej(dest, doc)
    print("Verified", sha(dest))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--collect", action="store_true")
    if args.parse_args().collect:
        collect()
    else:
        run(int(os.environ["SLURM_ARRAY_TASK_ID"]))
