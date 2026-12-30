"""Count potential RNA neighborhoods, never T cells or clinical outcomes.

Private workers scan one or more acquisitions. Only pooled technical support
is exported. Polygon edges are the instrument's segmentations, not vessel walls.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely as sg
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from arborst.common import digest, writej
from stage2_review.regions import polies

from .freeze import (
    ATLAS,
    AUDIT,
    CACHE,
    LOCK,
    OUT,
    PLAN,
    ROOT,
    SOURCES,
    check,
    read,
    require,
    sha,
)

BASE = ROOT / "data/raw/stage2_review"
VERSIONS = ("CCL19", "SELE", "SELE+ICAM1")
BINS = [1, 2, 3]


def roster():
    info = read(SOURCES / "atlas.json")
    roster = read(ATLAS / "selection.json")
    manifest = SOURCES / "plan.json"
    require(
        sha(manifest) == info["selection"] and digest(roster) == read(manifest)["selection"],
        "Changed selection",
    )
    require(
        sha(ATLAS / "atlas/genes.json") == info["genes"]
        and sha(ATLAS / "atlas/files.json") == info["files"],
        "Unverified atlas cache",
    )
    rows = [r for r in roster if r["reason"] == "eligible"]
    bundles = sorted({r["bundle"] for r in rows})
    require(
        len(rows) == 47
        and len(bundles) == 41
        and len({r["donor"] for r in rows}) == 15
        and sum(r["cells"] for r in rows) == 628646,
        "Review new study population",
    )
    return rows, bundles


def paths():
    tables = {}
    for prefix, targets in (
        ("regions", ["cell_boundaries.parquet"]),
        ("transcripts", ["transcripts.parquet"]),
    ):
        data = read(BASE / (prefix + ".json"))
        require(
            digest({r["url"]: r["sha256"] for r in data.values()})
            == read(AUDIT)["raw"][prefix]["content_digest"],
            "Changed files",
        )
        for name, r in data.items():
            p = Path(name)
            if p.name in targets:
                tables[p.parent.name, p.name] = p, r["sha256"]
    return tables


def candidates(plan, a, counts):
    """Compute joint gates before inspecting the assay readout."""
    e = (counts[plan["endothelial_markers"]] > 0).sum(axis=1).to_numpy() >= 2
    f = (counts[plan["stromal_markers"]] > 0).sum(axis=1).to_numpy() >= 2
    f &= counts[["DPT", "PI16"]].sum(axis=1).to_numpy() > 0
    veto = counts[["PROX1", "FLT4"]].sum(axis=1).to_numpy() > 0
    em, fm = e & ~f & ~veto, f & ~e
    ea = a.fine.isin(plan["venular"]).to_numpy()
    fa = a.broad.isin(plan["stromal"]).to_numpy()
    require(not (ea & fa).any(), "Dual atlas classification")
    return [(ea, fa), (em, fm), (em & ea, fm & fa)]


def assignment(shapes, e, f, gap, reach):
    """Ties within a component agree. Unresolved nearest groups are never replaced."""
    ie, jf = np.flatnonzero(e), np.flatnonzero(f)
    if not len(ie):
        return ie, np.array([], int), np.array([], int), np.array([], int), 0
    tree = sg.STRtree(shapes[ie])
    edges = tree.query(shapes[ie], predicate="dwithin", distance=gap)
    adj = sparse.coo_matrix((np.ones(len(edges[0])), edges), shape=(len(ie), len(ie)))
    n, groups = connected_components(adj, directed=False)
    s, t = tree.query_nearest(shapes[jf], max_distance=reach, all_matches=True)
    lo = np.full(len(jf), n, dtype=int)
    hi = np.full(len(jf), -1, dtype=int)
    np.minimum.at(lo, s, groups[t])
    np.maximum.at(hi, s, groups[t])
    valid = lo == hi
    return ie, groups, jf[valid], lo[valid], int((lo < hi).sum())


def count_groups(g, h, ec, fb):
    """One vote per assayed cell even if both activation genes are detected."""
    n = np.bincount(g)
    size = len(n)
    supported = (n >= 2) & (np.bincount(h, minlength=size) >= 2)
    q = {k: np.bincount(g[v > 0], minlength=size) for k, v in ec.items()}
    r = np.bincount(h[fb > 0], minlength=size)
    joint = [[int((supported & (q[k] >= i) & (r >= i)).sum()) for i in BINS] for k in VERSIONS]
    return int((n >= 2).sum()), int(supported.sum()), joint


def collect_tx(file, names):
    cols = ["cell_id", "feature_name", "qv", "x_location", "y_location", "overlaps_nucleus"]
    chunks = []
    for m in pq.ParquetFile(file).iter_batches(400000, columns=cols, use_threads=False):
        feat = m["feature_name"]
        keep = pc.and_(
            pc.greater_equal(m["qv"], 20), pc.is_in(feat, value_set=pa.array(names, type=feat.type))
        )
        b = m.filter(keep)
        if b.num_rows:
            chunks.append(b.to_pandas())
    x = pd.concat(chunks, ignore_index=True)
    require(
        np.isin(x.overlaps_nucleus, [0, 1]).all()
        and np.isfinite(x[["x_location", "y_location"]]).all().all(),
        "Invalid coordinates",
    )
    return x


def read_sample(sid, genes, plan, nuc):
    tree = ATLAS / "atlas"
    folder = tree / f"{sid:03d}"
    f1, f2 = folder / "annotations.parquet", folder / "counts.npz"
    require([sha(f1), sha(f2)] == read(tree / "files.json")[str(sid)], "Atlas sample")
    annot = pd.read_parquet(f1, columns=["row", "cell_id", "fine", "broad"])
    markers = plan["endothelial_markers"] + plan["stromal_markers"] + ["PROX1", "FLT4"]
    require(not set(markers).intersection(plan["genes"]), "Assay used in marker group")
    names = markers + plan["genes"]
    mat = sparse.load_npz(f2)[:, [genes.index(k) for k in names]].toarray()
    nuclear = ATLAS / "nuclei" / f"{sid}.parquet"
    require(sha(nuclear) == nuc["data"][str(sid)]["sha256"], "Nuclear matrix")
    inner = pd.read_parquet(nuclear, columns=["row", *plan["genes"][:-1]])
    require(inner.row.equals(annot.row), "Wrong nuclear row order")
    return annot, pd.DataFrame(mat, columns=names), inner


def assay(tx, a, shapes, plan):
    """Compare manufacturer assignments, nuclear flag and planar interior masks."""
    genes = pd.Index(plan["genes"])
    loc = pd.Index(a.cell_id).get_indexer(tx.cell_id)
    valid = loc >= 0
    i, j = loc[valid], genes.get_indexer(tx.feature_name[valid])
    xy = tx.loc[valid, ["x_location", "y_location"]].to_numpy(float)
    pt, poly = sg.points(xy), shapes[i]
    inside = sg.contains(poly, pt)
    d = sg.distance(sg.boundary(poly), pt)
    inner = tx.overlaps_nucleus.to_numpy()[valid].astype(bool)
    m1 = inside & (d >= 1)
    masks = [np.ones_like(inside), m1, inside & (d >= 2), inner, m1 & inner]
    counts = {}
    for tag, keep in zip(plan["masks"], masks, strict=True):
        z = np.zeros((len(a), len(genes)), dtype=np.int64)
        np.add.at(z, (i[keep], j[keep]), 1)
        counts[tag] = pd.DataFrame(z, columns=genes)
    return counts


def summarize_sample(plan, shapes, masks, groups):
    support, retention = [], {}
    for design, (e, f) in zip(plan["groups"], groups, strict=True):
        retention[design] = {
            side: {
                "cells": int(take.sum()),
                "molecules": {tag: m.loc[take].sum().tolist() for tag, m in masks.items()},
            }
            for side, take in (("E", e), ("F", f))
        }
        for gap in plan["gap_um"]:
            i, g, j, h, ties = assignment(shapes, e, f, gap, plan["exterior_um"])
            signals = {}
            for tag, m in masks.items():
                ec = {k: m[k].to_numpy()[i] for k in VERSIONS[:2]}
                ec[VERSIONS[2]] = ec["SELE"] + m.ICAM1.to_numpy()[i]
                all_groups, both, joint = count_groups(g, h, ec, m.CCL19.to_numpy()[j])
                signals[tag] = joint
            support.append(
                {
                    "design": design,
                    "gap": gap,
                    "ties": ties,
                    "multi": all_groups,
                    "supported": both,
                    "positive": signals,
                }
            )
    return {"retention": retention, "support": support}


def run(idx):
    os.umask(0o077)
    plan = check()
    rows, bundles = roster()
    b = bundles[idx]
    selected = [r for r in rows if r["bundle"] == b]
    p = paths()
    poly, h1 = p[b, "cell_boundaries.parquet"]
    tx, h2 = p[b, "transcripts.parquet"]
    require(sha(poly) == h1 and sha(tx) == h2, "Changed raw acquisition")
    nucs = read(SOURCES / "nuclei.json")
    ordered = sorted(Path(k).parent.name for k in read(BASE / "transcripts.json"))
    j = ordered.index(b)
    link = ATLAS / f"nuclei/bundle-{j}.json"
    require(
        sha(link) == nucs["records"][j] and read(link)["transcripts"] == h2, "Changed nuclear record"
    )
    genes = read(ATLAS / "atlas/genes.json")
    polys, _ = polies(pd.read_parquet(poly, columns=["cell_id", "vertex_x", "vertex_y", "label_id"]))
    out, seen = {}, set()
    events = collect_tx(tx, plan["genes"])
    unassigned = events.cell_id.eq("UNASSIGNED")
    for r in selected:
        sid = r["sid"]
        a, c, inner = read_sample(sid, genes, plan, read(link))
        require(
            a.cell_id.is_unique and not set(a.cell_id) & seen and len(a) == r["cells"],
            "Duplicate cells within acquisition",
        )
        seen.update(a.cell_id)
        shapes = polys.reindex(a.cell_id).to_numpy()
        require(not pd.isna(shapes).any(), "Missing polygon")
        groups = candidates(plan, a, c)
        y = assay(events, a, shapes, plan)
        require(
            np.array_equal(y["assigned"].values, c[plan["genes"]].values)
            and np.array_equal(y["nuclear"].values[:, :-1], inner[plan["genes"][:-1]].values),
            "Mismatch against Q20 matrix or nuclear assignments",
        )
        out[sid] = summarize_sample(plan, shapes, y, groups)
        out[sid].update(assigned=y["assigned"].sum().tolist(), nuclear=y["nuclear"].sum().tolist())
    path = CACHE / f"support/{idx}.json"
    writej(
        path,
        {
            "samples": out,
            "code": sha(__file__),
            "plan": sha(PLAN),
            "tx": h2,
            "poly": h1,
            "job": os.getenv("SLURM_ARRAY_JOB_ID"),
            "objects": len(seen),
            "raw": events.feature_name.value_counts().reindex(plan["genes"], fill_value=0).tolist(),
            "unassigned": events[unassigned]
            .feature_name.value_counts()
            .reindex(plan["genes"], fill_value=0)
            .tolist(),
        },
    )
    print("Checked", idx, len(out), len(seen), "cells")


def pool(samples, plan, donors):
    result = []
    for ix, (design, gap) in enumerate(product(plan["groups"], plan["gap_um"])):
        rows = {sid: v["support"][ix] for sid, v in samples.items()}
        require(all(v["design"] == design and v["gap"] == gap for v in rows.values()), "Wrong order")
        row = dict(
            design=design,
            gap=gap,
            **{k: sum(v[k] for v in rows.values()) for k in ["ties", "multi", "supported"]},
        )
        row["positive"] = {}
        for tag in plan["masks"]:
            counts = defaultdict(lambda: np.zeros((3, 3), dtype=int))
            for sid, r in rows.items():
                counts[donors[sid]] += r["positive"][tag]
            arr = np.stack(list(counts.values()))
            row["positive"][tag] = {
                "groups": arr.sum(axis=0),
                **{f"people_{i}": (arr >= i).sum(axis=0) for i in [1, 5, 10]},
            }
        result.append(row)
    return result


def combine(verify=False):
    plan = check()
    records, bundles = roster()
    donors = {str(r["sid"]): r["donor"] for r in records}
    tables = paths()
    batch = [read(CACHE / f"support/{i}.json") for i in range(len(bundles))]
    for b, item in zip(bundles, batch, strict=True):
        require(
            item["code"] == sha(__file__)
            and item["plan"] == sha(PLAN)
            and item["tx"] == tables[b, "transcripts.parquet"][1]
            and item["poly"] == tables[b, "cell_boundaries.parquet"][1]
            and set(item["samples"]) == {str(r["sid"]) for r in records if r["bundle"] == b},
            "Worker or coverage mismatch",
        )
    samples = {k: v for r in batch for k, v in r["samples"].items()}
    require(set(samples) == set(donors), "Wrong sample set")
    res = {
        "purpose": plan["purpose"],
        "sources": {"code": sha(__file__), "lock": sha(LOCK), "prior": sha(AUDIT), "plan": sha(PLAN)},
        "samples": len(samples),
        "cells": sum(r["objects"] for r in batch),
        "acquisitions": len(batch),
        "people": len(set(donors.values())),
        "genes": plan["genes"],
        "clinical_estimate": False,
        "rows": list(VERSIONS),
        "columns": BINS,
        "support": pool(samples, plan, donors),
        "retention": {},
        "raw": {k: np.array([r[k] for r in batch]).sum(axis=0) for k in ["raw", "unassigned"]},
        "selected": {
            k: np.array([r[k] for r in samples.values()]).sum(axis=0) for k in ["assigned", "nuclear"]
        },
    }
    expected = read(SOURCES / "nuclei.json")["results"]["filtered"]
    require(
        res["cells"] == expected["cells"]
        and res["selected"]["nuclear"][:-1].tolist()
        == [expected["events"][x] for x in plan["genes"][:-1]],
        "Incomplete molecule check",
    )
    for design in plan["groups"]:
        res["retention"][design] = {}
        for arm in ["E", "F"]:
            parts = [r["retention"][design][arm] for r in samples.values()]
            res["retention"][design][arm] = {
                "cells": sum(x["cells"] for x in parts),
                "molecules": {
                    tag: np.array([v["molecules"][tag] for v in parts]).sum(axis=0)
                    for tag in plan["masks"]
                },
            }
    # The first release was recounted after source formatting. Keep its values pinned.
    initial = read(ROOT / "runs/phase2_design/v1/initial_support.json")
    initial["sources"]["code"] = sha(__file__)
    import json

    require(
        json.loads(json.dumps(res, default=lambda x: x.tolist())) == initial,
        "Review changed support before issuing a replay",
    )
    fn = OUT / "support.json"
    if verify or (
        fn.exists() and sha(fn) != "03882817b5c6c5d89b40c5447dc44386606d72aae5fb8fce12272e66fac6dfb0"
    ):
        require(
            json.loads(json.dumps(res, default=lambda x: x.tolist())) == read(fn),
            "Recorded technical results changed",
        )
    else:
        writej(fn, res)
    print("Verified", sha(fn), "jobs", Counter(r["job"] for r in batch))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    if opts.collect or opts.check:
        combine(opts.check)
    else:
        run(opts.index)
