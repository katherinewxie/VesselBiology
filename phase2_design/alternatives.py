"""Contrast frozen blood-only reconstructions at identical technical query sites."""

import argparse
import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import shapely as sg

from arborst.common import digest, writej
from biology import allocation, geometry
from refinement.records import PROFILE_FILES, receipt

from . import distance
from .freeze import CACHE, OUT, ROOT, read, require, sha

SPEC = Path(__file__).with_name("alternatives.json")
BASE = CACHE / "alternatives"
NAMES = ["A", "G", "H", "polygon", "centroid"]


def setup():
    spec = read(SPEC)
    key = Path("runs/renewal/freeze.json")
    require(
        sha(key) == spec["freeze"] and sha(OUT / "distance.json") == spec["distance"], "Changed inputs"
    )
    require(
        sha(distance.__file__) == read(OUT / "distance.json")["code"], "Changed distance definitions"
    )
    source = receipt(key)
    table = Path("results/renewal/frozen_maps.tsv")
    require(source["outputs"][str(table)] == sha(table), "Changed prediction inventory")
    data = pd.read_csv(table, sep="\t")
    subset = data.loc[
        (data.design == "LODO")
        & (data.role == "test")
        & (data.variant == "base")
        & data.method.isin(spec["methods"])
    ]
    require(
        len(subset) == 40 and not subset.duplicated(["section", "method"]).any(),
        "Review prediction inventory",
    )
    return distance.plan(), subset


def load(row, method, table, original):
    info = table[(table.method == method) & (table.section == row["section"])].iloc[0]
    require(info.fold == row["fold"] and info.donor == row["donor"], "Wrong donor exclusion")
    path = Path(info.path)
    require(all(sha(path / k) == info[v] for k, v in PROFILE_FILES.items()), "Wrong map")
    meta = read(path / "profiles.json")
    base = read(ROOT / row["path"] / "profiles.json")
    require(
        meta["grid"] == base["grid"] and meta["method"] == method and meta["section"] == row["section"],
        "Mismatched grid",
    )
    with np.load(path / "masks.npz", allow_pickle=False) as masks:
        require((masks["support"] | ~original).all(), "Support not nested")
    frame = pd.read_parquet(
        path / "profiles.parquet",
        columns=["profile_id", "lineage", "truncated", "wall_wkb", "outer_wkb", "length_um"],
    )
    require(frame.lineage.eq("blood").all() and frame.profile_id.is_unique, "Unexpected call")
    shapes = np.array([geometry.filled(g) for g in sg.from_wkb(frame.wall_wkb.to_numpy())])
    require(
        sg.equals(sg.boundary(shapes), sg.from_wkb(frame.outer_wkb.to_numpy())).all()
        and np.allclose(sg.length(shapes), frame.length_um.to_numpy(), rtol=1e-10, atol=1e-8),
        "Changed boundaries",
    )
    return pd.DataFrame(
        {"profile_id": frame.profile_id, "truncated": frame.truncated, "geometry": shapes}
    )


def compare(parts, calls, off, spec):
    part = parts[0]
    m = spec["grid_um"]
    y, x = np.nonzero(part.labels[off::m, off::m])
    xy = part.coords(y * m + off, x * m + off)
    queries = [p.query(xy) for p in parts]
    pxy = calls[["x_um", "y_um"]].to_numpy(float)
    pg = sg.from_wkb(calls.geometry.to_numpy())
    pc = part.query(pxy).component
    ds = distance.component_queries(xy, queries[0].component, pxy, pc, pg)
    valid = (ds > 0).all(axis=1)
    labels = np.column_stack([valid & (q.owner >= 0) for q in queries])
    all_methods = labels.all(axis=1)
    require(all_methods.any(), "No common exterior")
    individual = [
        distance.summary(q.distance[t], ds[t, 0]) for t, q in zip(labels.T, queries, strict=True)
    ]
    values = np.column_stack([q.distance for q in queries] + [ds])[all_methods]
    comparisons = [distance.summary(values[:, i], values[:, j]) for i, j in combinations(range(5), 2)]
    return {"common": comparisons, "individual": individual, "support": len(xy)}


def run(i):
    os.umask(0o077)
    spec, table = setup()
    frozen, roster, _ = allocation.setup()
    row = roster[i]
    a, _, domain, origin = allocation.load(frozen, row)
    frames = [a] + [load(row, key, table, domain) for key in NAMES[1:3]]
    parts = [geometry.Partition(df, domain, section=row["section"], origin_um=origin) for df in frames]
    path = frozen.source("data/derived/inputs/" + row["section"] + "/cells.parquet")
    calls = pd.read_parquet(
        path, columns=["call", "x_um", "y_um", "geometry"], filters=[("call", "=", "blood")]
    )
    records = [compare(parts, calls, off, spec) for off in spec["offsets_at_1um_pixels"]]
    writej(
        BASE / f"{i}.json",
        {
            "section": row["section"],
            "code": sha(__file__),
            "plan": sha(SPEC),
            "records": records,
            "sources": digest(frozen.inputs),
        },
    )
    print("Checked", i, "both neural models")


def collect():
    spec, _ = setup()
    _, roster, _ = allocation.setup()
    rows = [read(BASE / f"{i}.json") for i in range(len(roster))]
    require(
        all(
            r["section"] == s["section"] and r["code"] == sha(__file__) and r["plan"] == sha(SPEC)
            for r, s in zip(rows, roster, strict=True)
        ),
        "Different support",
    )
    grids = []
    for i, off in enumerate(spec["offsets_at_1um_pixels"]):
        records = [r["records"][i] for r in rows]
        grid = {"offset": off, "support": sum(r["support"] for r in records)}
        for k, names in [
            ("individual", [s + "_polygon" for s in NAMES[:3]]),
            ("common", ["_".join(p) for p in combinations(NAMES, 2)]),
        ]:
            grid[k] = {}
            for j, name in enumerate(names):
                values = [r[k][j] for r in records]
                obj = distance.pooled(values)
                if k == "common":
                    obj["per_section_shared_min_median_max"] = np.percentile(
                        [q[2] / q[1] for q in values], [0, 50, 100]
                    ).tolist()
                grid[k][name] = obj
        anchor = read(OUT / "distance.json")["grids"][i]["comparison"]["wall_polygon"]
        require(
            all(anchor[k] == v for k, v in grid["individual"]["A_polygon"].items()), "Failed A replay"
        )
        grids.append(grid)
    doc = {
        "scope": read(SPEC)["scope"],
        "plan": sha(SPEC),
        "code": sha(__file__),
        "sections": len(rows),
        "grids": grids,
        "sources": digest([r["sources"] for r in rows]),
        "patient_effects": False,
    }
    path = OUT / "alternatives.json"
    if path.exists():
        require(read(path) == doc, "Different maps")
    else:
        writej(path, doc)
    print("Checked", sha(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        collect()
    else:
        run(int(os.environ["SLURM_ARRAY_TASK_ID"]))
