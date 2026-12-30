"""Select spatial examples without inspecting gene counts.

Only translated, cropped public atlas coordinates and four genes are
exported. Keep sample identifiers, donor, barcodes and absolute positions
in the private cache. Examples carry no inferential weight.
"""

import argparse
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely as sg

from arborst.common import now, readj, require, sha, writej

from . import atlas, groups, local, regions, replay
from . import sources as src

DIR = src.CACHE / "examples"
SIDE = 160
GENES = ["ADRA2B", "CCL26", "SELE", "LEPR"]


def candidates(r):
    c = replay.cells(r["sid"])
    u = groups.overlap(groups.group_rows(c, groups.Design()))
    if u is None:
        return []
    endo = c.broad == "BEC"
    centers = c[endo].groupby("g4")[["x", "y"]].mean()
    pairs = local.match(u, centers, "500")
    if pairs is None:
        return []
    tcell = (c.broad == "T") & (c.gap_um <= 10)
    mural = (c.broad == "Pericyte") & (c.gap_um <= 15)
    fibro = (c.fine == regions.P["fibroblast"]) & (c.gap_um <= 15) & (c.depth > 0) & (c.depth <= 400)
    core = c[endo | tcell | mural | fibro]
    delta = core[["x", "y"]].to_numpy() - centers.loc[core.g4].to_numpy()
    span = pd.Series(np.abs(delta).max(axis=1), index=core.index).groupby(core.g4).max()
    have = set(c.g4[mural]) & set(c.g4[fibro]) & set(span.index[span < SIDE / 2 - 6])
    out = []
    for _, p in pairs.groupby("stratum"):
        if p.separation.iloc[0] < SIDE * np.sqrt(2) or not set(p.index) <= have:
            continue
        a, b = p.index[p.high][0], p.index[~p.high][0]
        size = int(p["size"].min())
        out.append(
            {
                "sid": r["sid"],
                "donor": r["donor"],
                "rich": int(a),
                "free": int(b),
                "size": "2–3" if size < 4 else "4–7" if size < 8 else "8+",
                "distance": float(p.separation.iloc[0]),
            }
        )
    return out


def shortlist():
    cases = [
        v for r in atlas.rows() if r["reason"] == "eligible" for v in readj(DIR / f"{r['sid']}.json")
    ]
    keep = []
    used = set()
    for name in ("8+", "4–7", "2–3"):
        options = [z for z in cases if z["size"] == name and z["donor"] not in used]
        if not options:
            continue
        med = np.median([z["distance"] for z in options])
        choice = min(options, key=lambda v: (abs(v["distance"] - med), v["sid"], v["rich"]))
        used.add(choice["donor"])
        keep.append(choice | {"available": len(options)})
    require(keep, "No compatible pairs")
    return sorted(keep, key=lambda v: ("4–7", "2–3", "8+").index(v["size"])), len(cases)


def molecules(r, c):
    # Check every displayed gene against the same matrix before selecting the crop.
    p = regions.checked(src.path(r["bundle"], src.TX), readj(src.STORE / "transcripts.json"))
    cols = ["cell_id", "x_location", "y_location", "feature_name", "overlaps_nucleus", "qv"]
    tx = pq.read_table(
        p, columns=cols, filters=[("qv", ">=", 20), ("feature_name", "in", GENES)], use_threads=False
    ).to_pandas()
    tx = tx[tx.cell_id.isin(c.cell_id)]
    totals = (
        tx.groupby(["cell_id", "feature_name"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=c.cell_id, columns=GENES, fill_value=0)
    )
    require(np.array_equal(totals.to_numpy(), c[GENES].to_numpy()), "Molecule display mismatch")
    return tx


def view(c, g, mol, group):
    own = c.g4 == group
    b = (c.broad == "BEC") & own
    t = (c.broad == "T") & own & (c.gap_um <= 10)
    f = (c.fine == regions.P["fibroblast"]) & own & (c.gap_um <= 15) & (c.depth > 0) & (c.depth <= 400)
    mural = (c.broad == "Pericyte") & own & (c.gap_um <= 15)
    ven = b & c.fine.isin(regions.P["venular"]) & (c.depth > 0) & (c.depth <= 400)
    xy = c[["x", "y"]].to_numpy(float)
    offset = xy[b].mean(0) - SIDE / 2
    clip = sg.box(*offset, *(offset + SIDE))
    selected = np.flatnonzero(sg.intersects(g, clip))
    clipped = sg.intersection(g[selected], clip)
    selected_set = set(selected)
    require(set(c.index[b | t | f | mural]) <= selected_set, "Central cells missing")

    def encode(row):
        if b[row]:
            return "v" if ven[row] else "b"
        if t[row]:
            return "t"
        if f[row]:
            return "f"
        if mural[row]:
            return "m"
        return {"T": "T", "F1": "F", "Pericyte": "M", "BEC": "B"}.get(c.broad[row], "x")

    shapes = {}
    for i, shape in zip(selected, clipped, strict=True):
        for poly in sg.get_parts(shape):
            if poly.geom_type != "Polygon" or poly.is_empty or poly.area < 0.5:
                continue
            path = np.asarray(poly.simplify(0.22).exterior.coords)[:-1, :2] - offset
            points = np.rint(10 * path).astype(int)
            require(points.min() >= 0 and points.max() <= 10 * SIDE, "Invalid crop")
            shapes.setdefault(encode(i), []).append(points.ravel().tolist())
    z = mol[mol.cell_id.isin(c.cell_id.iloc[selected])]
    pos = z[["x_location", "y_location"]].to_numpy(float) - offset
    owners = pd.Index(c.cell_id).get_indexer(z.cell_id)
    require((owners >= 0).all(), "Unknown transcript assignment")
    spots = []
    for i in np.flatnonzero(((pos >= 0) & (pos < SIDE)).all(1)):
        row = z.iloc[i]
        spots.append(
            [
                *np.rint(10 * pos[i]).astype(int).tolist(),
                GENES.index(row.feature_name),
                int(row.overlaps_nucleus),
                encode(owners[i]),
            ]
        )
    require(
        int(t.sum()) == int(c.t4[b].iloc[0]) and int(b.sum()) == int(c.n4[b].iloc[0]),
        "Wrong group endpoints",
    )
    return {
        "blood": int(b.sum()),
        "venular": int(ven.sum()),
        "t": int(t.sum()),
        "f1": int(f.sum()),
        "mural": int(mural.sum()),
        "shapes": shapes,
        "spots": spots,
    }


def export():
    examples, n = shortlist()
    require(readj(DIR / "selected.json") == examples, "Changed example selection")
    out = []
    for pair in examples:
        sid = pair["sid"]
        r = next(rec for rec in atlas.rows() if rec["sid"] == sid)
        c = replay.cells(sid, ["cell_id"])
        tx = molecules(r, c)
        p = regions.checked(src.path(r["bundle"], src.POLYS), readj(src.STORE / "regions.json"))
        outlines, _ = regions.polies(
            pd.read_parquet(p, columns=["cell_id", "label_id", "vertex_x", "vertex_y"])
        )
        g = outlines.loc[c.cell_id].to_numpy()
        views = {k: view(c, g, tx, pair[k]) for k in ("rich", "free")}
        require(views["free"]["t"] == 0 and views["rich"]["t"] >= views["rich"]["blood"], "Bad pair")
        print(
            pair["size"],
            pair["available"],
            round(pair["distance"], 1),
            *[len(v["spots"]) for v in views.values()],
        )
        out.append({"band": pair["size"], "distance": round(pair["distance"], 1), **views})
    writej(src.OUT / "views.json", {"side": SIDE, "scale": 10, "genes": GENES, "views": out})
    writej(
        src.LOG / "views.json",
        {
            "date": now(),
            "collection": os.getenv("SLURM_JOB_ID"),
            "input": sha(DIR / "selected.json"),
            "data": sha(src.OUT / "views.json"),
            "candidates": n,
            "examples": len(out),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    local.verify()
    if args.export:
        export()
    elif args.collect:
        choices, n = shortlist()
        writej(DIR / "selected.json", choices)
        print(n, "candidates", len(choices), "bands", [x["size"] for x in choices])
    else:
        rows = [r for r in atlas.rows() if r["reason"] == "eligible"]
        for r in rows[int(os.environ["SLURM_ARRAY_TASK_ID"]) :: 8]:
            data = candidates(r)
            writej(DIR / f"{r['sid']}.json", data)
            print(r["sid"], len(data), flush=True)
