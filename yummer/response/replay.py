"""Verify cell calls against the vendor matrix and repeat key spatial counts separately."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree, distance

from arborst.common import readj, readtsv, require, sha

from ..tumor.discover import lib as old_library
from ..tumor.matrices import M, O, xenium
from .atlas import ALL, MARKERS
from .base import (
    BASE,
    GATES,
    HERE,
    READOUTS,
    WORK,
    columns,
    finish,
    load_cells,
    matrix,
    previous,
    sample,
)
from .location import UMI


def gates(x, g, c):
    called = {}
    for key, gate in GATES.items():
        counts = x[:, columns(g, gate["genes"].split())]
        anchor = x[:, columns(g, gate["anchor"].split())]
        n = np.asarray(counts.sum(1)).ravel()
        mask = ((counts > 0).getnnz(axis=1) >= 2) & (n >= 3) & ((anchor > 0).getnnz(axis=1) > 0)
        mask &= n * 10000 >= gate["per10k"] * c.depth.to_numpy()
        if key == "NK":
            mask &= ~called["T"]
        require(np.array_equal(mask, c["has_" + key]), "Gate mismatch")
        called[key] = mask
    hits = pd.DataFrame(called)
    label = hits.idxmax(axis=1)
    label[hits.sum(axis=1) == 0] = "other"
    label[hits.sum(axis=1) > 1] = "mixed"
    require(np.array_equal(label, c.group), "Exclusive call mismatch")


def rates(name, c, x, g):
    prior = readj(O / "verification.json")
    exported = O / name / "territory_groups.csv"
    require(sha(exported) == prior["local"][name + "/territory_groups.csv"], "Changed mask export")
    table = pd.read_csv(exported)
    r = table.group.eq("Tumor-rich territory").to_numpy()
    require(
        c.cell_id.equals(table.cell_id) and np.array_equal(r, c.region), "Centroid assignment changed"
    )
    require(sha(O / "localization.tsv") == prior["inputs"]["localization.tsv"], "Changed localization")
    totals = readtsv(O / "localization.tsv").query("region=='main'").set_index("sample")
    require(old_library(x[r], g).sum() == totals.loc[name, "library"], "Territory denominator mismatch")
    out = BASE / name
    raw = readtsv(out / "genes.tsv")
    summaries = readtsv(out / "rates.tsv").query("scenario=='main'")
    lib = c.depth.to_numpy()
    select = {
        "all": r,
        "has_T": r & c.has_T.to_numpy(),
        "has_myeloid": r & c.has_myeloid.to_numpy(),
        "nonimmune": r
        & ~c[["has_T", "has_myeloid", "has_B", "has_NK", "has_stromal", "has_endothelial"]]
        .any(axis=1)
        .to_numpy(),
    }
    for k in raw.group.unique():
        u = select[k] if k in select else r & (c.group.to_numpy() == k)
        a = x[u]
        panel = raw[raw.group == k].set_index("gene").loc[g]
        nums = np.asarray(a.sum(0)).ravel()
        n = len(panel)
        require(
            n == 5006
            and panel.index.is_unique
            and np.array_equal(nums, panel["count"])
            and np.array_equal((a > 0).getnnz(axis=0), panel.detected)
            and (panel.n == u.sum()).all()
            and (panel.genic == lib[u].sum()).all()
            and np.allclose(panel.rate, 1e4 * nums / nums.sum()),
            "Panel totals or detection failure",
        )
        q = summaries[summaries.group == k].set_index("marker")
        require(len(q) == len(READOUTS), "Readout coverage")
        for marker, genes in READOUTS.items():
            value = q.loc[marker]
            require(
                nums[columns(g, genes)].sum() == value["count"]
                and value.genic == nums.sum()
                and value.n == u.sum(),
                "Pooled count mismatch",
            )
    required = set(ALL + MARKERS + ["Cd3e", "Ifng"])
    keys = {k: READOUTS.get(k, [k]) for k in sorted(required)}
    values = {}
    for key, members in keys.items():
        sub = x[:, columns(g, members)]
        count = np.asarray(sub.sum(1)).ravel()
        values[key] = count
        if key in ("division", "IFN"):
            values[key + "_positive"] = ((sub > 0).getnnz(axis=1) >= 2) & (count >= 3)
    return values, len(raw), exported


def figures(name, c, z):
    roi = c.region.to_numpy()
    n = c.depth.to_numpy()
    t = roi & (c.group.to_numpy() == "tumor")
    ts = roi & c.has_T.to_numpy()
    my = roi & (c.group.to_numpy() == "myeloid")
    ccr = my & (z["Ccr2"] > 0)
    a = readtsv(BASE / name / "atlas.tsv").set_index(["row", "col"])
    data = {"cells": roi, "genic": n * roi, "tumor": t, "tumor_genic": t * n, "T": ts, "CCR2": ccr}
    for k in [*MARKERS, "division_positive", "IFN_positive"]:
        data[k] = z[k] * t
    for k in ALL:
        data[k] = z[k] * roi
    b = pd.DataFrame(data, dtype=np.int64)
    b["row"] = np.floor(c.y_um.to_numpy(dtype=float) / 50).astype(int)
    b["col"] = np.floor(c.x_um.to_numpy(dtype=float) / 50).astype(int)
    expected = b[roi].groupby(["row", "col"]).sum()
    require(
        expected.index.isin(a.index).all()
        and a.index.is_unique
        and np.array_equal(a[list(data)].values, expected.reindex(a.index, fill_value=0).values),
        "Atlas totals do not match the matrix",
    )
    d = readtsv(BASE / name / "reach.tsv").query("group=='tumor'")
    xy = c[["x_um", "y_um"]].to_numpy(dtype="f8")
    loc = xy[t]
    recorded = 0
    for key, keep in {
        "T_core": ts,
        "T_single": c.group.eq("T").to_numpy() & roi,
        "myeloid_Ccr2": ccr,
    }.items():
        target = xy[keep]
        nearest = np.concatenate(
            [distance.cdist(loc[i : i + 512], target).min(axis=1) for i in range(0, len(loc), 512)]
        )
        for row in d[d.landmark == key].itertuples():
            require(
                int((nearest <= row.radius).sum()) == row.near
                and len(target) == row.sites
                and len(loc) == row.n
                and np.isclose(np.median(nearest), row.median),
                "Distance failure",
            )
            recorded += 1
    require(recorded == 15, "Missing distances")
    # Re-evaluate the targeted Ccl2 contrast using per-anchor list queries and grouped means.
    ids = np.flatnonzero(my)
    around = cKDTree(loc).query_ball_point(xy[my], 50)
    send = np.flatnonzero(t)
    rows = []
    for i, links in zip(ids, around, strict=True):
        v = send[links]
        v = v[np.linalg.norm(xy[v] - xy[i], axis=1) > 10]
        if len(v) >= 3 and n[v].sum() >= 500:
            rows.append(
                (
                    int(xy[i, 0] // 200),
                    int(xy[i, 1] // 200),
                    np.searchsorted(UMI, n[i], side="right"),
                    int(ccr[i]),
                    1e4 * z["Ccl2"][v].sum() / n[v].sum(),
                )
            )
    q = pd.DataFrame(rows, columns=["x", "y", "depth", "hit", "rate"])
    matched = q.groupby(["x", "y", "depth", "hit"]).rate.agg(["size", "mean"]).unstack().dropna()
    w = 1 / (1 / matched["size"]).sum(axis=1)
    recorded = readtsv(BASE / name / "receptor.tsv").query(
        "group=='myeloid' and view=='neighbor' and permutations>0 and marker=='Ccl2'"
    )
    require(len(recorded) == 1, "Ambiguous ligand comparison")
    row = recorded.iloc[0]
    for hit, key in [(0, "second"), (1, "first")]:
        require(
            np.isclose(np.average(matched["mean"][hit], weights=w), row[key])
            and row["n" + str(hit)] == matched["size"][hit].sum(),
            "Ligand comparison changed",
        )
    both = z["IFN_positive"] & z["division_positive"] & t
    return {
        "bins": len(a),
        "both": int(both.sum()),
        "n": int(roi.sum()),
        "tumor": int(t.sum()),
        "T": int(ts.sum()),
        "myeloid": int(my.sum()),
        "Ccr2": int(ccr.sum()),
        "area": int(a.region.sum()),
        "tissue": int(a.tissue.sum()),
        "total": int(n[roi].sum()),
        "anchors": len(matched),
        "Igf2bp1": int(z["Igf2bp1"][t].sum()),
        "detected": int(np.count_nonzero(z["Igf2bp1"][t])),
    }


def run(name):
    folder = WORK / name
    checks = [folder / (k + ".json") for k in ["cells", "expression", "location", "atlas"]]
    for p in checks:
        previous(p)
    c = load_cells(name)
    cached, obs, g = matrix(name)
    x, meta, genes, hashes = xenium(name, g)
    require(
        c.cell_id.equals(meta.cell_id)
        and obs.equals(meta)
        and len(genes) == 5006
        and (x != cached).nnz == 0
        and np.array_equal(c.depth, meta.transcript_counts),
        "Vendor counts changed",
    )
    del cached
    gates(x, g, c)
    z, ng, exported = rates(name, c, x, g)
    details = figures(name, c, z)
    finish(
        folder / "replay.json",
        [],
        [
            Path(__file__),
            *checks,
            HERE / "plan.json",
            HERE / "base.py",
            HERE / "atlas.py",
            HERE / "location.py",
            HERE.parent / "tumor/discover.py",
            HERE.parent / "tumor/matrices.py",
            O / "verification.json",
            O / "localization.tsv",
            M / name / "receipt.json",
            exported,
        ],
        h5=hashes["cell_feature_matrix.h5"],
        shape=x.shape,
        rows=ng,
        details=details,
    )
    print(
        "Verified vendor H5, assignments, pooled rates, atlas, distances and ligand result",
        name,
        details,
    )


if __name__ == "__main__":
    run(sample())
