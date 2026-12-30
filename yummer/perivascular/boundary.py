"""Vascular RNA and T sites relative to the analytic territory boundary."""

import numpy as np
import pandas as pd

from arborst.common import readj, require, tsv

from ..core import OUT, SAMPLES
from ..response.base import boundaries, columns
from ..tumor.domains import STEP, depth
from .base import HERE, RESULTS, WORK, blocks, fields, prior, sample, save
from .data import load
from .junction import stratify
from .measure import null_share

P = readj(HERE / "location.json")


def markers(a):
    z = {}
    for k in ("Icam1", "Vcam1", "Sele", "Selp", "Aplnr", "Apln", "Angpt2", "Cxcl9", "Cxcl10"):
        z[k] = a.x[:, a.genes.get_loc(k)].toarray().ravel()
    z.update(CXCL=z["Cxcl9"] + z["Cxcl10"], adhesion=z["Icam1"] + z["Vcam1"] + z["Sele"] + z["Selp"])
    return z


def marker_profiles(name, a, data, frame):
    prof = pd.read_parquet(OUT / name / "base/profiles.parquet")[
        ["local_id", "source_cell_ids"]
    ].explode("source_cell_ids")
    i = pd.Index(a.c.cell_id).get_indexer(prof.source_cell_ids)
    require((i >= 0).all() and a.c.source.to_numpy()[i].all(), "Source order")
    j = prof.local_id.to_numpy() - 1
    for mark, vals in data.items():
        tab = np.bincount(j, weights=vals[i], minlength=len(frame))
        if mark in frame:
            require(np.array_equal(tab, frame[mark]), "Vascular RNA")
        else:
            frame[mark] = tab
    p = frame.iloc[a.d["id"] - 1].reset_index(drop=True)
    rng = np.random.default_rng(P["seed"] + SAMPLES.index(name))
    rows = []
    for case in [
        "primary",
        "interior",
        "all",
        "source_depth",
        "local",
        "outer_ring",
        "within50",
        "four",
        "no_mixed",
    ]:
        ok, idx = stratify(a.c, p, a.d["base"], case)
        for mark in ["Icam1", "Vcam1", "CXCL", "Aplnr"]:
            positive = p[mark].to_numpy() > 0
            for label in ("has_T", "CD8_T", "T_noM", "myeloid"):
                mask = a.groups()[label] & ok
                info = null_share(mask, positive, ok, idx, rng, 2999 if case == "primary" else 0)
                rows.append(dict(case=case, marker=mark, label=label, **info))
    return pd.DataFrame(rows)


def regions(name, a, z):
    c = a.c
    masks, d = boundaries(name)
    y, x = c.row.to_numpy(), c.col.to_numpy()
    s, t = np.indices(d["area"].shape)
    bs = fields(t.ravel() * STEP, s.ravel() * STEP, 800).reshape(t.shape)
    bl = blocks(c)
    require(np.array_equal(bl, bs[y, x]), "Alignment")
    g = a.groups()
    strict = a.x[:, columns(a.genes, ["Pecam1", "Cdh5"])].toarray().min(axis=1) > 0
    rows = []
    for case in ("primary", "panel_b", "tissue", "no_strip", "dual", "no_immune"):
        region = masks[case if case in ("panel_b", "no_strip") else "main"]
        edge = depth(masks[{"panel_b": "panel_b", "tissue": "whole"}.get(case, "main")])
        if case == "primary":
            require(np.array_equal(edge[y, x], c.edge), "Depth changed")
        blood = c.source.to_numpy().copy()
        if case == "dual":
            blood &= strict
        if case == "no_immune":
            blood &= a.x[:, columns(a.genes, ["Ptprc", "Cd68", "Adgre1"])].getnnz(axis=1) == 0
        for cut in [200, 300, 400, 500]:
            for loc, selection in [("boundary", edge <= cut), ("deep", edge > cut)]:
                mask = region & selection
                area = d["area"][mask].sum() * 1e-6
                select = mask[y, x]
                ec = select & blood
                require(area > 0 and ec.any(), "Empty boundary comparison")
                r = {
                    "case": case,
                    "cut_um": cut,
                    "location": loc,
                    "area_mm2": area,
                    "sites": int(select.sum()),
                    "blood": int(ec.sum()),
                    "blocks": len(np.unique(bs[mask])),
                    "blood_yield": c.depth[ec].sum(),
                    "near": int(np.sum(select & (a.d["base"] <= 25))),
                }
                for key in ("has_T", "CD8_T", "T", "T_guard", "T_noM", "myeloid", "CCR2_M", "tumor"):
                    sub = select & g[key]
                    r[key] = sub.sum()
                    r[key + "_mm2"] = r[key] / area
                    r[key + "_near"] = int((sub & (a.d["base"] <= 25)).sum())
                for key, v in z.items():
                    q = v[ec]
                    r[key + "_n"] = int(q.sum())
                    r[key] = 1e4 * q.sum() / r["blood_yield"]
                    r[key + "_pct"] = 100 * (q > 0).mean()
                    r[key + "_percell"] = q.mean()
                for k in ("division", "IFN", "glycolysis_hypoxia", "joint"):
                    sub = g["tumor"] & select
                    r[k] = 100 * a.pos[k][sub].mean()
                    for band, flag in [
                        ("near", a.d["base"] <= 25),
                        ("outer", (a.d["base"] > 50) & (a.d["base"] <= 100)),
                    ]:
                        r[k + "_" + band] = (
                            100 * a.pos[k][sub & flag].mean() if (sub & flag).any() else None
                        )
                        r["tumor_" + band] = (sub & flag).sum()
                rows.append(r)
    return pd.DataFrame(rows)


def run(name):
    a = load(name)
    j = prior("junction", name)
    z = markers(a)
    p = WORK / name / "profile_states.parquet"
    ta = marker_profiles(name, a, z, pd.read_parquet(p))
    td = regions(name, a, z)
    print(
        td.query("case=='primary'")[
            [
                "cut_um",
                "location",
                "area_mm2",
                "blood",
                "Icam1_n",
                "Icam1",
                "CXCL",
                "Aplnr",
                "has_T",
                "has_T_mm2",
                "CD8_T_mm2",
                "division_near",
                "division_outer",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(ta.query("case=='primary' and label=='has_T'").round(2).to_string(index=False))
    f, g = RESULTS / name / "boundary.tsv", RESULTS / name / "attachment.tsv"
    tsv(td, f)
    tsv(ta, g)
    save(
        "boundary",
        [f, g],
        [
            *a.sources,
            j,
            HERE / "junction.py",
            HERE / "measure.py",
            HERE / "location.json",
            HERE.parent / "tumor/domains.py",
        ],
        name,
        [*a.cache, p, OUT / name / "base/profiles.parquet"],
    )


if __name__ == "__main__":
    run(sample())
