"""Profile marker and neighborhood co-occurrence, preserving local opportunity."""

import numpy as np
import pandas as pd

from arborst.common import readj, require, tsv

from ..core import OUT, SAMPLES
from ..response.base import columns, previous
from .base import HERE, RESULTS, WORK, blocks, fields, sample, save
from .data import load
from .matching import by_stratum, summarize
from .measure import null_share
from .mural.base import WORK as MWORK
from .mural.base import stage

P = readj(HERE / "junction.json")
CASES = (
    "primary",
    "unadjusted",
    "source_depth",
    "all",
    "four",
    "outer_ring",
    "within50",
    "interior",
    "local",
    "broad",
    "no_mixed",
)
MURAL = ("mural", "channel", "clean_mural", "exclusive")
ANCHORS = [
    "CXCL",
    "Cxcl9",
    "Cxcl10",
    "both_CXCL",
    "adhesion",
    "Angpt2",
    "Aplnr",
    *MURAL,
    "near_CCR2",
    "near_M",
]


def profiles(name, a):
    c = a.c
    ledger = OUT / name / "base/profiles.parquet"
    frame = pd.read_parquet(ledger)
    f = frame[["local_id", "profile_id", "n_cells", "area_um2", "anchor_y_um", "anchor_x_um"]].copy()
    idx = pd.Index(c.cell_id)
    exploded = frame[["local_id", "source_cell_ids"]].explode("source_cell_ids")
    ix = idx.get_indexer(exploded.source_cell_ids)
    ix_profile = exploded.local_id.to_numpy() - 1
    k = len(frame)
    require(
        ix.min() >= 0
        and c.source.to_numpy()[ix].all()
        and len(np.unique(ix)) == len(ix)
        and np.array_equal(np.bincount(ix_profile), frame.n_cells),
        "Source identity",
    )
    mfile = MWORK / name / "profiles.parquet"
    previous(MWORK / name / "profile.json")
    m = pd.read_parquet(mfile)
    state, _ = stage(name)
    require(np.array_equal(c.cell_id, state.cell_id), "Mural data alignment")
    f["inside"] = f.profile_id.isin(m.profile_id)
    for exclusive in (False, True):
        m10 = m[(m.radius_um == 10) & (m.exclusive == exclusive)].set_index(
            "profile_id", verify_integrity=True
        )
        require(len(m10) == f.inside.sum() and m10.index.isin(f.profile_id).all(), "Profile selection")
        for label in ["mural", "channel", "clean_mural"] if not exclusive else ["exclusive"]:
            f[label] = f.profile_id.map(m10["mural" if exclusive else label]).fillna(0).astype(int)

    def sum_sources(vec):
        return np.bincount(ix_profile, weights=vec[ix], minlength=k).astype("i8")

    f["depth"] = sum_sources(c.depth.to_numpy())
    f["in_region"] = sum_sources(c.region.to_numpy())
    for marker in ("Cxcl9", "Cxcl10", "Aplnr", "Angpt2"):
        f[marker] = sum_sources(a.x[:, columns(a.genes, [marker])].toarray().ravel())
    f["CXCL"] = f.Cxcl9 + f.Cxcl10
    f["both_CXCL"] = np.minimum(f.Cxcl9, f.Cxcl10)
    f["adhesion"] = sum_sources(
        np.asarray(a.x[:, columns(a.genes, ["Vcam1", "Icam1", "Sele", "Selp"])].sum(1)).ravel()
    )
    with np.load(WORK / name / "native.npz") as z:
        f["near_area"] = z["profile_area"][:, 0]
    near = a.d["id"] - 1
    ok = (c.region & ~c.source & ~c.has_endothelial).to_numpy() & (a.d["base"] <= 25)
    g = a.groups()
    for label, mask in {
        "eligible": g["all"],
        "T": g["has_T"],
        "M": g["myeloid"],
        "CCR2": g["CCR2_M"],
        "tumor": g["tumor"],
        "cycle": g["tumor"] & a.pos["division"],
    }.items():
        f["near_" + label] = np.bincount(near[ok & mask], minlength=k)
    cache = [
        ledger,
        mfile,
        MWORK / name / "cells.parquet",
        MWORK / name / "profile.json",
        MWORK / name / "measured.json",
        WORK / name / "native.npz",
    ]
    return f, state, cache


def profile_totals(f):
    results = []
    for label, sub in [
        ("all", f.inside),
        ("multi", f.inside & (f.n_cells >= 2)),
        ("single", f.inside & (f.n_cells == 1)),
        ("four", f.inside & (f.n_cells >= 4)),
    ]:
        for mark in ["all", *ANCHORS]:
            for side in [1] if mark == "all" else [0, 1]:
                use = sub if mark == "all" else sub & ((f[mark] > 0) == side)
                x = f[use]
                row = {
                    "size": label,
                    "marker": mark,
                    "positive": side,
                    "profiles": len(x),
                    "sources": x.n_cells.sum(),
                    "genic": x.depth.sum(),
                    "area": x.area_um2.sum(),
                    "territory": x.near_area.sum(),
                    "eligible": x.near_eligible.sum(),
                    "both": ((x.near_T > 0) & (x.near_M > 0)).sum(),
                    "mixed_size": x.n_cells.median() if len(x) else None,
                }
                for key in [
                    "CXCL",
                    "adhesion",
                    "Aplnr",
                    "Angpt2",
                    "mural",
                    "channel",
                    "near_T",
                    "near_M",
                    "near_CCR2",
                    "near_tumor",
                    "near_cycle",
                ]:
                    row[key] = x[key].sum()
                    row[key + "_present"] = (x[key] > 0).sum()
                results.append(row)
    return pd.DataFrame(results)


def stratify(c, near, distance, case):
    ok = (c.region & ~c.source & ~c.has_endothelial).to_numpy() & near.inside.to_numpy()
    n = near.n_cells.to_numpy()
    ok &= n >= (1 if case == "all" else 4 if case == "four" else 2)
    ok &= distance <= (50 if case == "within50" else 25)
    if case == "outer_ring":
        ok &= distance > 10
    if case == "interior":
        ok &= c.inner.to_numpy()
    if case == "no_mixed":
        ok &= ~c.group.eq("mixed").to_numpy()
    loc = fields(c.x_um, c.y_um, {"local": 200, "broad": 800}.get(case, 400))
    age = np.searchsorted([10, 25], distance)
    count = np.searchsorted([1, 3, 6], n)
    key = (loc * 4 + age) * 4 + count
    if case == "source_depth":
        key = key * 4 + np.searchsorted([250, 500, 900], near.depth.to_numpy() / n)
    if case == "unadjusted":
        key = np.zeros_like(key)
    return ok, key


def analyze(name):
    a = load(name)
    c = a.c
    f, mc, cache = profiles(name, a)
    out = RESULTS / name
    region = f.iloc[a.d["id"] - 1].reset_index(drop=True)
    totals = profile_totals(f)
    tsv(totals, out / "profile_summary.tsv")
    path = WORK / name / "profile_states.parquet"
    f.to_parquet(path, index=False, compression="zstd")
    g = a.groups()
    names = ["has_T", "T", "T_noM", "T_guard", "CD8_T", "myeloid", "CCR2_M"]
    data = np.column_stack([g[k] for k in names])
    signals = ["division", "IFN", "joint", "glycolysis_hypoxia", "Igf2bp1", "Ccl2"]
    tumor = np.column_stack([a.pos[k] for k in signals])
    exposed = []
    contrasts = []
    gen = np.random.default_rng(P["seed"] + SAMPLES.index(name))
    bl = blocks(c)
    for case in CASES:
        ok, idx = stratify(c, region, a.d["base"], case)
        for mark in ANCHORS:
            group = ok.copy()
            if mark in MURAL:
                group &= ~mc.mural.to_numpy()
            if mark in ("near_CCR2", "near_M"):
                group &= ~g["has_myeloid"]
            positive = region[mark].to_numpy() > 0
            if not np.any(group & positive) or not np.any(group & ~positive):
                continue
            for target in ("has_T", "T_noM", "T_guard", "myeloid", "CCR2_M"):
                selected = g[target] & group
                if not selected.any():
                    continue
                reps = (
                    2999
                    if (case == "primary" and mark in ("CXCL", "mural", "Aplnr", "near_CCR2", "near_M"))
                    else 0
                )
                info = null_share(selected, positive, group, idx, gen, reps)
                exposed.append(dict(case=case, mark=mark, label=target, **info))
            if case == "unadjusted":
                continue
            for label, scope, y, cols in [
                ("all", group, data, names),
                ("tumor", group & g["tumor"], tumor, signals),
            ]:
                cond = (
                    idx if label == "all" else idx * 100 + np.minimum(99, c.background.to_numpy() // 250)
                )
                if scope.sum() < 2:
                    continue
                local = by_stratum(
                    [cond[scope]],
                    positive[scope],
                    100 * y[scope].astype(float),
                    np.ones_like(y[scope]),
                    bl[scope],
                )
                if local is None:
                    continue
                res, _ = summarize(*local)
                v = pd.DataFrame({"outcome": cols})
                v["mark"] = mark
                v["group"] = label
                v["case"] = case
                for key, val in res.items():
                    v[
                        {
                            "near": "present",
                            "outer": "absent",
                            "n_near": "n_present",
                            "n_outer": "n_absent",
                        }.get(key, key)
                    ] = val
                if mark in ("near_CCR2", "near_M"):
                    v = v[~v.outcome.isin(["myeloid", "CCR2_M"])]
                contrasts.append(v)
    e = pd.DataFrame(exposed).rename(columns={"near": "next_to_positive", "available": "positive_pool"})
    z = pd.concat(contrasts, ignore_index=True)
    tsv(e, out / "profile_reference.tsv")
    tsv(z, out / "profile_local.tsv")
    print(
        name,
        e.query("case=='primary' and label=='has_T'")[
            ["mark", "n", "next_to_positive", "expected", "null_lo", "null_hi", "overlap_n"]
        ]
        .round(2)
        .to_string(index=False),
    )
    print(
        z.query(
            "case=='primary' and group=='tumor' and mark in ['mural','CXCL','Aplnr'] and outcome in ['division','IFN','glycolysis_hypoxia']"
        )[["mark", "outcome", "n_present", "n_absent", "delta", "drop_min", "drop_max"]]
        .round(3)
        .to_string(index=False)
    )
    save(
        "junction",
        [out / p for p in ("profile_summary.tsv", "profile_reference.tsv", "profile_local.tsv")],
        [
            *a.sources,
            HERE / "junction.json",
            HERE / "mural/base.py",
            HERE / "mural/profiles.py",
            HERE / "mural/plan.json",
            HERE / "measure.py",
            HERE / "matching.py",
        ],
        name,
        [*a.cache, *cache, path],
        anchored=int(f.inside.sum()),
        multicell=int((f.inside & (f.n_cells >= 2)).sum()),
    )


if __name__ == "__main__":
    analyze(sample())
