"""Post-screen assessment of the Igf2bp1 signal and competing tumor states."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

from arborst.common import require, tsv

from .base import BASE, HERE, SAMPLES, SEED, WORK, columns, finish, per10k, previous, ratio, rowsums
from .location import EXTRA, flatten, guarded, paired, stratum
from .robust import KEYS, prepare

PROGRAMS = [
    "division",
    "synthesis",
    "IFN",
    "glycolysis_hypoxia",
    "ERK_feedback",
    "processing",
    "survival",
    "apoptosis",
    "stress",
    "chemo_T",
    "cytotoxic",
]
LEADS = list(dict.fromkeys([*EXTRA, *PROGRAMS]))
NEAR = [
    "division",
    "IFN",
    "synthesis",
    "Ccl2",
    "Igf2bp1",
    "glycolysis_hypoxia",
    "Ngf",
    "Mki67",
    "Cd274",
    "Axl",
]


def characterize(name):
    c, y, seen, masks, _area, x, g = prepare(name)
    ref, paths = guarded(name, c)
    lib = c.depth.to_numpy(dtype=int)
    roi = c.region.to_numpy()
    ix = masks["tumor"] & roi
    depth = np.maximum(1, lib)
    genes = {k: y[:, i] for i, k in enumerate(KEYS)}
    for k in EXTRA:
        if k not in genes:
            genes[k] = x[:, columns(g, [k])].toarray().ravel()
    matrix = np.column_stack([genes[k] for k in LEADS]).astype("i8")
    ig = genes["Igf2bp1"]
    fov = (c.row.to_numpy() // 32) * 1000 + (c.col.to_numpy() // 32)
    tag = {k: (genes[k] >= 3) & (seen[:, KEYS.index(k)] >= 2) for k in ["division", "IFN", "synthesis"]}
    ymain = np.column_stack([genes[k] for k in NEAR])
    xyz = c[["x_um", "y_um"]].to_numpy(dtype=float)
    t_dist = cKDTree(xyz[masks["has_T"] & roi]).query(xyz[ix])[0]
    inside = xyz[ix]
    nbr = cKDTree(inside)
    links = nbr.sparse_distance_matrix(nbr, 50, output_type="coo_matrix")
    far = links.data > 10
    conn = sparse.csr_matrix((np.ones(far.sum()), (links.row[far], links.col[far])), shape=links.shape)
    near_values = per10k(conn @ ymain[ix], np.maximum(1, conn @ lib[ix])[:, None])
    vals = np.column_stack(
        [
            per10k(ymain[ix], depth[ix, None]),
            lib[ix],
            c.area_um2.to_numpy()[ix],
            *[tag[k][ix] * 100 for k in tag],
            100 * (ig[ix] >= 1),
            t_dist <= 50,
            near_values,
        ]
    )
    names = [
        *NEAR,
        "depth",
        "area_um2",
        *[k + "_pct" for k in tag],
        "Igf2bp1_pct",
        "T_near",
        *["neighbor_" + k for k in NEAR],
    ]
    stats = []
    measures = []
    many = (conn @ lib[ix]) >= 500
    for label, hit in [
        ("Igf2bp1", ig > 0),
        ("Igf2bp1_two", ig >= 2),
        ("IFN", tag["IFN"]),
        ("Ccl2", genes["Ccl2"] >= 3),
        ("division", tag["division"]),
    ]:
        selected = many.copy()
        if label == "Igf2bp1_two":
            selected &= ig[ix] != 1
        for width, shift, byarea in [
            (200, False, False),
            (200, True, False),
            (400, False, False),
            (200, False, True),
        ]:
            prim = (width, shift, byarea) == (200, False, False)
            info = paired(
                hit[ix][selected],
                stratum(c, width, byarea, shift)[ix][selected],
                vals[selected],
                fov[ix][selected],
                seed=SEED + 12,
                perm=999 if prim else 0,
            )
            stats.extend(
                flatten(info, names, sample=name, exposure=label, width=width, offset=shift, size=byarea)
            )
    groups = {
        "tumor": ix,
        "all": roi,
        "guard": ref == "tumor",
        "concordant": ix & (ref == "tumor"),
        "guard_myeloid": ref == "myeloid",
        "myeloid": masks["myeloid"] & roi,
        "other": c.main.to_numpy() & ~roi,
        "inner": ix & c.inner.to_numpy(),
        "no_strip": ix & c.no_strip.to_numpy(),
        "alternate": c.alternate.to_numpy() & masks["tumor"],
        "tight": (c.tight.to_numpy() == "tumor") & roi,
        "second_gate": (c.panel_b.to_numpy() == "tumor") & roi,
        "second_both": (c.panel_b.to_numpy() == "tumor") & c.alternate.to_numpy(),
    }
    strata = {
        "all": np.ones(len(c), bool),
        "no_division": genes["division"] == 0,
        "low_division": (genes["division"] > 0) & (genes["division"] < 5),
        "high_division": genes["division"] >= 5,
        "inactive": ~tag["division"] & ~tag["synthesis"],
        "dividing": tag["division"],
        "IFN": tag["IFN"],
        "no_IFN": ~tag["IFN"],
        "double": tag["IFN"] & tag["division"],
        "ig_detected": ig > 0,
        "ig_undetected": ig == 0,
        "ig_two": ig >= 2,
        "ig_one": ig == 1,
    }
    for group, pool in groups.items():
        for rule, keep in strata.items():
            if group not in ("tumor", "concordant", "guard") and rule != "all":
                continue
            u = pool & keep
            if not u.any():
                continue
            q = matrix[u]
            counts = q.sum(axis=0)
            detected = (q > 0).sum(axis=0)
            many = (q >= 2).sum(axis=0)
            idx, totals = rowsums(q, fov[u])
            for i, k in enumerate(LEADS):
                measures.append(
                    {
                        "sample": name,
                        "group": group,
                        "subset": rule,
                        "marker": k,
                        "n": u.sum(),
                        "genic": lib[u].sum(),
                        "count": counts[i],
                        "detected": detected[i],
                        "two": many[i],
                        "rate": 1e4 * counts[i] / lib[u].sum(),
                        "pct": 100 * detected[i] / u.sum(),
                        "blocks": len(idx),
                        "positive_blocks": (totals[:, i] > 0).sum(),
                    }
                )
    # Hold observed RNA yield and marker counts fixed. The slices remain unpaired.
    binned = {
        "depth": np.digitize(lib, [0, 50, *range(100, 1501, 50), 1750, 2000, 2500, 3000]),
        "division": np.digitize(genes["division"], [1, 2, 3, 5, 8, 12, 20, 35]),
        "synthesis": np.digitize(genes["synthesis"], [1, 2, 4, 7, 12]),
        "size": np.digitize(c.area_um2.to_numpy(), [40, 60, 80, 100, 130, 170, 220]),
        "interferon": np.digitize(genes["IFN"], [1, 3, 6, 10]),
        "stress": np.digitize(genes["glycolysis_hypoxia"], [1, 3, 6, 10, 20]),
    }
    controls = []
    for group in ("tumor", "concordant"):
        for label, keys in [
            ("depth", ["depth"]),
            ("cycle", ["depth", "division", "synthesis"]),
            ("size", ["depth", "division", "synthesis", "size"]),
            ("IFN", ["depth", "division", "synthesis", "interferon"]),
            ("stress", ["depth", "division", "synthesis", "stress"]),
        ]:
            use = groups[group]
            z = np.zeros(len(c), np.int64)
            for key in keys:
                z = 100 * z + binned[key]
            a = np.column_stack([np.ones(len(c), "i8"), lib, matrix, matrix > 0])
            ki, ag = rowsums(a[use], z[use])
            controls.append(((group, label), pd.DataFrame(ag, index=ki)))
    return stats, measures, dict(controls), paths


def standardize(a, b):
    result = []
    for key in a:
        common = a[key].index.intersection(b[key].index)
        aa, bb = a[key].loc[common].to_numpy(), b[key].loc[common].to_numpy()
        select = (aa[:, 0] >= 3) & (bb[:, 0] >= 3)
        s, r = aa[select], bb[select]
        mass = 1 / (1 / s[:, 0] + 1 / r[:, 0])
        require(len(s) > 0, "No common cycle/depth bins")
        w = mass / mass.sum()
        for sample, source, d in zip(SAMPLES, [a, b], [s, r], strict=True):
            n = d[:, 0]
            counts = d[:, 2 : 2 + len(LEADS)]
            freq = d[:, 2 + len(LEADS) :]
            rates = w @ per10k(counts, d[:, 1, None])
            pct = 100 * w @ (freq / n[:, None])
            for i, k in enumerate(LEADS):
                result.append(
                    {
                        "sample": sample,
                        "group": key[0],
                        "controls": key[1],
                        "marker": k,
                        "kept": n.sum(),
                        "total": source[key].iloc[:, 0].sum(),
                        "bins": len(n),
                        "effective": 1 / np.sum(w**2 / n),
                        "balanced_depth": w @ (d[:, 1] / n),
                        "rate": rates[i],
                        "pct": pct[i],
                    }
                )
    return result


def rank():
    parts = []
    for name in SAMPLES:
        p = BASE / name / "genes.tsv"
        previous(WORK / name / "expression.json")
        parts.append(pd.read_csv(p, sep="\t").set_index(["group", "gene"]))
    a, b = parts
    require(a.index.equals(b.index), "Full panel not comparable")
    result = a.add_prefix("s_").join(b.add_prefix("r_"))
    result["delta"] = result.r_rate - result.s_rate
    result["fold"] = ratio(result.r_rate, result.s_rate)
    result["screen"] = (result[["s_count", "r_count"]].min(axis=1) >= 20) & (
        result[["s_count", "r_count"]].max(axis=1) >= 500
    )
    result["rank_up"] = (
        result.fold.where(result.screen).groupby(level=0).rank(ascending=False, method="min")
    )
    result["rank_down"] = (
        result.fold.where(result.screen).groupby(level=0).rank(ascending=True, method="min")
    )
    return result.reset_index()


def run():
    stats, measures, bins, paths = [], [], [], []
    for name in SAMPLES:
        result, description, controls, p = characterize(name)
        stats.extend(result)
        measures.extend(description)
        bins.append(controls)
        paths.extend([*p, WORK / name / "cells.json", WORK / name / "expression.json"])
    balance = standardize(*bins)
    genes = rank()
    pairs = pd.DataFrame(stats)
    matched = pd.DataFrame(balance)
    source = pd.DataFrame(measures)
    files = []
    for key, df in [
        ("candidate", source),
        ("cycle_match", matched),
        ("candidate_local", pairs),
        ("screen", genes),
    ]:
        path = BASE / (key + ".tsv")
        tsv(df, path)
        files.append(path)
    print(
        genes.query("group=='tumor' and rank_up<=5")[
            ["gene", "s_count", "r_count", "fold", "rank_up"]
        ].round(2)
    )
    print(matched.query("group=='tumor' and marker=='Igf2bp1'").round(3).to_string(index=False))
    print(
        pairs.query(
            "exposure=='Igf2bp1' and permutations>0 and marker in ['division','IFN','Ccl2','Mki67']"
        )
        .round(3)
        .to_string(index=False)
    )
    finish(
        WORK / "leads.json",
        files,
        [
            *paths,
            Path(__file__),
            HERE / "discovery.json",
            HERE / "location.py",
            HERE / "robust.py",
            HERE / "base.py",
            HERE / "expression.py",
        ],
        screen=len(genes),
    )


if __name__ == "__main__":
    run()
