"""Joint cell states at fixed depth, IFN controls and immune access at equal density."""

from __future__ import annotations

import functools
import operator
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from arborst.common import require, tsv

from .base import BASE, HERE, MODULES, SAMPLES, SEED, WORK, columns, finish, per10k, previous, rowsums
from .location import guarded
from .robust import KEYS, logchoose, prepare

DRAWS = 1000
K = [200, 400]
REPS = 30
JOINT = ["division", "IFN"]
STATE = [
    "division",
    "Mki67",
    "synthesis",
    "Ccl2",
    "Ccl7",
    "Axl",
    "Ngf",
    "Igf2bp1",
    "glycolysis_hypoxia",
    "Cd274",
    "chemo_T",
    "processing",
    "IFN",
    "ERK_feedback",
]


def draw(counts, lib, k, rng):
    """Sequential two-color hypergeometric draws give a multivariate draw per cell."""
    remain = lib.copy()
    slots = np.full_like(remain, k)
    require(np.all(lib >= k) and np.all(counts.sum(1) <= lib), "Infeasible draw")
    selected = np.zeros(counts.shape, dtype="i4")
    for j, a in enumerate(counts.T):
        remain -= a
        chosen = a > 0
        selected[chosen, j] = rng.hypergeometric(a[chosen], remain[chosen], slots[chosen])
        slots -= selected[:, j]
    require(np.all(slots >= 0) and np.all(slots <= remain), "Unallocated molecules")
    return selected


def joint_states(read, cut):
    def check(a):
        return (np.count_nonzero(a, axis=1) >= 2) & (a.sum(axis=1) >= 3)

    a, b = check(read[:, :cut]), check(read[:, cut:])
    return np.column_stack([a, b, a & b])


def overlap(name, subsets, x, genes, lib):
    targets = functools.reduce(operator.iadd, [MODULES[k] for k in JOINT], [])
    cut = len(MODULES[JOINT[0]])
    a = x[:, columns(genes, targets)].toarray()
    idx = subsets["tumor"]
    rng = np.random.default_rng(SEED + 400 + SAMPLES.index(name))
    out = []
    for k in [0, *K]:
        use = idx & (lib >= k)
        pop = a[use]
        mask = {label: ok[use] for label, ok in subsets.items()}
        require(all(sel.any() for sel in mask.values()), "Empty joint subset")
        for i in range(REPS if k else 1):
            z = joint_states(draw(pop, lib[use], k, rng) if k else pop, cut)
            for label, sel in mask.items():
                n, d, b = z[sel].sum(axis=0)
                out.append(
                    {
                        "sample": name,
                        "group": label,
                        "depth": k,
                        "draw": i,
                        "n": int(sel.sum()),
                        "division": n,
                        "interferon": d,
                        "both": b,
                        "both_pct": 100 * b / sel.sum(),
                        "div_given_ifn": 100 * b / d if d else None,
                    }
                )
    return out


def coverage(n, counts, take):
    """Probability at least one in range when taking a subset of observed landmarks."""
    require(0 < take <= n and np.all((counts >= 0) & (counts <= n)), "Invalid thinning")
    return np.clip(-np.expm1(logchoose(n - counts, take) - logchoose(n, take)), 0, 1)


def reach(data):
    res = []
    for label in data[0]["landmarks"]:
        n = [len(s["landmarks"][label]) for s in data]
        for unit in ["area", "origins"]:
            den = [s["area"] if unit == "area" else s["eligible"][label].sum() for s in data]
            rate = min(n[j] / den[j] for j in (0, 1))
            for j, (name, side) in enumerate(zip(SAMPLES, data, strict=True)):
                landmarks = side["landmarks"][label]
                size = n[j]
                take = round(den[j] * rate)
                rng = np.random.default_rng(SEED + 500 + j)
                if take < size:
                    choice = rng.permuted(np.broadcast_to(np.arange(size), (DRAWS, size)), axis=1)[
                        :, :take
                    ]
                    selected = np.zeros((size, DRAWS), dtype=np.int32)
                    selected[choice, np.arange(DRAWS)[:, None]] = 1
                tree = cKDTree(landmarks)
                # Reference labels and the primary tumor gate can disagree. Exclude any
                # shared anchor from the origins, even when that anchor is later thinned.
                valid = side["eligible"][label]
                inner = side["inner"][valid]
                origins = cKDTree(side["xy"][valid])
                for radius in (20, 25, 50, 100, 150):
                    con = origins.sparse_distance_matrix(tree, radius, output_type="coo_matrix").tocsr()
                    con.data[:] = 1
                    con = con.astype("i4")
                    counts = np.diff(con.indptr)
                    expected = coverage(size, counts, take)
                    observed = counts > 0
                    # Simulate only on origins with at least one possible neighbor.
                    compressed = con[observed]
                    chosen = inner[observed]
                    if take < size:
                        frac = []
                        for b in range(0, DRAWS, 40):
                            a = compressed @ np.ascontiguousarray(selected[:, b : b + 40]) > 0
                            frac.append(np.array([a.sum(0), a[chosen].sum(0)]))
                        touched = np.hstack(frac)
                    for h, (group, mask) in enumerate(
                        [("tumor", np.ones(len(counts), bool)), ("inner_tumor", inner)]
                    ):
                        m = mask.sum()
                        p = observed[mask].mean()
                        mu = expected[mask].mean()
                        if take < size:
                            props = touched[h] / m
                            a, b = np.quantile(props, [0.025, 0.975])
                            require(
                                abs(props.mean() - mu) < (6 * props.std() / np.sqrt(DRAWS) + 1e-7),
                                "Thinning drift",
                            )
                        else:
                            a = b = p
                        res.append(
                            {
                                "sample": name,
                                "landmark": label,
                                "origins": group,
                                "n": m,
                                "unit": unit,
                                "per_mm2": size / side["area"],
                                "sites": size,
                                "retain": take,
                                "radius": radius,
                                "measured": p,
                                "expected": mu,
                                "lo": a,
                                "hi": b,
                                "draws": DRAWS if take < size else 0,
                            }
                        )
    return pd.DataFrame(res)


def prep(name):
    c, y, _, sel, area, x, genes = prepare(name)
    labels, files = guarded(name, c)
    roi = c.region.to_numpy()
    main = roi & sel["tumor"]
    lib = c.depth.to_numpy().astype(np.int64)
    xy = c[["x_um", "y_um"]].to_numpy(dtype=float)
    t = roi & sel["has_T"]
    near = cKDTree(xy[t]).query(xy)[0] <= 50
    masks = {
        "tumor": main,
        "concordant": main & (labels == "tumor"),
        "inner": main & c.inner.to_numpy(),
        "near": main & near,
        "far": main & ~near,
        "tight": main & (c.tight.to_numpy() == "tumor"),
    }
    nonimmune = (
        ~c.has_T & ~c.has_NK & ~c.has_B & ~c.has_myeloid & ~c.has_stromal & ~c.has_endothelial
    ).to_numpy()
    require(np.array_equal(main, main & nonimmune), "Exclusive marker requirement")
    joint = overlap(name, masks, x, genes, lib)
    programs = {k: y[:, KEYS.index(k)] for k in STATE if k in KEYS}
    programs["Igf2bp1"] = x[:, columns(genes, ["Igf2bp1"])].toarray().ravel()
    xx = np.column_stack([np.ones(len(c), dtype=np.int64), lib, *[programs[k] for k in STATE]])
    # Exact support within bins, independent of response labels.
    depth = np.digitize(lib, [0, 50, *range(100, 1501, 50), 1750, 2000, 2500, 3000])
    ifn = np.minimum(programs["IFN"].astype(int), 20)
    density = np.digitize(c.area_um2.to_numpy(), [50, 80, 120, 180])
    count = np.digitize(programs["glycolysis_hypoxia"], [1, 3, 6, 10, 20])
    distance = np.digitize(c.wall_um.to_numpy(), [25, 50, 100, 200])
    bins = {}
    for group in ("tumor", "concordant"):
        for control, features in {
            "depth_IFN": [depth, ifn],
            "depth_IFN_size": [depth, ifn, density],
            "depth_IFN_metabolism": [depth, ifn, count],
            "depth_IFN_wall": [depth, ifn, distance],
            "depth_metabolism_wall": [depth, count, distance],
        }.items():
            stratum = np.zeros(len(c), np.int64)
            for z in features:
                stratum = 100 * stratum + z
            u = masks[group]
            ids, v = rowsums(xx[u], stratum[u])
            bins[group, control] = pd.DataFrame(v, index=ids)
    landmarks = {
        "T_core": t,
        "T_single": roi & sel["T"],
        "T_guard": labels == "T",
        "T_CD8": roi & sel["CD8_T"],
        "myeloid_Ccr2": roi & sel["myeloid"] & (y[:, KEYS.index("Ccr2")] > 0),
    }
    return (
        joint,
        bins,
        {
            "xy": xy[main],
            "area": area.sum() / 1e6,
            "inner": masks["inner"][main],
            "landmarks": {k: xy[u] for k, u in landmarks.items()},
            "eligible": {k: ~u[main] for k, u in landmarks.items()},
        },
        files,
    )


def match(a, b):
    rows = []
    for (group, control), s in a.items():
        r = b[group, control]
        keep = s.index[s[0] >= 3].intersection(r.index[r[0] >= 3])
        left, right = s.loc[keep].values, r.loc[keep].values
        mass = 1 / (1 / left[:, 0] + 1 / right[:, 0])
        require(len(mass) > 0, "Missing IFN overlap")
        w = mass / mass.sum()
        for name, z, total in zip(SAMPLES, (left, right), (s[0].sum(), r[0].sum()), strict=True):
            for marker, rate in zip(STATE, w @ per10k(z[:, 2:], z[:, 1, None]), strict=True):
                rows.append(
                    {
                        "sample": name,
                        "group": group,
                        "control": control,
                        "n": z[:, 0].sum(),
                        "of": total,
                        "bins": len(keep),
                        "effective": 1 / np.sum(w**2 / z[:, 0]),
                        "depth": w @ (z[:, 1] / z[:, 0]),
                        "marker": marker,
                        "rate": rate,
                    }
                )
    return pd.DataFrame(rows)


def run():
    rows, bins, points, inputs = [], [], [], []
    for name in SAMPLES:
        previous(WORK / name / "location.json")
        joint, s, p, files = prep(name)
        rows.extend(joint)
        bins.append(s)
        points.append(p)
        inputs.extend([*files, WORK / name / "cells.json", WORK / name / "location.json"])
    overlap_rows = pd.DataFrame(rows)
    access = reach(points)
    matched = match(*bins)
    outputs = []
    for k, a in {"overlap": overlap_rows, "thinning": access, "ifn_match": matched}.items():
        path = BASE / (k + ".tsv")
        tsv(a, path)
        outputs.append(path)
    print(
        overlap_rows.query("group=='tumor'")
        .groupby(["sample", "depth"])[
            ["n", "division", "interferon", "both", "both_pct", "div_given_ifn"]
        ]
        .mean()
        .round(3)
    )
    print(
        access.query("radius==50 and unit=='area' and origins=='tumor'").round(4).to_string(index=False)
    )
    print(
        matched.query("group=='tumor' and marker in ['division','IFN','Igf2bp1','Ccl2']")
        .pivot(index=["control", "sample"], columns="marker", values="rate")
        .round(2)
    )
    finish(
        WORK / "challenge.json",
        outputs,
        [
            Path(__file__),
            HERE / "base.py",
            HERE / "robust.py",
            HERE / "location.py",
            HERE / "expression.py",
            HERE / "challenge.json",
            HERE / "plan.json",
            *inputs,
        ],
        reps=REPS,
        draws=DRAWS,
    )


if __name__ == "__main__":
    run()
