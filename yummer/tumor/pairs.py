"""One-to-one overlap diagnostics. Infer the assignment without vascular information."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist

from arborst.common import require, sha, tsv, writej

from .domains import HERE, read_masks
from .equalize import ADDED
from .matrices import MAIN, O, T
from .spatial import TARGETS

FEATURES = list(ADDED["calipers"])
SCENARIOS = {
    "location": (1, 1.0, False),
    "signal": (2, 1.0, False),
    "density": (3, 1.0, False),
    "composition": (5, 1.0, False),
    "rna": (6, 1.0, False),
    "strict": (6, 0.75, False),
    "no_strip": (5, 1.0, True),
    "rna_no_strip": (6, 1.0, True),
}


def match(a, b):
    """Maximum number of admissible pairs. Minimize distance among equal-sized assignments."""
    require(a.shape[1] == b.shape[1] and np.isfinite(a).all() and np.isfinite(b).all(), "Match input")
    ok = cdist(a, b, "chebyshev") <= 1 + 1e-12
    score = cdist(a, b, "sqeuclidean")
    size = (1 + min(len(a), len(b))) * (a.shape[1] + 1)
    left, right = linear_sum_assignment(np.where(ok, score, size))
    usable = ok[left, right]
    ref = maximum_bipartite_matching(csr_matrix(ok), "column")
    require(usable.sum() == (ref >= 0).sum(), "Nonmaximal pairing")
    return left[usable], right[usable], score[left[usable], right[usable]]


def bright(name):
    mask = read_masks(name)["main"]
    with np.load(T / name / "bright.npz") as f:
        stripe = f["drop"]
    y, x = np.nonzero(mask & stripe)
    return set(zip(y // 8, x // 8, strict=True))


def evaluate(frames, scenario):
    p, shrink, omit = SCENARIOS[scenario]
    dims = FEATURES[:p]
    calipers = np.array([ADDED["calipers"][v] for v in dims]) * shrink
    d = [t.loc[~t.near_strip].copy() if omit else t.copy() for t in frames]
    i, j, z = match(*[t[dims].to_numpy() / calipers for t in d])
    sides = [d[0].iloc[i], d[1].iloc[j]]
    ledger = pd.DataFrame({"scenario": scenario, "rank": np.arange(len(i)), "cost": z})
    meta = {"scenario": scenario, "pairs": len(i), "support": len(i) >= 10}
    for k, sel in zip(["s", "r"], sides, strict=True):
        for key in ["row", "col", "area", "near_strip", *FEATURES, *TARGETS]:
            ledger[k + "_" + key] = sel[key].to_numpy()
        meta[k + "_area"] = sel.area.sum() * 1e-6
        meta[k + "_blocks"] = len(set(zip(sel.row // 4, sel.col // 4, strict=True)))
        for metric in FEATURES + TARGETS:
            meta[k + "_" + metric] = sel[metric].mean()
    if len(i):
        for key, c in zip(dims, calipers, strict=True):
            require(np.max(abs(ledger["s_" + key] - ledger["r_" + key])) <= c + 1e-7, "Caliper")
        for metric in TARGETS:
            diff = ledger["r_" + metric] - ledger["s_" + metric]
            meta[metric + "_delta"] = diff.mean()
            meta[metric + "_median"] = diff.median()
            meta[metric + "_positive"] = int((diff > 0).sum())
            meta[metric + "_tied"] = int((diff == 0).sum())
    return meta, ledger


def run():
    q = pd.read_csv(O / "fields.tsv", sep="\t")
    frames = []
    for name in MAIN:
        t = q.loc[(q["sample"] == name) & q.eligible].copy()
        omit = bright(name)
        t["near_strip"] = [v in omit for v in zip(t.row, t.col, strict=True)]
        frames.append(t)
    rows = []
    links = []
    for key in SCENARIOS:
        row, data = evaluate(frames, key)
        rows.append(row)
        links.append(data)
    table = pd.DataFrame(rows)
    tsv(table, O / "matching.tsv")
    tsv(pd.concat(links, ignore_index=True), O / "pairs.tsv")
    writej(
        O / "pairs.json",
        {
            "code": sha(Path(__file__)),
            "inputs": sha(O / "fields.tsv"),
            "extra": sha(HERE / "checks.json"),
            "files": {p: sha(O / p) for p in ["matching.tsv", "pairs.tsv"]},
            "strip": [sha(T / n / "bright.npz") for n in MAIN],
        },
    )
    print(
        table[
            [
                "scenario",
                "pairs",
                "s_blocks",
                "r_blocks",
                "wall_pct_delta",
                "profile_mm2_delta",
                "multi_pct_delta",
                "multi_mm2_delta",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
