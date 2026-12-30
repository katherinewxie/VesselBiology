"""Mask-defined T-neighbor composition with a conditional local positioning reference."""

import numpy as np
import pandas as pd

from arborst.common import readj, require, tsv

from ..core import CACHE, OUT, SAMPLES
from ..response.interfaces import masks
from .base import HERE, RESULTS, WORK, bands, fields, sample, save
from .data import load

P = readj(HERE / "challenge.json")
CASES = [
    "primary",
    "tight",
    "loose",
    "T_only",
    "CD8",
    "T_noM",
    "guard",
    "location",
    "fine",
    "broad",
    "size",
    "omit_edge",
    "four",
    "multi",
]
BASE = ["tumor", "myeloid", "cycling", "CCR2", "blood", "M_Ccl3", "IFN_cycle"]
NAMES = BASE + ["both", "M_only", "tumor_only", "neither", "Ccr2_cycle"]


def touched(src, dst, count, ids, minimum):
    inside = ids[src] & ids[dst] & (count >= minimum)
    u, v = src[inside], dst[inside]
    degree = np.bincount(np.r_[u, v], minlength=len(ids))
    return np.r_[u, v], np.r_[v, u], degree


def labels(a, case):
    g = a.groups("guard" if case == "guard" else "main")
    m, t = g["myeloid"], g["tumor"]
    anchor = g[{"T_only": "T", "T_noM": "T_noM", "CD8": "CD8_T"}.get(case, "has_T")]
    mask = [
        t,
        m,
        t & a.pos["division"],
        m & a.pos["Ccr2"],
        a.c.source.to_numpy(),
        m & (a.x[:, a.genes.get_loc("Ccl3")].toarray().ravel() > 0),
        t & a.pos["joint"],
    ]
    z = np.sum(np.column_stack(mask) * 2 ** np.arange(len(mask)), axis=1).astype(np.uint8)
    return anchor, g["has_T"], z


def onsets(b):
    t, m, c, r, h, f, v = [(b & (1 << i)) != 0 for i in range(len(BASE))]
    return [t, m, c, r, h, f, v, t & m, m & ~t, t & ~m, ~t & ~m, c & r]


def randomized(pop, observed, group, flags, rng, reps):
    """Each column draws a subset without replacement, retaining shared partners."""
    # The distinct, touched targets in each stratum get a random prefix of a
    # permutation of all its possible partners. Copy the complete label vector.
    n = int(group.max() + 1)
    order = pop[np.argsort(group[pop], kind="stable")]
    size = np.bincount(group[pop], minlength=n)
    start = np.cumsum(size) - size
    obs = group[observed]
    ix = np.argsort(obs, kind="stable")
    q = np.bincount(obs, minlength=n)
    offset = np.cumsum(q) - q
    require(np.all(q <= size), "Partners outside exchangeable set")
    simulated = np.empty((len(observed), reps), np.uint8)
    for j in np.flatnonzero(q):
        targets = ix[offset[j] : offset[j] + q[j]]
        values = flags[order[start[j] : start[j] + size[j]]]
        if values.min() == values.max():
            simulated[targets] = values[0]
        else:
            perms = rng.permuted(np.broadcast_to(values, (reps, len(values))), axis=1)
            simulated[targets] = perms[:, : len(targets)].T
    return simulated


def expected(ids, first, other, group, pop, flags):
    """Exact P(any partner with the marker) for each site and joint probabilities."""
    n = int(group.max() + 1)
    count = np.bincount(group[pop], minlength=n)
    bits = [(1 << i) for i in range(len(BASE))] + [3, 12]
    pair = np.column_stack((first, group[other]))
    unique, k = np.unique(pair, axis=0, return_counts=True)
    u, j = unique.T
    result = []
    for bit in bits:
        hits = np.bincount(group[pop], weights=(flags[pop] & bit) > 0, minlength=n)
        miss = np.ones(len(k))
        for i in range(int(k.max())):
            t = k > i
            miss[t] *= np.maximum(count[j[t]] - hits[j[t]] - i, 0) / (count[j[t]] - i)
        p = np.ones(len(ids))
        np.multiply.at(p, u, miss)
        result.append(1 - p)
    t, m, c, r, h, f, v, either, cr = result
    return np.array(
        [t, m, c, r, h, f, v, t + m - either, either - t, either - m, 1 - either, c + r - cr]
    )


def neighbor_masks(n, i, j, labels):
    """Use one byte per site and draw. A neighbor can border several focal sites."""
    order = np.argsort(i)
    a, idx = np.unique(i[order], return_index=True)
    out = np.zeros((n, *labels.shape[1:]), np.uint8)
    out[a] = np.bitwise_or.reduceat(labels[j[order]], idx, axis=0)
    return out


def analyze(a, src, dst, k, case, seed):
    c = a.c
    anchor, excluded, flags = labels(a, case)
    minimum = {"tight": 15, "loose": 1}.get(case, 5)
    use = c.inner.to_numpy() if case == "omit_edge" else c.region.to_numpy()
    i, j, degree = touched(src, dst, k, use, minimum)
    use_anchor = anchor & use
    focal = np.flatnonzero(use_anchor)
    pop = np.flatnonzero(use & ~excluded)
    keep = use_anchor[i] & ~excluded[j]
    lut = np.full(len(c), -1)
    lut[focal] = np.arange(len(focal))
    x, y = lut[i[keep]], j[keep]
    visited, inverse = np.unique(y, return_inverse=True)
    inverse = inverse.reshape(-1)
    require(len(focal) > 0 and len(visited) > 0 and (x >= 0).all(), "T site support")
    dist = a.d[case if case in ("multi", "four") else "base"]
    b = bands(dist)
    width = {"fine": 100, "broad": 400}.get(case, 200)
    strata = [fields(c.x_um, c.y_um, width)]
    if case != "location":
        strata.extend([b, np.searchsorted([0, 3, 6], degree)])
    if case == "size":
        strata.append(np.searchsorted([50, 80, 120, 180], c.area_um2))
    group = np.unique(np.column_stack(strata), axis=0, return_inverse=True)[1].reshape(-1)
    score = neighbor_masks(len(focal), x, y, flags)
    q = expected(focal, x, y, group, pop, flags)
    observed = onsets(score)
    require(np.all(q >= -1e-10) and np.all(q <= 1 + 1e-10), "Exact reference range")
    rows = []
    reps = P["draws"] if case == "primary" else 0
    if reps:
        simulated = randomized(pop, visited, group, flags, np.random.default_rng(seed), reps)
        trials = onsets(neighbor_masks(len(focal), x, inverse, simulated))
        require(
            np.array_equal(observed[0], np.isin(np.arange(len(focal)), x[(flags[y] & 1) > 0])),
            "Direct adjacency",
        )
    for name, bound in [
        ("all", np.ones(len(c), bool)),
        ("near", b == 0),
        ("middle", b == 1),
        ("outer", b == 2),
        ("distal", b == 3),
        ("beyond25", b > 0),
    ]:
        mask = bound[focal]
        for ix, label in enumerate(NAMES):
            est = q[ix, mask].sum()
            hit = int(observed[ix][mask].sum())
            uncertain = (q[ix, mask] > 1e-9) & (q[ix, mask] < 1 - 1e-9)
            row = {
                "case": case,
                "sides": minimum,
                "marker": label,
                "band": name,
                "n": int(mask.sum()),
                "adjacent": hit,
                "expected": est,
                "exchangeable": uncertain.sum(),
                "pct": 100 * hit / mask.sum() if mask.sum() else None,
                "residual": 100 * (hit - est) / mask.sum() if mask.sum() else None,
            }
            if reps:
                draw = trials[ix][mask].sum(axis=0)
                lo, hi = np.quantile(draw, [0.025, 0.975], method="inverted_cdf")
                require(
                    abs(draw.mean() - est) <= max(0.03, 7 * draw.std() / np.sqrt(reps)),
                    "Permutation arithmetic",
                )
                row.update(draws=reps, low=lo, high=hi)
            rows.append(row)
    return rows


def run(name):
    a = load(name)
    i, j, n, meta = masks(name, a.c)
    x = WORK / name / "edges.npz"
    np.savez_compressed(x, i=i, j=j, n=n)
    rows = []
    for case in CASES:
        rows.extend(analyze(a, i, j, n, case, P["seed"] + SAMPLES.index(name)))
    f = pd.DataFrame(rows)
    p = RESULTS / name / "contacts.tsv"
    tsv(f, p)
    print(
        f.query(
            "case=='primary' and marker in ['tumor','myeloid','both','cycling','CCR2'] and band in ['near','outer','all']"
        )
        .round(2)
        .to_string(index=False)
    )
    src = [
        *a.sources,
        HERE / "challenge.json",
        HERE.parent / "response/interfaces.py",
        HERE.parent / "response/interfaces.json",
        HERE.parent / "native.py",
        OUT / "verification.json",
        OUT / name / "evidence.json",
    ]
    save("contacts", [p], src, name, [*a.cache, CACHE / name / "intake.json", x], native=meta)


if __name__ == "__main__":
    run(sample())
