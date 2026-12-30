"""Common-overlap weighting. All observations are from the two sections."""

import numpy as np

from arborst.common import require

from ..response.base import ratio


def overlap(keys, first, areas=None):
    """Match two disjoint subsets without reusing unsupported strata."""
    first = np.asarray(first, bool)
    _, ix = np.unique(np.column_stack(keys), axis=0, return_inverse=True)
    ix = ix.reshape(-1)
    n = np.bincount(ix)
    n1 = np.bincount(ix[first], minlength=len(n))
    n0 = n - n1
    good = (n1 > 0) & (n0 > 0)
    selected = good[ix]
    if not np.any(selected):
        return None
    sid = np.cumsum(good)[ix[selected]] - 1
    a, b = n1[good], n0[good]
    w = a * b / (a + b)
    if areas is not None:
        block = np.asarray(areas)[selected]
        group = np.full(good.sum(), -1, dtype="i8")
        group[sid] = block
        require(np.array_equal(group[sid], block), "Stratum crosses omission boundary")
    else:
        group = np.arange(len(a))
    return {
        "used": selected,
        "side": first[selected],
        "id": sid,
        "one": a,
        "zero": b,
        "weight": w,
        "block": group,
    }


def by_stratum(keys, first, vals, exposure, blocks):
    obs = overlap(keys, first, blocks)
    if obs is None:
        return None
    y = vals[obs["used"]]
    den = exposure[obs["used"]]
    arms = []
    for cond in (obs["side"], ~obs["side"]):
        count = np.zeros((len(obs["weight"]), y.shape[1]))
        z = np.zeros_like(count)
        np.add.at(count, obs["id"][cond], y[cond])
        np.add.at(z, obs["id"][cond], den[cond])
        require(np.all(z > 0), "Empty exposure in matched stratum")
        arms.append(count / z)
    return obs, *arms


def summarize(obs, a, b, seed=0, reps=0):
    w = obs["weight"]
    size = w.sum()
    require(size > 0, "Match has no support")
    left = w @ a / size
    right = w @ b / size
    _, idx = np.unique(obs["block"], return_inverse=True)
    idx = idx.ravel()
    weight = np.bincount(idx, weights=w)
    sums = np.zeros((len(weight), a.shape[1]))
    np.add.at(sums, idx, (a - b) * w[:, None])
    require(np.allclose(sums.sum(0) / size, left - right, atol=1e-8), "Block identity")
    out = {
        "n_near": int(obs["one"].sum()),
        "n_outer": int(obs["zero"].sum()),
        "strata": len(w),
        "blocks": len(weight),
        "ess_near": size**2 / (w**2 / obs["one"]).sum(),
        "ess_outer": size**2 / (w**2 / obs["zero"]).sum(),
        "near": left,
        "outer": right,
        "delta": left - right,
        "major_share": weight.max() / size,
    }
    draw = None
    if len(weight) > 1:
        skip = ratio(sums.sum(0) - sums, size - weight[:, None])
        out.update(drop_min=skip.min(0), drop_max=skip.max(0))
        if reps:
            n = len(weight)
            g = np.random.default_rng(seed)
            counts = g.multinomial(n, np.ones(n) / n, size=reps)
            draw = ratio(counts @ sums, (counts @ weight)[:, None])
            lo, hi = np.quantile(draw, [0.025, 0.975], axis=0)
            out.update(lo=lo, hi=hi)
    return out, draw
