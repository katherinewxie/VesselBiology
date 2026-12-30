"""Are between-section changes also apparent within cells or between fields?"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from arborst.common import require

from .base import HERE, SEED, before, div, finish, get_spatial, tab
from .nearness import design
from .spatial import blocks, group_reduce, programs

ANCHORS = ["Rhoj", "Cdc42", "Cdc42ep4", "Efnb2", "Foxc2", "Igf2bp1", "division"]
RULES = {
    "size": "depth area",
    "field": "local depth area wall",
    "tight": "fine narrow area wall",
    "large": "coarse narrow area wall",
    "nuclear": "local depth area wall",
    "interior": "local depth area wall",
    "guard": "local depth area wall",
    "balanced": "local depth area wall state",
}
# Division and Mki67 overlap. Using the same state indicator as a covariate would
# force zero variation. Skip both cases, including the other two state indicators.
CONDITIONED = {"division", "Mki67", "IFN", "glycolysis_hypoxia"}


def single(side, c, g, z, main, field):
    rows = []
    keys, _, basehit = programs(z, g)
    baseline = blocks(c)
    for rule, terms in RULES.items():
        use = main.copy()
        y = basehit
        if rule == "guard":
            use = c.region.to_numpy() & c.guard.eq("tumor").to_numpy()
        if rule in ("interior", "nuclear"):
            _, _, y = programs(z, g, rule)
        h = y[use].astype(int)
        # A coarse 800 um field is always included, to allow block-wise omission.
        strata = np.column_stack([baseline[use]] + [field[t][use] for t in terms.split()])
        labels, ix = np.unique(strata, axis=0, return_inverse=True)
        n = np.bincount(ix)
        require(len(h) == n.sum(), "Bad cells")
        _, tot = group_reduce(ix, h)
        present = tot.sum(axis=0)
        for anchor in ANCHORS:
            if rule == "balanced" and anchor in CONDITIONED:
                continue
            k = keys.get_loc(anchor)
            bi = h[:, k]
            raw = bi @ h
            pos = tot[:, k]
            # H=pos*neg/n is the overlap weight for each stratum. The
            # weighted detection difference is the excess of co-occurrence
            # over its fixed-margin expectation, divided by sum(H).
            _, joint = group_reduce(ix, bi[:, None] * h)
            expected = tot * (pos / n)[:, None]
            mass = pos * (n - pos) / n
            eligible = mass > 0
            if mass.sum() == 0:
                continue
            contributions = joint - expected
            _, b = group_reduce(labels[eligible, 0], np.column_stack([mass, contributions])[eligible])
            omit = b.sum(axis=0)[None, :] - b
            full = b.sum(axis=0)
            delta = div(full[1:], full[0], 100)
            loo = div(omit[:, 1:], omit[:, 0, None], 100)
            raw1 = div(raw, present[k], 100)
            raw0 = div(present - raw, len(h) - present[k], 100)
            pct1 = div((joint * ((n - pos) / n)[:, None]).sum(0), mass.sum(), 100)
            pct0 = div(((tot - joint) * (pos / n)[:, None]).sum(0), mass.sum(), 100)
            require(
                np.allclose(pct1 - pct0, delta) and np.allclose(raw - expected.sum(axis=0), full[1:]),
                "Association identity",
            )
            for j, gene in enumerate(keys):
                if (
                    j == k
                    or {anchor, gene} == {"division", "Mki67"}
                    or rule == "balanced"
                    and gene in CONDITIONED
                ):
                    continue
                rows.append(
                    {
                        "side": side,
                        "rule": rule,
                        "anchor": anchor,
                        "gene": gene,
                        "n": len(h),
                        "anchor_n": present[k],
                        "gene_n": present[j],
                        "joint": raw[j],
                        "expected": expected[:, j].sum(),
                        "raw_pos": raw1[j],
                        "raw_neg": raw0[j],
                        "strata": eligible.sum(),
                        "blocks": len(b),
                        "used": n[eligible].sum(),
                        "anchor_used": pos[eligible].sum(),
                        "overlap": mass.sum(),
                        "positive": pct1[j],
                        "negative": pct0[j],
                        "delta": delta[j],
                        "omit_min": loo[:, j].min(),
                        "omit_max": loo[:, j].max(),
                    }
                )
    return rows


def spearman(a, b):
    if len(a) < 5 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return np.corrcoef(rankdata(a), rankdata(b))[0, 1]


def rank_pairs(side, c, g, z, main):
    """Within 200 um fields, use distinct random halves for the two genes."""
    idx = np.flatnonzero(main)
    keys, y, _ = programs(z, g)
    rng = np.random.default_rng(SEED + 2 * ord(side))
    out = []
    for width in [100, 200, 400]:
        tile = blocks(c, width)[idx]
        tag = rng.integers(2, size=len(tile))
        target = y[idx]
        lib = c.depth.to_numpy()[idx]
        a = np.column_stack([np.ones(len(idx), int), lib, target])
        ids, x = group_reduce(tile, np.hstack([a * (tag[:, None] == j) for j in [0, 1]]))
        x = x.reshape(len(ids), 2, -1)
        ok = x[:, :, 0].min(1) >= 10
        bl = ids[ok] // 1000 * width // 800 * 1000 + ids[ok] % 1000 * width // 800
        ratios = x[ok, :, 2:] / x[ok, :, 1:2]
        pooled = x[ok, :, 2:].sum(axis=1) / x[ok, :, 1:2].sum(axis=1)
        ranks = rankdata(ratios, axis=0)
        ranks = (ranks - ranks.mean(axis=0)) / np.maximum(ranks.std(axis=0), 1e-10)
        cross = ranks[:, 0, :].T @ ranks[:, 1, :] / len(ranks)
        avg = (cross + cross.T) / 2
        for anchor in ANCHORS:
            i = keys.get_loc(anchor)
            for j, gene in enumerate(keys):
                if {anchor, gene} == {"division", "Mki67"}:
                    continue
                both = spearman(pooled[:, i], pooled[:, j])
                out.append(
                    {
                        "side": side,
                        "width": width,
                        "anchor": anchor,
                        "gene": gene,
                        "fields": len(bl),
                        "blocks": len(np.unique(bl)),
                        "cells": x[ok, :, 0].sum(),
                        "pooled": both,
                        "split": avg[i, j],
                        "ab": cross[i, j],
                        "ba": cross[j, i],
                        "anchor_reliability": avg[i, i],
                        "gene_reliability": avg[j, j],
                    }
                )
    return out


def main():
    prereqs = [before("native_" + s, True) for s in "SR"] + [before("nearness")]
    shared = []
    fields = []
    for side in "SR":
        c, g, z = get_spatial(side)
        mask, field, _ = design(c, g, z)
        shared.extend(single(side, c, g, z, mask, field))
        fields.extend(rank_pairs(side, c, g, z, mask))
    d = pd.DataFrame(shared)
    a = pd.DataFrame(fields)
    print(
        d.query("anchor=='Rhoj' & rule=='field'")[
            [
                "side",
                "gene",
                "joint",
                "expected",
                "positive",
                "negative",
                "delta",
                "omit_min",
                "omit_max",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        a.query("anchor=='Rhoj' & width==200")
        .pivot(index="gene", columns="side", values="split")
        .round(3)
    )
    finish(
        "association",
        [tab("codetection", d), tab("field_correlations", a)],
        [Path(__file__), HERE / "nearness.py", HERE / "spatial.py", HERE / "followup.json", *prereqs],
        anchors=ANCHORS,
        rules=RULES,
        unit="within-section descriptive associations. No tests on cells.",
    )


if __name__ == "__main__":
    main()
