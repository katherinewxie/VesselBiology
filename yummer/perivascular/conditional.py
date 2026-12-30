"""Reassess T-site interfaces after fixing vascular or lineage identities."""

import numpy as np
import pandas as pd

from arborst.common import readj, require, tsv

from ..core import SAMPLES
from .base import HERE, RESULTS, WORK, bands, blocks, fields, prior, sample, save
from .contacts import NAMES, expected, labels, neighbor_masks, onsets, randomized, touched
from .data import load

P = readj(HERE / "location.json")


def analyze(name, a, edges):
    c = a.c
    local = blocks(c)
    rng = np.random.default_rng(P["seed"] + SAMPLES.index(name))
    base = c.region.to_numpy()
    vascular = c.source.to_numpy() | c.has_endothelial.to_numpy()
    g = a.groups()
    frame = []
    for case in [
        "primary",
        "T_noM",
        "T_only",
        "guard",
        "CD8",
        "fine",
        "broad",
        "yield",
        "size",
        "core",
        "noblood",
        "T_noM_clean",
        "tight",
        "other",
    ]:
        u, v, w = edges
        anchor, exclude, flags = labels(a, {"T_noM_clean": "T_noM"}.get(case, case))
        i, j, degree = touched(u, v, w, base, 15 if case == "tight" else 5)
        pick = base & anchor
        if case in ("T_noM_clean", "noblood"):
            pick &= ~(vascular | np.isin(np.arange(len(c)), i[c.source.to_numpy()[j]]))
        if case == "core":
            pick &= c.edge.to_numpy() > 200
        focal = np.flatnonzero(pick)
        require(len(focal) > 0, "Missing T sites")
        lut = np.full(len(c), -1)
        lut[focal] = np.arange(len(focal))
        b = bands(a.d["base"])
        keys = [
            fields(c.x_um, c.y_um, {"fine": 100, "broad": 400}.get(case, 200)),
            b,
            np.searchsorted([0, 3, 6], degree),
        ]
        if case in ("size", "other"):
            keys.append(np.searchsorted([50, 80, 120], c.area_um2))
        if case == "yield":
            keys.append(c.background.to_numpy() // 250)
        if case == "other":
            keys.extend(
                [
                    np.searchsorted([5, 10, 15, 20, 40, 75], a.d["base"]),
                    np.searchsorted([100, 300, 500], c.edge),
                ]
            )
        group = np.unique(np.column_stack(keys), axis=0, return_inverse=True)[1].ravel()
        for target, eligible, checks in [
            ("myeloid", (flags & 2) != 0, ["CCR2", "M_Ccl3"]),
            ("tumor", (flags & 1) != 0, ["cycling", "IFN_cycle"]),
            ("nonvascular", ~vascular, ["M_only", "both", "tumor", "myeloid", "CCR2", "cycling"]),
            ("immune", g["has_myeloid"] | g["B"] | g["NK"] | c.has_T.to_numpy(), ["myeloid", "CCR2"]),
        ]:
            allowed = base & ~exclude & eligible
            keep = pick[i] & allowed[j]
            x, y = lut[i[keep]], j[keep]
            if not len(y):
                continue
            pool = np.flatnonzero(allowed)
            touched_targets, ix = np.unique(y, return_inverse=True)
            score = neighbor_masks(len(focal), x, y, flags)
            q = expected(focal, x, y, group, pool, flags)
            if case in ("primary", "T_noM", "guard", "CD8", "T_only", "size", "core"):
                sim = randomized(pool, touched_targets, group, flags, rng, 3000)
                draws = onsets(neighbor_masks(len(focal), x, ix.ravel(), sim))
            else:
                draws = None
            for label in checks:
                ind = NAMES.index(label)
                observed = onsets(score)[ind]
                for band, subset in [
                    ("all", base),
                    ("near", b == 0),
                    ("outer", b == 2),
                    ("beyond25", b > 0),
                ]:
                    loc = subset[focal]
                    focus = loc & observed
                    expected_count = q[ind, loc].sum()
                    positive_partners = np.unique(y[loc[x] & onsets(flags[y])[ind]])
                    h = np.isin(np.arange(len(focal)), x)
                    distinct = local[focal[focus]]
                    ref = np.bincount(
                        np.unique(local[focal[loc]], return_inverse=True)[1].ravel(),
                        weights=(observed[loc] - q[ind, loc]),
                    )
                    row = {
                        "case": case,
                        "pool": target,
                        "marker": label,
                        "band": band,
                        "n": loc.sum(),
                        "available": (h & loc).sum(),
                        "adjacent": focus.sum(),
                        "expected": expected_count,
                        "distinct_partners": len(positive_partners)
                        if label not in ("M_only", "both")
                        else None,
                        "blocks": len(np.unique(distinct)),
                        "touching_blood": (focus & np.isin(focal, i[c.source.to_numpy()[j]])).sum(),
                        "change": ref.sum(),
                        "drop_min": ref.sum() - ref.max() if len(ref) > 1 else None,
                        "drop_max": ref.sum() - ref.min() if len(ref) > 1 else None,
                        "overlap": ((q[ind, loc] > 1e-9) & (q[ind, loc] < 1 - 1e-9)).sum(),
                    }
                    if draws is not None:
                        z = draws[ind][loc].sum(0)
                        require(
                            abs(z.mean() - expected_count) <= max(0.03, 7 * z.std() / np.sqrt(len(z))),
                            "Exact label probability",
                        )
                        lo, hi = np.quantile(z, [0.025, 0.975], method="inverted_cdf")
                        row.update(low=lo, high=hi, draws=len(z))
                    frame.append(row)
    return pd.DataFrame(frame)


def run(name):
    a = load(name)
    prev = prior("contacts", name)
    p = WORK / name / "edges.npz"
    with np.load(p) as edges:
        t = analyze(name, a, [edges[k] for k in ("i", "j", "n")])
    print(
        t.query(
            "band=='near' and case in ('primary','T_noM','CD8','guard') and (pool=='myeloid' and marker=='CCR2' or pool=='tumor' and marker=='cycling' or pool=='nonvascular' and marker in ('M_only','tumor'))"
        )
        .round(2)
        .to_string(index=False)
    )
    f = RESULTS / name / "conditional.tsv"
    tsv(t, f)
    save(
        "conditional",
        [f],
        [*a.sources, prev, HERE / "contacts.py", HERE / "location.json"],
        name,
        [*a.cache, p],
    )


if __name__ == "__main__":
    run(sample())
