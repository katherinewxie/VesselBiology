"""Compare tumor states and immune frequency at matched locations inside each section."""

import numpy as np
import pandas as pd

from arborst.common import readj, require, tsv

from ..core import SAMPLES
from .base import HERE, PLAN, RESULTS, WORK, fields, sample, save
from .data import INCIDENCE, PANELS, TARGETS, load
from .matching import by_stratum, summarize

P = readj(HERE / "followup.json")
NEARBY = [
    "has_T",
    "T",
    "T_noM",
    "T_guard",
    "CD8_T",
    "myeloid",
    "myeloid_guard",
    "CCR2_M",
    "tumor",
    "has_myeloid",
    "T_M",
]
WALL = ["multi", "four", "alternative", "strict", "dual", "immune", "held", "direct", "clip"]
VARIANTS = [
    "primary",
    "fine",
    "coarse",
    "offset",
    "field",
    "depth50",
    "size",
    "edge",
    "intensity",
    "measure",
    "interior",
    "region35",
    "tight",
    "guard",
    "clean",
    "nonvascular",
    "leave10",
    "near15",
    "near50",
    "controlled50",
    "narrow",
    "metabolic",
    "metabolic_fine",
    "low_oxygen",
    "no_strip",
    *WALL,
]


def design(data, case, group):
    c = data.c
    current = c.guard if case == "guard" else c.tight if case == "tight" else c.group
    use = c.region.to_numpy().copy()
    dist = data.d[case] if case in WALL else data.d["base"]
    near = dist <= {"near15": 15, "near50": 50, "controlled50": 50, "narrow": 20}.get(case, 25)
    far = (dist > 50) & (dist <= 100)
    if case == "controlled50":
        far = (dist > 75) & (dist <= 125)
    if case == "narrow":
        far = (dist > 35) & (dist <= 60)
    if case == "leave10":
        near &= dist > 10
    if case == "interior":
        use = c.inner.to_numpy().copy()
    if case == "region35":
        use = c.alternate.to_numpy().copy()
    if case == "no_strip":
        use = c.no_strip.to_numpy().copy()
    if case in ("clean", "nonvascular"):
        use &= ~(c.source | c.has_endothelial).to_numpy()
    if case == "nonvascular":
        use &= ~c.ambiguous.to_numpy()
    if group != "all":
        if group == "has_T" and case not in ("guard", "tight"):
            use &= c.has_T.to_numpy()
        else:
            use &= current.eq("T" if group == "has_T" else group).to_numpy()
        use &= c.depth.to_numpy() > 0
    width = {"fine": 100, "coarse": 400}.get(case, 200)
    shift = 100 if case == "offset" else 0
    keys = [fields(c.x_um, c.y_um, width, shift)]
    if (group != "all" and case != "field") or case == "intensity":
        bg = c.background.to_numpy()
        use &= bg >= 50
        keys.append(bg // (50 if case == "depth50" else 100))
    if case == "size":
        keys.append(np.searchsorted([50, 80, 120, 180], c.area_um2))
    if case == "edge":
        keys.append(np.searchsorted([50, 100, 200, 400], c.edge))
    if case == "measure":
        keys.append(np.searchsorted([50, 100, 200, 400], c.tissue_edge))
    if case in ("metabolic", "metabolic_fine"):
        keys.append(
            np.searchsorted(
                [0, 2, 5, 9, 15, 29] if case == "metabolic" else np.arange(0, 38),
                data.reads["glycolysis_hypoxia"],
            )
        )
    if case == "low_oxygen":
        use &= data.reads["glycolysis_hypoxia"] <= 2
    use &= near | far
    require(not np.any(near & far), "Overlapping ranges")
    block = fields(c.x_um, c.y_um, 800, shift)
    return use, [arr[use] for arr in keys], near[use], block[use]


def variables(data, group):
    c = data.c
    depth = c.depth.to_numpy()
    cols = {}

    def add(key, unit, val, exposure=1):
        cols[(key, unit)] = (val, np.broadcast_to(exposure, (len(c),)))

    if group == "all":
        sub = data.groups()
        for mark in NEARBY:
            add(mark, "fraction", 100 * sub[mark].astype(float))
    else:
        for mark in TARGETS[group]:
            add(mark, "RNA", data.reads[mark] * 1e4, depth)
            add(mark, "per_cell", data.reads[mark])
        for mark in INCIDENCE[group]:
            add(mark, "pct", data.pos[mark].astype(float) * 100)
    for key in ["area_um2", "edge", "tissue_edge", "background", "depth", "score", "wall_um"]:
        add(key, "control", c[key].to_numpy())
    return (
        list(cols),
        np.column_stack([v[0] for v in cols.values()]),
        np.column_stack([v[1] for v in cols.values()]),
    )


def run(name):
    a = load(name)
    rows = []
    keys = []
    arrays = []
    for j, group in enumerate(["tumor", "all", "myeloid", "has_T"]):
        cols, y, z = variables(a, group)
        for case in VARIANTS:
            if case in ("metabolic", "metabolic_fine", "low_oxygen") and group != "tumor":
                continue
            if case in ("guard", "tight") and group == "all":
                continue
            if case == "intensity" and group != "all":
                continue
            use, s, near, bl = design(a, case, group)
            if not use.sum():
                continue
            record = by_stratum(s, near, y[use], z[use], bl)
            if record is None:
                continue
            obs, left, right = record
            out, draw = summarize(
                obs,
                left,
                right,
                P["seed"] + j * 100 + SAMPLES.index(name),
                PLAN["draws"] if case == "primary" else 0,
            )
            table = pd.DataFrame(cols, columns=["marker", "unit"])
            table["group"] = group
            table["case"] = case
            table["available_near"] = int(near.sum())
            table["available_outer"] = int((~near).sum())
            for k, val in out.items():
                table[k] = val
            if draw is not None:
                keys.extend(["/".join([group, *i]) for i in cols])
                arrays.append(draw)
            rows.append(table)
    report = pd.concat(rows, ignore_index=True)
    require(np.isfinite(report[["near", "outer", "delta"]].to_numpy()).all(), "Nonfinite estimate")
    top = report.query(
        "case=='primary' and ((group=='tumor' and marker in ['division','IFN','Ccl2','glycolysis_hypoxia','joint']) or (group=='myeloid' and marker=='Ccr2') or (group=='all' and marker in ['has_T','myeloid'])) and unit!='per_cell'"
    )
    print(
        top[
            [
                "group",
                "marker",
                "unit",
                "n_near",
                "n_outer",
                "near",
                "outer",
                "delta",
                "lo",
                "hi",
                "blocks",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    f = RESULTS / name / "local.tsv"
    tsv(report, f)
    p = WORK / name / "local.npz"
    np.savez_compressed(p, labels=np.array(keys), draw=np.column_stack(arrays))
    save(
        "local",
        [f],
        [*a.sources, HERE / "matching.py", HERE / "followup.json"],
        name,
        [*a.cache, p],
        background_excluded=sorted(set().union(*PANELS.values())),
        rows=len(report),
        cases=len(VARIANTS),
    )


if __name__ == "__main__":
    run(sample())
