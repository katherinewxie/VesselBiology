"""Tumor cell evidence at fixed molecule counts and around the same blood profiles."""

import numpy as np
import pandas as pd

from arborst.common import readj, require, tsv

from ..core import SAMPLES
from ..response.base import columns
from ..response.robust import evidence_prob
from .base import HERE, RESULTS, WORK, bands, fields, prior, sample, save
from .data import PANELS, load
from .matching import by_stratum, summarize

P = readj(HERE / "challenge.json")
GROUPS = ["division", "IFN", "glycolysis_hypoxia", "Ccl2", "Igf2bp1", "Vegfa"]
DEPTHS = [200, 400]
OUTCOMES = [
    ("division", "pct"),
    ("glycolysis_hypoxia", "pct"),
    ("both", "pct"),
    ("IFN", "pct"),
    ("joint", "pct"),
    ("Ccl2", "pct"),
    ("Igf2bp1", "pct"),
]
OUTCOMES += [(k, "RNA") for k in GROUPS]
OUTCOMES += [(k, "control") for k in ("area", "background", "depth", "edge", "wall", "stress_counts")]


def state_table(name, a, f):
    c = a.c
    g = a.groups()
    use = (g["tumor"] | g["tumor_guard"]) & c.region.to_numpy()
    b = c.loc[use]
    z = f.iloc[a.d["id"][use] - 1].reset_index(drop=True)
    d = a.d["base"][use]
    x, y = b.x_um.to_numpy(), b.y_um.to_numpy()
    frame = {
        "field": fields(x, y),
        "block": fields(x, y, 800),
        "band": bands(d),
        "tumor": g["tumor"][use],
        "guard": g["tumor_guard"][use],
        "inside": z.inside,
        "profile": z.local_id,
        "source": z.n_cells,
        "anchor": fields(z.anchor_x_um, z.anchor_y_um, 800),
        "mural": z.mural > 0,
        "Aplnr": z.Aplnr > 0,
        "CXCL": z.CXCL > 0,
        "wall": d,
        "edge": b.edge.to_numpy(),
        "area": b.area_um2.to_numpy(),
        "background": b.background.to_numpy(),
        "depth": b.depth.to_numpy(),
        "stress_counts": a.reads["glycolysis_hypoxia"][use],
    }
    for k, unit in OUTCOMES:
        if unit == "pct":
            v = (a.pos["division"] & a.pos["glycolysis_hypoxia"]) if k == "both" else a.pos[k]
            frame[k + "_pct"] = 100.0 * v[use]
        if unit == "RNA":
            frame[k + "_RNA"] = 1e4 * a.reads[k][use]
    depth = frame["depth"]
    for k in GROUPS:
        x = a.x[use][:, columns(a.genes, PANELS[k])].toarray().astype("i8")
        for lib in DEPTHS:
            take = depth >= lib
            ratio = np.full(len(b), np.nan)
            ratio[take] = 100 * evidence_prob(x[take], depth[take], lib)
            if k not in ("Vegfa",):
                require(
                    (ratio[take] <= frame[k + "_pct"][take] + 1e-6).all(),
                    "Thinning cannot add detection",
                )
            frame[k + "_" + str(lib)] = ratio
    return pd.DataFrame(frame)


def columns_for(tab, k=0):
    col = OUTCOMES + ([(g, str(k)) for g in GROUPS] if k else [])
    y = np.column_stack([tab[m if unit == "control" else m + "_" + unit].to_numpy() for m, unit in col])
    den = np.ones_like(y)
    for j, (m, unit) in enumerate(col):
        if unit == "RNA":
            den[:, j] = tab.depth
    return col, y, den


def paired(f, case, name, lib=0, site=True, bg=False, equal=False, minimum=3):
    near = f.band == 0
    far = f.band == 2
    use = f.tumor & (near | far) & (f.depth >= max(lib, 1))
    if site:
        use &= f.inside
    if bg:
        use &= f.background >= 50
    if case == "guard":
        use = f.guard & (near | far) & f.inside & (f.background >= 50)
    if case == "multi" or "_" in case and case.split("_")[0] in ("Aplnr", "CXCL", "mural"):
        use &= f.source >= 2
    if case == "single":
        use &= f.source == 1
    if case == "four":
        use &= f.source >= 4
    if case.startswith(("Aplnr_", "CXCL_", "mural_")):
        col, side = case.split("_")
        use &= f[col] == bool(int(side))
    if case == "stress_pos":
        use &= f.glycolysis_hypoxia_pct > 0
    if case == "stress_neg":
        use &= f.glycolysis_hypoxia_pct == 0
    unit = f.profile if site else f.field
    if minimum > 1:
        ok = [set((n := unit[use & mask].value_counts()).index[n >= minimum]) for mask in (near, far)]
        use &= unit.isin(ok[0] & ok[1])
    keys = [unit[use].to_numpy()]
    if bg:
        keys.append((f.background[use] // 100).to_numpy())
    sel = f[use]
    if not len(sel):
        return None
    space = sel.anchor if site else sel.block
    cols, y, z = columns_for(sel, lib)
    o = by_stratum(keys, near[use].to_numpy(), y, z, space)
    if o is None:
        return None
    obs, left, right = o
    if equal:
        obs["weight"] = np.ones(len(left))
    out, _ = summarize(obs, left, right, P["seed"] + SAMPLES.index(name), P["draws"])
    t = pd.DataFrame(cols, columns=["marker", "unit"])
    t["case"] = case
    t["sites"] = len(np.unique(keys[0][obs["used"]]))
    t["strata_up"] = (left > right).sum(0)
    t["strata_down"] = (left < right).sum(0)
    for k, v in out.items():
        t[k] = v
    return t


def run(name):
    a = load(name)
    prev = prior("junction", name)
    path = WORK / name / "profile_states.parquet"
    f = state_table(name, a, pd.read_parquet(path))
    cases = [
        paired(f, "equal", name, equal=True),
        paired(f, "overlap", name),
        paired(f, "binned", name, bg=True),
        paired(f, "guard", name, bg=True),
    ]
    for group in ["multi", "single", "four"] + [
        g + "_" + str(i) for g in ["Aplnr", "mural", "CXCL"] for i in (1, 0)
    ]:
        cases.append(paired(f, group, name, bg=True))
    for group in ("stress_pos", "stress_neg"):
        cases.append(paired(f, group, name, site=False, bg=True, minimum=1))
    for k in DEPTHS:
        cases.extend(
            [
                paired(f, "draw" + str(k), name, k, False, True, minimum=1),
                paired(f, "same" + str(k), name, k, bg=True),
            ]
        )
    d = pd.concat(cases, ignore_index=True)
    print(
        d.query("marker=='division' and unit in ('pct','200','400')")[
            ["case", "unit", "sites", "n_near", "n_outer", "near", "outer", "delta", "lo", "hi"]
        ]
        .round(3)
        .to_string(index=False)
    )
    o = RESULTS / name / "state.tsv"
    p = WORK / name / "state.parquet"
    f.to_parquet(p, index=False, compression="zstd")
    tsv(d, o)
    save(
        "state",
        [o],
        [
            *a.sources,
            prev,
            HERE / "challenge.json",
            HERE / "matching.py",
            HERE.parent / "response/robust.py",
        ],
        name,
        [*a.cache, path, p],
    )


if __name__ == "__main__":
    run(sample())
