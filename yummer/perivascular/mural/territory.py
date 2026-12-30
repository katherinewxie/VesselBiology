"""Post hoc diagnostic of the opposite trend outside the primary tumor territory."""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from arborst.common import require, tsv

from ...core import SAMPLES
from ...response.base import finish, previous, sample
from ...tumor.measure import load_wall
from .base import HERE, READS, SAVE, WORK, stage, territories
from .match import match
from .profiles import links, relation

GROUPS = [
    "mural",
    "channel",
    "contractile",
    "independent_mural",
    "clean_mural",
    "fibro",
    "clean_fibro",
    "mural_only",
    "fibro_only",
]
GENES = [
    "mural_anchor",
    "channel_pair",
    "Kcnj8",
    "Abcc9",
    "Notch3",
    "Gucy1a1",
    "Pdgfrb",
    "Cspg4",
    "collagen_I",
    "collagen_VI",
    "reactive_ECM",
    "Thbs2",
    "IFN",
]


def split(inside, level):
    return {
        "whole": np.ones(len(inside), bool),
        "inside": inside,
        "outside": ~inside,
        "core": inside & (level > 100),
        "inner_border": inside & (level <= 100),
        "outer_border": (~inside) & (level <= 100),
        "beyond": (~inside) & (level > 100),
    }


def measure(name, c, y, roi, p):
    cells = c.loc[c.main].reset_index(drop=True)
    expr = y[c.main.to_numpy()][:, pd.Index(READS).get_indexer(GENES)]
    distance = np.where(
        roi, ndi.distance_transform_edt(np.pad(roi, 1))[1:-1, 1:-1], ndi.distance_transform_edt(~roi)
    )

    def ix(x, y):
        return np.asarray(y, dtype=int), np.asarray(x, dtype=int)

    coord = ix(cells.x_um, cells.y_um)
    anchor = ix(p.anchor_x_um, p.anchor_y_um)
    require(np.array_equal(cells.region, roi[coord]), "Misassigned territory")
    pools = split(roi[coord], distance[coord])
    rows = []
    for region, use in pools.items():
        for band, at in [
            ("all", np.ones(len(cells), bool)),
            ("immediate", cells.wall_um <= 10),
            ("near", cells.wall_um <= 25),
        ]:
            subset = np.asarray(use & at)
            for group in ["all", "eligible", "blood", *GROUPS]:
                select = subset & cells[group].to_numpy()
                n = int(select.sum())
                depth = cells.depth.to_numpy()[select]
                rows.append(
                    dict(
                        sample=name,
                        region=region,
                        band=band,
                        group=group,
                        n=n,
                        cells=int(subset.sum()),
                        library=int(depth.sum()),
                        median_depth=float(np.median(depth)) if n else None,
                        **dict(zip(GENES, expr[select].sum(0).tolist(), strict=True)),
                    )
                )
    return pd.DataFrame(rows), split(roi[anchor], distance[anchor])


def support(name, c, ids, p, sets):
    sites = c[c.eligible & c.main].reset_index(drop=True)
    coords = sites[["x_um", "y_um"]].to_numpy().astype(int)
    row, col, d2 = links(ids, p.local_id.to_numpy(), coords, 25)
    labels = sites[GROUPS].to_numpy(dtype=np.int64)
    same = sets["inside"][row] == sites.region.to_numpy()[col]
    count = p.n_cells.to_numpy()
    groups = {"all": count >= 1, "one": count == 1, "multi": count >= 2, "four": count >= 4}
    rows = []
    matched = []
    for radius in (10, 25):
        by_region = {}
        for scope in ("unrestricted", "same"):
            valid = same if scope == "same" else np.ones(len(row), bool)
            links_here = relation(row[valid], col[valid], d2[valid], radius, (len(p), len(sites)))
            hits = links_here @ labels
            observed = p[["n_cells", "area_um2", "length_um", "profile_class", "direct_um2"]].copy()
            observed["eligible_n"] = np.asarray(links_here.sum(1)).ravel()
            observed["eligible_depth"] = (links_here @ sites.depth.to_numpy()) / np.maximum(
                observed.eligible_n, 1
            )
            for j, k in enumerate(GROUPS):
                observed[k] = hits[:, j] > 0
            for area, which in sets.items():
                if area == "whole" and scope == "same":
                    continue
                if scope == "same" and area in ("outside", "inside"):
                    by_region[area] = observed[which & groups["multi"]].reset_index(drop=True)
                for subset, condition in groups.items():
                    select = which & condition
                    if not select.any():
                        continue
                    for key in GROUPS:
                        rows.append(
                            {
                                "sample": name,
                                "radius_um": radius,
                                "scope": scope,
                                "region": area,
                                "subset": subset,
                                "group": key,
                                "profiles": int(select.sum()),
                                "supported": int(observed[key][select].sum()),
                                "pct": float(100 * observed[key][select].mean()),
                                "area_um2": float(observed.area_um2[select].mean()),
                                "eligible_n": float(observed.eligible_n[select].mean()),
                                "eligible_depth": float(observed.eligible_depth[select].mean()),
                            }
                        )
        if name == SAMPLES[1]:
            a, b = by_region["inside"], by_region["outside"]
            for design in ("morphology", "shape", "neighborhood"):
                i, j = match(a, b, design)
                for k in GROUPS:
                    matched.append(
                        {
                            "sample": name,
                            "radius_um": radius,
                            "design": design,
                            "group": k,
                            "pairs": len(i),
                            "inside_original": len(a),
                            "outside_original": len(b),
                            "inside": int(a[k].to_numpy()[i].sum()),
                            "outside": int(b[k].to_numpy()[j].sum()),
                            "inside_pct": 100 * a[k].to_numpy()[i].mean(),
                            "outside_pct": 100 * b[k].to_numpy()[j].mean(),
                        }
                    )
    return pd.DataFrame(rows), pd.DataFrame(matched)


def run(name):
    prior = WORK / name
    c, y = stage(name)
    previous(prior / "profile.json")
    _, regions = territories(name)
    ids, _, raw, _, p, _ = load_wall(name, "base")
    p["direct_um2"] = np.bincount(ids[raw.astype(bool)], minlength=len(p) + 1)[1:]
    cells, sets = measure(name, c, y, regions["main"], p)
    profiles, pairs = support(name, c, ids, p, sets)
    original = pd.read_csv(SAVE / name / "profiles.tsv", sep="\t")
    left = original.loc[
        (~original.exclusive)
        & original.group.isin(GROUPS)
        & original.subset.isin(["all", "multi", "one", "four"])
    ]
    right = profiles.loc[(profiles.region == "inside") & (profiles.scope == "same")]
    keys = ["subset", "group", "radius_um"]
    for k in ["profiles", "supported"]:
        require(
            np.array_equal(left.sort_values(keys)[k], right.sort_values(keys)[k]),
            "Inner region profile mismatch",
        )
    parts = {"territory_cells": cells, "territory_profiles": profiles}
    if len(pairs):
        parts["territory_matched"] = pairs
    paths = []
    for key, table in parts.items():
        path = SAVE / name / (key + ".tsv")
        tsv(table, path)
        paths.append(path)
    finish(
        prior / "territory.json",
        paths,
        [
            HERE / "territory.py",
            HERE / "territory_plan.json",
            HERE / "base.py",
            HERE / "plan.json",
            HERE / "profiles.py",
            HERE / "match.py",
            prior / "measured.json",
            prior / "profile.json",
        ],
    )
    print(
        profiles.query("radius_um==10 and group=='mural' and subset=='multi'")
        .round(2)
        .to_string(index=False)
    )
    if len(pairs):
        print(pairs.query("radius_um==10 and group=='mural'").round(2).to_string(index=False))


if __name__ == "__main__":
    run(sample())
