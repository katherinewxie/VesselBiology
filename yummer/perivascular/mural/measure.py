"""Pool spatial counts using disjoint 1 µm area and signed cell-centroid assignments."""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from arborst.common import readj, require, tsv

from ...core import private
from ...response.base import finish, sample
from ...tumor.domains import STEP
from ...tumor.matrices import O
from ...tumor.measure import load_wall
from .base import (
    AREAS,
    BANDS,
    GATES,
    HERE,
    LABELS,
    READS,
    SAVE,
    TARGETS,
    VARIANTS,
    WORK,
    P,
    band_index,
    groups,
    paired_data,
    ratio,
    sources,
    territories,
)

POOLS = ["all", "eligible", "blood", "tumor", "myeloid", *TARGETS, *["raw_" + k for k in LABELS]]
REGIONS = {
    "main": "region",
    "whole": "main",
    "inner100": "inner",
    "no_strip": "no_strip",
    "panel_b": "alternate",
}


def geometry(name, c):
    """Compute distances before cropping, then pool cell exposures and exact tissue area."""
    tissue, masks = territories(name)
    iy, ix = c.y_um.to_numpy().astype(int), c.x_um.to_numpy().astype(int)
    info = readj(O / "verification.json")["counts"][name]
    for key in AREAS:
        require(np.array_equal(masks[key][iy, ix], c[REGIONS[key]]), f"{key} territory mismatch")
    roi = masks["main"]
    require(roi.sum() == info["area"] and roi[iy, ix].sum() == info["cells"], "Changed region")
    ids, sizes, direct, _, _, _ = load_wall(name, "base")
    require(
        (ids[roi] > 0).sum() == info["wall"] and (sizes[ids[roi]] >= 2).sum() == info["multi_wall"],
        "Wall area mismatch",
    )
    rows = []
    tile_counts = None
    for design in VARIANTS:
        if design == "base":
            wall = ids > 0
        elif design == "direct":
            wall = (ids > 0) & direct.astype(bool)
        elif design == "multi":
            wall = sizes[ids] >= 2
        elif design == "four":
            wall = sizes[ids] >= 4
        elif design == "strict":
            strict, *_ = load_wall(name, "strict")
            wall = strict > 0
            del strict
        require(wall.any() and not wall[~tissue].any(), "Unexpected wall geography")
        dist = ndi.distance_transform_edt(~wall)
        d = dist[iy, ix]
        if design in ("base", "multi"):
            before = c.wall_um if design == "base" else c.multi_um
            require(np.array_equal(d, before), "Previously frozen distances differ")
        c["distance_" + design] = d
        for key in AREAS if design == "base" else ["main"]:
            domain = masks[key]
            a, b = np.nonzero(domain)
            values = dist[a, b]
            all_bands = groups(values)
            counts = np.bincount(band_index(values), minlength=4)
            require(counts.sum() == domain.sum(), "Band area mismatch")
            for tag, subset in all_bands.items():
                rows.append(
                    {
                        "sample": name,
                        "region": key,
                        "wall": design,
                        "band": tag,
                        "area_um2": int(subset.sum()),
                    }
                )
            if design == "base" and key == "main":
                ncol = (domain.shape[1] + STEP - 1) // STEP
                tile = (a // STEP) * ncol + b // STEP
                tab = np.bincount(tile * 4 + band_index(values), minlength=4 * (tile.max() + 1)).reshape(
                    -1, 4
                )
                select = np.flatnonzero(tab.sum(1) > 0)
                tile_counts = pd.DataFrame(tab[select], columns=P["bands"])
                tile_counts["row"] = select // ncol
                tile_counts["col"] = select % ncol
                require(np.array_equal(tab.sum(0), counts), "Area ledger failed")
            del a, b, values, all_bands
        del dist
    return pd.DataFrame(rows), tile_counts


def counts(name, c, y, areas):
    """Primary cell ledger. Gate overlap, raw RNA, per-cell detection and all denominators."""
    facts = {}
    membership = {}
    expression = []
    indicators = groups(c.distance_base.to_numpy())
    block = c.row.to_numpy() // 32 * 100000 + c.col.to_numpy() // 32
    label = {k: c[k].to_numpy() for k in POOLS}
    denominators = areas.query("region=='main' and wall=='base'").set_index("band").area_um2.to_dict()
    genic = c.depth.to_numpy()
    overlap_keys = [
        "blood",
        "has_endothelial",
        "has_tumor",
        "immune",
        "clean",
        "mural",
        "channel",
        "contractile",
        "fibro",
        "raw_mural",
        "raw_fibro",
    ]
    for band in BANDS:
        within = c.region.to_numpy() & indicators[band]
        area = denominators[band]
        for group, gate in label.items():
            chosen = within & gate
            data = y[chosen].astype("i8")
            lib = int(genic[chosen].sum())
            n = int(chosen.sum())
            facts[band, group] = {
                "sample": name,
                "band": band,
                "group": group,
                "area_um2": area,
                "all_cells": int(within.sum()),
                "n": n,
                "library": lib,
                "density": ratio(n, area, 1e6),
                "fraction": ratio(n, within.sum()),
                "median_depth": np.median(genic[chosen]) if n else None,
                "blocks": len(np.unique(block[chosen])),
                "mean_distance_um": c.distance_base.to_numpy()[chosen].mean() if n else None,
            }
            membership[band, group] = dict(
                sample=name,
                band=band,
                group=group,
                n=n,
                **{k: int(np.sum(chosen & c[k].to_numpy())) for k in overlap_keys},
            )
            expression.append(
                dict(
                    sample=name,
                    band=band,
                    group=group,
                    n=n,
                    library=lib,
                    metric="count",
                    **dict(zip(READS, data.sum(0).tolist(), strict=True)),
                )
            )
            expression.append(
                dict(
                    sample=name,
                    band=band,
                    group=group,
                    n=n,
                    library=lib,
                    metric="detected",
                    **dict(zip(READS, (data > 0).sum(0).tolist(), strict=True)),
                )
            )
    return {
        "cells": pd.DataFrame(facts.values()),
        "overlap": pd.DataFrame(membership.values()),
        "expression": pd.DataFrame(expression),
    }


def variants(name, c, y, areas):
    """Sensitivity ledger. Keep gate choices separate from distance or mask changes."""
    rows = []
    pool = [
        "mural",
        "channel",
        "contractile",
        "fibro",
        "clean_mural",
        "clean_fibro",
        "mural_only",
        "fibro_only",
        "independent_mural",
        "independent_fibro",
    ]
    markers = [
        "mural_anchor",
        "channel_pair",
        "collagen_VI",
        "basement",
        "reactive_ECM",
        "Cxcl12",
        "IFN",
        "Pdgfrb",
        "Cspg4",
    ]
    selected = y[:, pd.Index(READS).get_indexer(markers)]
    for (domain, wall), area in areas.groupby(["region", "wall"]):
        a = area.set_index("band").area_um2.to_dict()
        use = c[REGIONS[domain]].to_numpy()
        exposures = groups(c["distance_" + wall].to_numpy())
        rules = ["primary", "loose", "tight"] if domain == "main" and wall == "base" else ["primary"]
        for rule in rules:
            for label in pool:
                col = label if rule == "primary" else rule + "_" + label
                keep = use & c[col].to_numpy()
                for band in BANDS:
                    ix = keep & exposures[band]
                    rows.append(
                        dict(
                            sample=name,
                            wall=wall,
                            region=domain,
                            gate=rule,
                            group=label,
                            band=band,
                            n=int(ix.sum()),
                            area_um2=a[band],
                            all_cells=int((use & exposures[band]).sum()),
                            library=int(c.depth.to_numpy()[ix].sum()),
                            **dict(zip(markers, selected[ix].sum(0).tolist(), strict=True)),
                        )
                    )
    return pd.DataFrame(rows)


def run(name):
    save = private(SAVE / name)
    scratch = private(WORK / name)
    c, y = paired_data(name)
    print(
        name,
        "raw regional gate support",
        c.loc[c.region, ["raw_" + k for k in GATES]].sum().to_dict(),
        flush=True,
    )
    print(name, "regional", c.loc[c.region, TARGETS].sum().to_dict(), flush=True)
    print(name, "immediate", c.loc[c.region & (c.wall_um <= 10), TARGETS].sum().to_dict(), flush=True)
    areas, tiles = geometry(name, c)
    print(
        name,
        "areas",
        areas.query("region=='main' and wall=='base'")[["band", "area_um2"]].values.tolist(),
        flush=True,
    )
    tables = counts(name, c, y, areas)
    tables.update(areas=areas, variants=variants(name, c, y, areas))
    outputs = []
    for k, t in tables.items():
        path = save / f"{k}.tsv"
        tsv(t, path)
        outputs.append(path)
    tiles.to_parquet(scratch / "tiles.parquet", index=False)
    c.to_parquet(scratch / "cells.parquet", index=False, compression="zstd")
    np.savez_compressed(scratch / "counts.npz", y=y)
    finish(
        scratch / "measured.json",
        outputs + [scratch / k for k in ["tiles.parquet", "cells.parquet", "counts.npz"]],
        [*sources(name), HERE / "measure.py"],
        name=name,
        regions=len(c),
        markers=list(READS),
    )
    print(
        tables["cells"]
        .query("group in ('mural','fibro','channel','clean_mural') and band in ('near','outer','all')")[
            ["group", "band", "n", "density"]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run(sample())
