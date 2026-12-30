"""Use the identical three reference panels at RNA locations without assignment."""

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv

from ...core import ROOT, SAMPLES, hashes, private, task
from . import HERE, MODULES, TMP, WALL_GENES, relative
from .analysis import arms, finish, gradient, upstream
from .followup import spatial_tiles, subset_points
from .local import blocks, common, tile_arms

REF = readj(HERE / "reference.json")
CODE = [HERE / k for k in ("reference.json", "followup.py", "followup.json", "local.py")]


def panels():
    path = ROOT / REF["source"]
    check = readj(path.with_name("expression.json"))
    require(check["files"][REF["source"]] == sha(path), "Unsigned panels")
    tab = pd.read_csv(path, sep="\t")
    refs = {}
    for key, n in REF["sizes"].items():
        group = tab.loc[tab.panel == key]
        names = group.genes.iloc[0].split()
        require(
            (group.n == n).all()
            and group.genes.nunique() == 1
            and len(set(names)) == len(names) == n
            and not WALL_GENES.intersection(names),
            "Reference identity",
        )
        refs[key] = names
    for key, orig in [
        ("mitosis", ["division", "synthesis"]),
        ("induced_strict", ["glycolysis_hypoxia"]),
        ("gamma", ["IFN"]),
    ]:
        require(
            not any(set(refs[key]).intersection(MODULES[k]) for k in orig),
            "Overlap with primary program",
        )
    return refs, hashes(ROOT, relative([path]))


def groups(data, genes, refs):
    output = [data]
    for subset in refs.values():
        idx = pd.Index(genes).get_indexer(subset) + 2
        output.append(data[..., idx].sum(-1, keepdims=True))
    return np.concatenate(output, axis=-1)


def main(name):
    folder = private(TMP / name)
    refs, inputs = panels()
    genes = sorted({g for a in refs.values() for g in a})
    labels = [*genes, *refs]
    _, a = upstream(name, "extract")
    _, b = upstream(name, "measure", ["native.npz", "tiles.npz", "panel.npz"])
    _, c = upstream(name, "local", ["pairs.npz"])
    with np.load(folder / "native.npz") as f:
        region, base = f["main"], f["base"]
    with np.load(folder / "tiles.npz") as f:
        x, y, depth = f["x"], f["y"], f["counts"][:, :, :2]
    pix, gene, w = subset_points(folder, region, {g: [g] for g in genes})
    require(np.array_equal(w, np.eye(len(genes))), "Projection")
    counts = spatial_tiles(x, y, region, base, pix, gene, w)
    values = groups(np.concatenate([depth, counts], axis=2), genes, refs)
    rows = []
    with np.load(folder / "panel.npz") as f:
        ix = pd.Index(f["genes"]).get_indexer(genes)
        require(np.all(ix >= 0), "Missing reference genes")
        for key in ["primary", "multi", "Q30"]:
            fine = groups(f[key][:, [0, 1, *(ix + 2)]], genes, refs)
            rows.append(gradient(name, key, arms(fine), labels))
            if key == "primary":
                require(np.array_equal(values.sum(0), fine), "Native and regional reference totals")
                rows.append(gradient(name, "ring", arms(fine, [2]), labels))
    with np.load(folder / "pairs.npz") as f:
        for ring in [False, True]:
            sides = tile_arms(values, ring)
            suffix = "_ring" if ring else ""
            local, weight = common(sides, blocks(x, y, 200))
            u, v = f["matched" + suffix].T
            matched = np.stack([sides[u, 0], sides[v, 1]], axis=1)
            rows.append(gradient(name, "field200" + suffix, local, labels, weight))
            rows.append(gradient(name, "matched" + suffix, matched, labels, np.ones(len(u))))
    df = pd.concat(rows, ignore_index=True)
    trait = values[:, :, [0, 1, -3, -2, -1]]
    np.savez_compressed(folder / "reference.npz", x=x, y=y, values=trait, labels=list(refs))
    tsv(df, folder / "reference_full.tsv")
    finish(
        name,
        "reference",
        ["reference.npz", "reference_full.tsv"],
        {**a, **b, **c},
        inputs,
        CODE,
        panels=refs,
        genes=len(genes),
    )
    print(
        name,
        df.loc[
            df.marker.isin(refs), ["design", "marker", "near_per10k", "far_per10k", "fold", "fold_area"]
        ]
        .round(3)
        .to_string(index=False),
        sep="\n",
    )


if __name__ == "__main__":
    main(SAMPLES[task()])
