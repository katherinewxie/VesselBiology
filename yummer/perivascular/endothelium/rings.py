"""Local IFN matching control, separating overlap restriction from reweighting."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from arborst.common import readtsv, require, tsv, writej

from ...alternative import alternative
from ...core import SAMPLES, task
from .challenge import make_frame
from .common import DEST, HERE, PROGRAMS, WORKDIR, P, signed, source
from .origin import CONFIG, FEATURES, L
from .reference import F
from .tables import design, divide, load, paired, transform

NAMES = list(FEATURES)
BINS = (len(P["depth_cuts"]) + 1, len(F["near_rate_bins"]) + 1)


def neighborhoods(d, g, name, mode):
    x, c, cols, z, base, files = source(name)
    require(g.equals(cols), "Panel alignment")
    alt = c.main.to_numpy() & (alternative(z) == "blood")
    region = c.region.to_numpy()
    keep = region & ~base & ~alt & ~c.has_endothelial.to_numpy()
    if mode == "tumor":
        keep &= c.group.eq("tumor").to_numpy()
    xy = c[["x_um", "y_um"]].to_numpy()
    blood = base & region
    lo, hi = L["rings_um"][mode]
    nn = cKDTree(xy[blood]).sparse_distance_matrix(cKDTree(xy[keep]), hi, output_type="coo_matrix")
    pair = nn.data > lo if lo else np.ones(len(nn.data), bool)
    r, k = nn.row[pair], nn.col[pair]
    nnz = int(blood.sum())
    n = np.bincount(r, minlength=nnz)
    local = c.depth.to_numpy()[keep]
    lib = np.bincount(r, weights=local[k], minlength=nnz)
    y = np.asarray(x[keep][:, g.get_indexer(PROGRAMS["IFN"])].sum(1)).ravel()
    ifn = np.bincount(r, weights=y[k], minlength=nnz)
    rate = divide(1e4 * ifn, lib)
    f = make_frame(d, g)
    if mode == "local":
        require(
            np.array_equal(n, d["n"]) and np.allclose(rate, f["near_rate"], equal_nan=True),
            "Neighborhood mismatch",
        )
    codes = np.ravel_multi_index(
        (np.digitize(f["bg"], P["depth_cuts"]), np.digitize(rate, F["near_rate_bins"])), BINS
    )
    out = []
    mat = design(g, FEATURES)
    for view in ["base", "clean", "interior"]:
        ix = d["m"].is_base.to_numpy()
        v = d["native"]["interior"] if view == "interior" else d["x"][ix]
        total = v.sum(1)
        use = (n >= 3) & (lib > 0) & (total > 0)
        if view == "clean":
            use &= d["m"].loc[ix, "is_clean"].to_numpy()
        u = np.column_stack([np.ones(nnz), f["bg"], n, rate, total, transform(v, mat)])
        out.append((xy[blood][use], codes[use], u[use]))
    return out, files


def aggregate(ids, q):
    y = np.zeros((np.prod(BINS), q.shape[1]), float)
    np.add.at(y, ids, q)
    require(np.allclose(y.sum(0), q.sum(0)), "Binning failure")
    return y


def estimate(counts, rule):
    a = counts.copy()
    if rule != "depth":
        good = a[:, :, 0].min(0) >= P["min_joint"]
        a[:, ~good, :] = 0
    if rule != "match":
        a = a.reshape(2, *BINS, -1).sum(axis=2)
    mass = a[:, :, 0].min(0)
    ii = mass >= P["min_joint"]
    require(ii.any(), "No shared support")
    support = mass[ii]
    weight = support / support.sum()
    data = []
    for j in range(2):
        v = a[j, ii, :]
        r = weight / v[:, 0]
        s = r @ v
        require(np.isclose(s[0], 1), "Weight normalization")
        data.append(
            {
                "pool": int(counts[j, :, 0].sum()),
                "included": int(v[:, 0].sum()),
                "ess": 1 / np.sum((r**2) * v[:, 0]),
                "background": s[1],
                "neighbors": s[2],
                "IFN_near": s[3],
                "library": s[4],
                "percell": s[5:],
                "per10k": 1e4 * s[5:] / s[4],
            }
        )
    return {"bins": int(ii.sum()), "common": int(support.sum()), **paired(data)}


def omission(values, counts, width):
    trials = []
    masses = []
    for side, (xy, ids, u) in enumerate(values):
        _, blocks = np.unique(np.floor(xy / width).astype(int), axis=0, return_inverse=True)
        for k in np.unique(blocks):
            keep = blocks.ravel() != k
            changed = counts.copy()
            changed[side] = aggregate(ids[keep], u[keep])
            try:
                obs = estimate(changed, "match")
            except ValueError as exc:
                if str(exc) != "No shared support":
                    raise
                masses.append(0)
                continue
            trials.append(obs["rr"])
            masses.append(obs["common"])
    a = np.array(trials)
    return {
        f"omissions_{width}": len(masses),
        f"min_mass_{width}": min(masses),
        f"valid_{width}": np.isfinite(a).sum(0),
        f"lo_{width}": np.min(a, axis=0),
        f"hi_{width}": np.max(a, axis=0),
    }


def run(i):
    name = list(L["rings_um"])[i]
    data, g, files = load()
    p = DEST / "conditional.tsv"
    files.extend(
        [
            Path(__file__),
            HERE / "origin.py",
            HERE / "reference.py",
            HERE / "challenge.py",
            HERE / "tables.py",
            HERE / "followup.json",
            CONFIG,
            p,
        ]
    )
    old = readtsv(p)
    out = []
    for sample, d in zip(SAMPLES, data, strict=True):
        response, f = neighborhoods(d, g, sample, name)
        files.extend(f)
        out.append(response)
    tables = []
    for key, values in zip(["base", "clean", "interior"], zip(*out, strict=True), strict=True):
        pooled = np.stack([aggregate(code, arr) for _, code, arr in values])
        for rule in ["depth", "overlap", "match"]:
            v = estimate(pooled, rule)
            if name == "local" and rule != "overlap":
                tag = "near_IFN" if rule == "match" else "depth"
                compare = (
                    old[(old.subset == key) & (old.condition == tag)].set_index("marker").loc[NAMES]
                )
                for field in ["common", "s_included", "r_included", "s_per10k", "r_per10k", "rr"]:
                    require(
                        np.allclose(v[field], compare[field], equal_nan=True),
                        "Reweighted comparator differs",
                    )
            if rule == "match":
                for width in [800, 1200]:
                    v.update(omission(values, pooled, width))
            tables.append(
                pd.DataFrame({"scope": name, "subset": key, "rule": rule, "marker": NAMES, **v})
            )
    summary = pd.concat(tables, ignore_index=True)
    path = WORKDIR / f"ring_{i}.tsv"
    tsv(summary, path)
    print(
        summary[
            (summary.subset == "base")
            & summary.marker.isin(["CXCL", "IFN", "division", "Aplnr", "sprout", "Cd274"])
        ][
            [
                "rule",
                "marker",
                "common",
                "s_IFN_near",
                "r_IFN_near",
                "s_per10k",
                "r_per10k",
                "rr",
                "lo_1200",
                "hi_1200",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    writej(
        WORKDIR / f"ring{i}.json",
        {"inputs": signed(files), "files": signed([path]), "job": os.environ["SLURM_JOB_ID"]},
    )


if __name__ == "__main__":
    run(task())
