"""Shared-support balancing and joint spatial resampling for cell-state contrasts."""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require, tsv, writej

from ...core import task
from .common import DEST, HERE, MARKERS, WORKDIR, P, signed
from .tables import design, divide, load, paired, transform


def coarsen(m):
    library = np.digitize(m.background, P["depth_cuts"])
    size = np.digitize(m.area_um2, P["area_cuts"])
    edge = np.digitize(m.edge, P["edge_cuts"])
    profile = (m["size"] >= 2).to_numpy().astype(int)
    return {
        "depth": library[:, None],
        "area": np.column_stack([library, size]),
        "joint": np.column_stack([library, size, edge, profile]),
    }


def weights(a, b, minimum=P["min_joint"]):
    labels, codes = np.unique(np.vstack([a, b]), axis=0, return_inverse=True)
    ii = np.split(codes.ravel(), [len(a)])
    counts = [np.bincount(i, minlength=len(labels)) for i in ii]
    common = np.minimum(*counts)
    common[common < minimum] = 0
    require(common.sum() > 0, "No shared bins")
    a, b = [common[i] / n[i] / common.sum() for n, i in zip(counts, ii, strict=True)]
    for v, i in zip([a, b], ii, strict=True):
        require(
            np.allclose(np.bincount(i, weights=v, minlength=len(labels)), common / common.sum()),
            "Imbalanced bins",
        )
    return [a, b], int((common > 0).sum()), int(common.sum())


def weighted(m, y, v):
    depth = m.depth.to_numpy()
    n = v @ y
    return {
        "cells": int((v > 0).sum()),
        "pool": len(v),
        "ess": 1 / np.sum(v * v),
        "depth": v @ depth,
        "background": v @ m.background.to_numpy(),
        "area": v @ m.area_um2.to_numpy(),
        "edge": v @ m.edge.to_numpy(),
        "multi": v @ (m["size"].to_numpy() >= 2),
        "percell": n,
        "per10k": 1e4 * n / (v @ depth),
        "pct": 100 * (v @ (y > 0)),
        "equal": 1e4 * (v / depth) @ y,
    }


def matched(data, g, sets=MARKERS):
    design_matrix = design(g, sets)
    rows = []
    for mode in ["base", "multi", "no_other", "clean", "disjoint"]:
        info = []
        for d in data:
            keep = d["m"]["is_" + mode].to_numpy()
            m = d["m"].loc[keep]
            y = transform(d["x"][keep], design_matrix)
            info.append((m, y, coarsen(m)))
        rules = ["depth", "area", "joint"] if mode != "disjoint" else ["depth", "area"]
        for key in rules:
            ws, k, n = weights(*(labels[key] for m, y, labels in info))
            outputs = [weighted(m, y, v) for (m, y, labels), v in zip(info, ws, strict=True)]
            rows.append(
                pd.DataFrame(
                    {
                        "subset": mode,
                        "mode": key,
                        "marker": list(sets),
                        "bins": k,
                        "common": n,
                        **paired(outputs),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def aggregate(xy, depth, y, width, offset):
    code = np.floor(xy / width + np.asarray(offset)).astype(int)
    keys, ix = np.unique(code, axis=0, return_inverse=True)
    agg = np.zeros((len(keys), y.shape[1] + 1), dtype=np.int64)
    np.add.at(agg, ix.ravel(), np.column_stack([depth, y]))
    require(np.array_equal(agg.sum(0), np.r_[depth.sum(), y.sum(0)]), "Block aggregation changed totals")
    require(len(keys) >= 2 and (agg[:, 0] > 0).all(), "Insufficient blocks")
    return agg


def per10k(z):
    return 1e4 * z[..., 1:] / z[..., :1]


def spatial_side(xy, depth, y, width, rng, draws):
    full = per10k(np.r_[depth.sum(), y.sum(0)])
    omitted = [full[None, :]]
    for offset in [[0, 0], [0.5, 0], [0, 0.5], [0.5, 0.5]]:
        z = aggregate(xy, depth, y, width, offset)
        omitted.append(per10k(z.sum(0) - z))
        if offset == [0, 0]:
            weights = rng.multinomial(len(z), [1 / len(z)] * len(z), size=draws)
            sampled = per10k(weights @ z)
            info = {
                "blocks": len(z),
                "detected_blocks": (z[:, 1:] > 0).sum(0),
                "largest_share": z[:, 0].max() / z[:, 0].sum(),
                "largest_marker_share": divide(z[:, 1:].max(0), z[:, 1:].sum(0)),
            }
    deleted = np.vstack(omitted)
    info.update(
        {"deletions": len(deleted) - 1, "per10k": full, "lo": deleted.min(0), "hi": deleted.max(0)}
    )
    return info, sampled


def spatial(data, g, width, sets=MARKERS, seed=P["seed"]):
    matrix = design(g, sets)
    rows = []
    for seq, mode in enumerate(["base", "clean", "multi", "disjoint"]):
        arrays = []
        for side, d in enumerate(data):
            mask = d["m"]["is_" + mode].to_numpy()
            m = d["m"].loc[mask]
            xy = m[["x_um", "y_um"]].to_numpy(dtype=float)
            y = transform(d["x"][mask], matrix)
            rng = np.random.default_rng([seed, width, seq, side])
            arrays.append(spatial_side(xy, m.depth.to_numpy(), y, width, rng, P["draws"]))
        (s, x), (r, y) = arrays
        rr = divide(y, x)
        valid = np.isfinite(rr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, hi = np.nanquantile(rr, [0.025, 0.975], axis=0)
        details = {
            "subset": mode,
            "width": width,
            "marker": list(sets),
            **paired([s, r]),
            "draws": P["draws"],
            "valid": valid.sum(0),
            "boot_lo": lo,
            "boot_hi": hi,
            "boot_r_higher": (y > x).mean(0),
            "boot_ties": (y == x).mean(0),
            "delete_lo": divide(r["lo"], s["hi"]),
            "delete_hi": divide(r["hi"], s["lo"]),
        }
        # Any 0/0 paired omission makes the deletion envelope undefined.
        details["delete_defined"] = s["lo"] > 0
        rows.append(pd.DataFrame(details))
    return pd.concat(rows, ignore_index=True)


def genes(data, g, sets=MARKERS):
    rows = []
    totals = []
    for d in data:
        ix = d["m"].is_base.to_numpy()
        totals.append(d["x"][ix].sum(0, dtype=np.int64))
    sr = np.stack(totals)
    for k, v in sets.items():
        if len(v) <= 1:
            continue
        z = sr[:, g.get_indexer(v)]
        rate = 1e4 * z / sr.sum(1)[:, None]
        for j, gene in enumerate(v):
            s, r = 1e4 * (z.sum(1) - z[:, j]) / sr.sum(1)
            rows.append(
                {
                    "marker": k,
                    "omitted": gene,
                    "s_per10k": s,
                    "r_per10k": r,
                    "rr": divide(r, s).item(),
                    "s_proportion": divide(z[0, j], z[0].sum()).item(),
                    "r_proportion": divide(z[1, j], z[1].sum()).item(),
                    "r_higher": int((rate[1] > rate[0]).sum()),
                    "r_lower": int((rate[1] < rate[0]).sum()),
                    "members": len(v),
                }
            )
    return pd.DataFrame(rows)


def run(i):
    data, g, files = load()
    paths = []
    if i == 0:
        for name, df in [("matching", matched(data, g)), ("gene_deletion", genes(data, g))]:
            path = DEST / f"{name}.tsv"
            paths.append(path)
            tsv(df, path)
        table = pd.read_csv(DEST / "matching.tsv", sep="\t")
        print(
            table[(table["mode"] == "joint") & (table["subset"] == "base")]
            .iloc[:8]
            .round(3)
            .to_string(index=False)
        )
    else:
        width = P["widths_um"][i - 1]
        table = spatial(data, g, width)
        path = WORKDIR / f"spatial_{width}.tsv"
        tsv(table, path)
        paths.append(path)
        print(
            table[
                table.subset.eq("base")
                & table.marker.isin(
                    [
                        "IFN",
                        "CXCL",
                        "adhesion",
                        "processing",
                        "sprout",
                        "division",
                        "Cxcl10",
                        "Aplnr",
                        "Apln",
                        "Angpt2",
                        "Pgf",
                        "Cd274",
                        "Ackr1",
                        "Cxcr4",
                    ]
                )
            ][
                [
                    "marker",
                    "s_blocks",
                    "r_blocks",
                    "s_detected_blocks",
                    "r_detected_blocks",
                    "rr",
                    "boot_lo",
                    "boot_hi",
                    "delete_lo",
                    "delete_hi",
                    "valid",
                ]
            ]
            .round(3)
            .to_string(index=False)
        )
    writej(
        WORKDIR / f"robust{i}.json",
        {
            "inputs": signed(files + [HERE / "plan.json", HERE / "tables.py", Path(__file__)]),
            "files": signed(paths),
            "job": os.environ["SLURM_JOB_ID"],
        },
    )


if __name__ == "__main__":
    run(task())
