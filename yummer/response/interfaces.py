"""Reopen the native cell masks and count shared pixel edges in the fixed tumor regions."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from arborst.common import readj, readtsv, require, sha, tsv

from ..core import CACHE, OUT, ROOT, SAMPLES, raw
from ..native import blocks
from .base import BASE, HERE, READOUTS, WORK, finish, load_cells, previous, sample, sign
from .location import guarded

CONFIG = HERE / "interfaces.json"
P = readj(CONFIG)


def adjacent_sides(im, n, stride=192):
    """Count unordered four-neighbor interfaces, including across slab seams.

    The top or left pixel owns each side. Background never counts. A second,
    directed count provides a check on every label's total interface.
    """
    pitch = n + 1
    borders = np.zeros(pitch, dtype=np.int64)
    keys, weights = [], []
    for i in range(0, im.shape[0], stride):
        top = im[i : i + stride]
        bottom = im[i + 1 : i + 1 + stride]
        for u, v in ((top[:, :-1], top[:, 1:]), (top[: len(bottom)], bottom)):
            good = (u != v) & (u != 0) & (v != 0)
            a, b = u[good], v[good]
            borders += np.bincount(a, minlength=pitch)
            borders += np.bincount(b, minlength=pitch)
            code = np.minimum(a, b).astype(np.int64) * pitch + np.maximum(a, b)
            key, count = np.unique(code, return_counts=True)
            keys.append(key)
            weights.append(count)
    key, idx = np.unique(np.concatenate(keys), return_inverse=True)
    w = np.bincount(idx.ravel(), weights=np.concatenate(weights)).astype(np.int64)
    a, b = np.divmod(key, pitch)
    control = np.bincount(a, weights=w, minlength=pitch) + np.bincount(b, weights=w, minlength=pitch)
    require(np.array_equal(control, borders) and (a < b).all() and (a > 0).all(), "Side totals")
    return a, b, w


def masks(name, cells):
    path = raw(name)[0] / "cells.zarr.zip"
    original = readj(OUT / "verification.json")
    evidence = OUT / name / "evidence.json"
    info = readj(CACHE / name / "intake.json")
    digest = sha(path)
    pitch = info["experiment"]["pixel_size"]
    n = len(cells)
    require(
        original["status"] == "verified"
        and original["files"][name + "/evidence.json"] == sha(evidence)
        and readj(evidence)["native"]["segmentation_sha256"] == digest
        and pitch == P["pixel_size"]
        and n == info["all_cells"],
        "Changed Xenium segmentation",
    )
    with ZipFile(path) as z:
        shape = json.loads(z.read("masks/1/.zarray"))["shape"]
        require(shape == info["image_shape"], "Native mask shape")
        _, _, mat = next(blocks(z, "masks/homogeneous_transform"))
        require(np.allclose(mat, np.diag([1 / pitch, 1 / pitch, 1, 1])), "Transform")
        ids = np.zeros((n, 2), np.uint32)
        for y, x, piece in blocks(z, "cell_id"):
            ids[y : y + len(piece), x : x + piece.shape[1]] = piece
        symbols = ["".join(chr(97 + int(t, 16)) for t in f"{v:08x}") + f"-{suffix}" for v, suffix in ids]
        order = pd.Index(cells.cell_id).get_indexer(symbols)
        require(np.array_equal(np.sort(order), np.arange(n)), "Label alignment")
        im = np.zeros(shape, np.uint32)
        space = np.zeros(n + 1, np.int64)
        for y, x, piece in blocks(z, "masks/1"):
            im[y : y + len(piece), x : x + piece.shape[1]] = piece
            space += np.bincount(piece.ravel(), minlength=n + 1)
    error = np.abs(space[1:] * pitch**2 - cells.area_um2.to_numpy()[order])
    require(error.max() < 0.001 and np.all(space[1:] > 0), "Vendor area check")
    a, b, count = adjacent_sides(im, n)
    print(name, n, "native labels,", len(count), "pairs, maximum area error", error.max())
    # Independently check the full interfaces of main T anchors from their own pixels.
    t = (cells.has_T & cells.region).to_numpy()[order]
    lookup = np.r_[False, t]
    checked = []
    for y in range(0, len(im), 256):
        v, u = np.nonzero(lookup[im[y : y + 256]])
        v += y
        for dy, dx in [(0, -1), (0, 1), (1, 0), (-1, 0)]:
            f, g = v + dy, u + dx
            ok = (f >= 0) & (f < shape[0]) & (g >= 0) & (g < shape[1])
            j, k = im[v[ok], u[ok]], im[f[ok], g[ok]]
            ok = (k > 0) & (k != j)
            checked.append(j[ok].astype(np.int64) * (n + 1) + k[ok])
    key, length = np.unique(np.concatenate(checked), return_counts=True)
    src, dst, w = np.r_[a, b], np.r_[b, a], np.tile(count, 2)
    keep = lookup[src]
    code = src[keep] * (n + 1) + dst[keep]
    require(
        np.array_equal(key, np.sort(code)) and np.array_equal(length, w[keep][code.argsort()]),
        "Direct pixel scan differs from the T anchor graph",
    )
    return (
        order[a - 1],
        order[b - 1],
        count,
        {
            "labels": n,
            "pixel_size_um": pitch,
            "max_area_error": float(error.max()),
            "segmentation": digest,
            "pairs": len(w) // 2,
            "T_edges_checked": len(key),
        },
    )


def local_null(flag, positive, strata, seed, draws):
    """Keep locations and the number of positive cells in each stratum fixed."""
    _, group = np.unique(strata, axis=0, return_inverse=True)
    group = group.ravel()
    n = np.bincount(group)
    h = np.bincount(group[flag], minlength=len(n))
    k = np.bincount(group[positive], minlength=len(n))
    require(h.sum() > 0 and positive.dtype == bool and flag.dtype == bool, "Missing adjacency class")
    expected = np.sum(h * k / n)
    eligible = (h > 0) & (h < n) & (k > 0) & (k < n)
    baseline = np.sum(h[~eligible] * k[~eligible] / n[~eligible])
    require(np.isclose(baseline, round(baseline)), "Non-integer fixed count")
    total = np.full(draws, round(baseline), dtype=np.int64)
    rng = np.random.default_rng(seed)
    for sel in np.array_split(np.flatnonzero(eligible), int(eligible.sum()) // 64 + 1):
        if not len(sel):
            continue
        total += rng.hypergeometric(k[sel], n[sel] - k[sel], h[sel], size=(draws, len(sel))).sum(1)
    lo, hi = np.quantile(total, [0.025, 0.975], method="inverted_cdf")
    return {
        "exposed": int(h.sum()),
        "observed": int(np.sum(flag & positive)),
        "expected": expected,
        "movable": int(h[eligible].sum()),
        "strata": int(eligible.sum()),
        "lo": int(lo),
        "hi": int(hi),
        "draws": draws,
        "seed": seed,
    }


def neighbors(a, b, eligible, sites, n):
    """Directed edges from a site to all eligible nearby cells."""
    direct = sites[a] & eligible[b]
    reverse = sites[b] & eligible[a]
    src, dst = np.r_[a[direct], b[reverse]], np.r_[b[direct], a[reverse]]
    require(np.all(src != dst) and np.all(sites[src]), "Self-neighbor")
    return src, dst, np.bincount(dst, minlength=n) > 0


def site_context(src, dst, sites, xy, roi, groups):
    """Compare adjacent cells with other local cells at the same site."""
    tree = cKDTree(xy)
    rows = np.flatnonzero(sites)
    adjacent = {i: set() for i in rows}
    for anchor, other in zip(src, dst, strict=True):
        adjacent[anchor].add(other)
    nearby = tree.query_ball_point(xy[rows], P["near_um"])
    counts = []
    for i, close in zip(rows, nearby, strict=True):
        border = adjacent[i]
        other = {j for j in close if roi[j] and j != i and j not in border}
        if not border or not other:
            continue
        counts.append(
            [len(border), len(other)]
            + [int(group[list(index)].sum()) for group in groups.values() for index in (border, other)]
        )
    d = np.asarray(counts)
    require(len(d) and np.all(d[:, :2] > 0), "No shared sites")
    out = []
    for j, label in enumerate(groups):
        z = d[:, 2 + 2 * j : 4 + 2 * j] / d[:, :2]
        out.append(
            {
                "group": label,
                "matched_sites": len(d),
                "border": float(z[:, 0].mean()),
                "vicinity": float(z[:, 1].mean()),
                "n_border": int(d[:, 0].sum()),
                "n_local": int(d[:, 1].sum()),
            }
        )
    return out


def analyze(name):
    version = BASE / "verification.json"
    record = previous(version)
    require(record["study"] == "yummer-response-1", "Verify the response study first")
    c = load_cells(name)
    roi = c.region.to_numpy()
    ref, refs = guarded(name, c)
    sources = [
        *refs,
        WORK / name / "cells.parquet",
        WORK / name / "reads.npz",
        CACHE / name / "intake.json",
        HERE / "location.py",
        HERE / "base.py",
    ]
    audit = readj(BASE / "audit.json")["inputs"]
    require(
        all(audit.get(path) == s for path, s in sign(sources).items()),
        "Evidence differs from the main response analysis",
    )
    with np.load(WORK / name / "reads.npz") as r:
        read = r["counts"]
        breadth = r["detected"]
    marker = list(READOUTS).index("division")
    cycle = (read[:, marker] >= 3) & (breadth[:, marker] >= 2)
    cd8 = read[:, list(READOUTS).index("CD8")] > 0
    ccr = read[:, list(READOUTS).index("Ccr2")] > 0
    xy = c[["x_um", "y_um"]].to_numpy(dtype=float)
    tumor = roi & (c.group.to_numpy() == "tumor")
    myeloid = roi & (c.group.to_numpy() == "myeloid")
    t = roi & c.has_T.to_numpy()
    n = len(c)
    groups = {
        "all_T": (t, tumor, myeloid),
        "exclusive_T": (roi & (c.group.to_numpy() == "T"), tumor, myeloid),
        "CD8_T": (t & cd8, tumor, myeloid),
        "reference": (ref == "T", ref == "tumor", ref == "myeloid"),
    }
    require(list(groups) == P["lineages"], "Lineage plan")
    a, b, w, checks = masks(name, c)
    graphs = {f"sides_{i}": (a[w >= i], b[w >= i]) for i in P["sides"]}
    tree = cKDTree(xy)
    for radius in P["radius_um"]:
        # Only T sites act as origins. Deduplicate adjacent T sites.
        idx = np.flatnonzero(t | (ref == "T"))
        linked = tree.query_ball_point(xy[idx], radius)
        u = np.repeat(idx, [len(lst) for lst in linked])
        v = np.concatenate(linked)
        sel = (v != u) & ((u < v) | ~(t | (ref == "T"))[v])
        graphs[f"radius_{radius}"] = (u[sel], v[sel])
    primary = "sides_" + str(P["sides"][0])
    u, v = graphs[primary]
    degree = np.bincount(np.r_[u, v], minlength=n)
    area = np.digitize(c.area_um2, P["area_bins_um2"])
    depth = np.digitize(c.depth.to_numpy() - read[:, marker], P["depth_bins"])
    items, context, draws = [], [], []
    for kind, (u, v) in graphs.items():
        for key, (sites, targets, mys) in groups.items():
            require(
                not (sites & targets).any() and np.all(roi[sites | targets | mys]),
                "Conflicting lineage labels",
            )
            src, dst, exposed = neighbors(u, v, roi, sites, n)
            contact = targets & exposed
            tumor_pairs = targets[dst]
            active = targets & cycle
            lines = {
                "tumor": targets,
                "dividing": active,
                "myeloid": mys,
                "CCR2": mys & ccr,
            }
            items.append(
                dict(
                    sample=name,
                    graph=kind,
                    sites=key,
                    n_sites=int(sites.sum()),
                    tumor=int(targets.sum()),
                    division=int(active.sum()),
                    exposed=int(contact.sum()),
                    div_exposed=int((contact & cycle).sum()),
                    pairs=int(tumor_pairs.sum()),
                    div_pairs=int((tumor_pairs & cycle[dst]).sum()),
                    **{"next_to_" + k: len(np.unique(src[select[dst]])) for k, select in lines.items()},
                )
            )
            if kind == primary:
                for row in site_context(src, dst, sites, xy, roi, lines):
                    context.append(dict(sample=name, sites=key, **row))
            settings = [(P["grids_um"][0], False, False)]
            if kind == primary and key == "all_T":
                settings.extend([(j, False, False) for j in P["grids_um"][1:]])
                settings.extend([(settings[0][0], True, False), (settings[0][0], False, True)])
            for width, shift, degree_adjust in settings:
                loc = np.floor(xy / width + (0.5 if shift else 0))
                columns = [loc[:, 0], loc[:, 1], area, depth]
                if degree_adjust:
                    columns.append(np.digitize(degree, P["degree_bins"]))
                strata = np.column_stack(columns).astype(int)
                draws.append(
                    dict(
                        sample=name,
                        graph=kind,
                        sites=key,
                        width=width,
                        shift=shift,
                        degree=degree_adjust,
                        **local_null(
                            exposed[targets],
                            cycle[targets],
                            strata[targets],
                            P["seed"] + SAMPLES.index(name) * 100 + len(draws),
                            P["draws"],
                        ),
                    )
                )
    links = pd.DataFrame(items)
    require(
        (links.div_exposed <= links.exposed).all()
        and (links.next_to_dividing <= links.next_to_tumor).all()
        and (links.pairs >= links.exposed).all()
        and (links.pairs >= links.next_to_tumor).all(),
        "Edge totals",
    )
    overlap = (
        readtsv(BASE / "overlap.tsv")
        .query("sample == @name and group == 'tumor' and depth == 0")
        .iloc[0]
    )
    check = links.query("graph == 'radius_50' and sites == 'all_T'").iloc[0]
    reach = (
        readtsv(BASE / "thinning.tsv")
        .query(
            "sample == @name and origins == 'tumor' and landmark == 'T_core' and radius == 50 and unit == 'area'"
        )
        .iloc[0]
    )
    require(
        check.division == overlap.division
        and check.tumor == overlap.n
        and np.isclose(check.exposed / check.tumor, reach.measured)
        and check.n_sites == readj(BASE / "summary.json")["cells"][name]["T"],
        "Disagreement with 50 micrometre measurements",
    )
    folder = BASE / name
    files = []
    for kind, tab in [
        ("interfaces", links),
        ("interface_local", pd.DataFrame(context)),
        ("interface_null", pd.DataFrame(draws)),
    ]:
        path = folder / (kind + ".tsv")
        tsv(tab, path)
        files.append(path)
    finish(
        folder / "interfaces.json",
        files,
        [
            version,
            CONFIG,
            Path(__file__),
            ROOT / "yummer/native.py",
            ROOT / "yummer/core.py",
            OUT / name / "evidence.json",
            HERE / "base.py",
            HERE / "location.py",
        ],
        study=P["study"],
        sample=name,
        checks=checks,
        inputs_in_primary_audit=sign(sources),
    )
    print(links[links.graph == primary].to_string(index=False))


if __name__ == "__main__":
    analyze(sample())
