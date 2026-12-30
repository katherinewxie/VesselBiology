"""Locate immune landmarks and compare similarly sampled neighborhoods within each section."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

from arborst.common import readj, require, sha, tsv

from .base import BASE, HERE, SEED, WORK, columns, finish, per10k, ratio, sample
from .robust import KEYS, prepare

EXTRA = readj(HERE / "discovery.json")["genes"].split()
PROBES = [
    "division",
    "synthesis",
    "IFN",
    "Ccl2",
    "Ccl7",
    "Cd274",
    "chemo_T",
    "glycolysis_hypoxia",
    "Mki67",
    "Axl",
    "Ngf",
    "Igf2bp1",
    "Lgals9",
    "Vegfa",
    "Arg1",
    "Ccr2",
    "Mmp12",
]
UMI = [0, 100, 200, 300, 450, 600, 800, 1000, 1250, 1600, 2000, 3000]


def guarded(name, c):
    p = WORK / "refcheck" / name / "calls.npz"
    record = BASE / "refcheck" / name / "transfer.json"
    require(readj(record)["cache"] == sha(p), "Changed public mapping")
    with np.load(p) as a:
        labels = a["guard"]
    require(np.array_equal(c.region.to_numpy(), labels != "outside"), "Reference mapping scope")
    return labels, [p, record]


def stratum(c, width, size=False, shift=False):
    x, y = (c[k].to_numpy() for k in ("x_um", "y_um"))
    d = width / 2 if shift else 0
    loc = ((y + d) // width).astype(int) * 1000 + ((x + d) // width).astype(int)
    lib = np.digitize(c.depth.to_numpy(), UMI)
    return (
        loc * 1000 + lib * 100 + (np.digitize(c.area_um2.to_numpy(), [50, 80, 120, 180]) if size else 0)
    )


def paired(labels, strata, values, blocks, seed=0, perm=0):
    """Equal weight per cell within stratum, harmonic cell mass across common strata.

    Under local randomization only the binary labels move. Counts in each stratum
    stay fixed, as do locations and the observed states, including their covariance.
    """
    labels = np.asarray(labels, bool)
    require(np.isfinite(values).all() and len(values) == len(labels), "Invalid local profiles")
    if not len(labels):
        return None
    _, ids = np.unique(strata, return_inverse=True)
    n = np.bincount(ids)
    n1 = np.bincount(ids, weights=labels).astype(int)
    valid = (n1 > 0) & (n1 < n)
    keep = valid[ids]
    if not keep.any():
        return None
    m = labels[keep]
    _, h = np.unique(ids[keep], return_inverse=True)
    n, n1 = n[valid], n1[valid]
    p = (n1 / n)[h]
    w = m.astype(float) - p
    mass = np.sum(w[m])
    require(mass > 0 and abs(w.sum()) < 1e-8, "No common weight")
    z = values[keep]
    v1, v0 = (w * m) @ z / mass, (-w * ~m) @ z / mass
    delta = v1 - v0
    low, high = np.full_like(v1, np.nan), np.full_like(v1, np.nan)
    if perm:
        rng = np.random.default_rng(seed)
        null = np.zeros((perm, z.shape[1]))
        # Sample without replacement within each local stratum. Select the rarer class.
        ordering = np.argsort(h, kind="stable")
        start = 0
        for count, one in zip(n, n1, strict=True):
            local = z[ordering[start : start + count]]
            center = local - local.mean(axis=0)
            take = min(one, count - one)
            choice = rng.permuted(np.broadcast_to(np.arange(count), (perm, count)), axis=1)[:, :take]
            null += (1 if one <= count - one else -1) * center[choice].sum(axis=1)
            start += count
        low, high = np.quantile(null / mass, [0.025, 0.975], axis=0)
    return {
        "pool1": int(labels.sum()),
        "pool0": int((~labels).sum()),
        "n1": int(m.sum()),
        "n0": int((~m).sum()),
        "strata": len(n),
        "eff1": mass**2 / (w[m] ** 2).sum(),
        "eff0": mass**2 / (w[~m] ** 2).sum(),
        "blocks": len(np.unique(blocks[keep])),
        "first": v1,
        "second": v0,
        "difference": delta,
        "shuffle_lo": low,
        "shuffle_hi": high,
        "permutations": perm,
    }


def flatten(info, targets, **meta):
    if info is None:
        return []
    return [
        dict(
            **meta, marker=key, **{k: v[j] if isinstance(v, np.ndarray) else v for k, v in info.items()}
        )
        for j, key in enumerate(targets)
    ]


def point_summary(c, sel, xy, read, ref, area):
    roi = c.region.to_numpy()
    has_t = roi & sel["has_T"]
    rna = np.column_stack([read[k] for k in PROBES])
    lib = c.depth.to_numpy()
    edge = c.edge.to_numpy()
    block = np.floor(xy[:, 1] / 800) * 1000 + np.floor(xy[:, 0] / 800)
    anchor_sets = {
        "T_core": has_t,
        "T_single": roi & sel["T"],
        "T_CD8": roi & sel["CD8_T"],
        "T_guard": ref == "T",
        "T_all_tissue": c.main.to_numpy() & sel["has_T"],
        "myeloid": roi & sel["myeloid"],
        "myeloid_Ccr2": roi & sel["myeloid"] & (read["Ccr2"] > 0),
    }
    groups = {
        "tumor": roi & sel["tumor"],
        "myeloid": roi & sel["myeloid"],
        "guard_tumor": ref == "tumor",
        "inner_tumor": c.inner.to_numpy() & sel["tumor"],
        "both_tumor": c.both.to_numpy() & sel["tumor"],
    }
    kernel = np.column_stack([per10k(rna, np.maximum(lib[:, None], 1)), lib, edge, c.wall_um.to_numpy()])
    endpoints = PROBES + ["depth", "edge_um", "wall_um"]
    rows, ratio_rows, comparisons, walls = [], [], [], []
    tumor = groups["tumor"]
    for key, landmark in anchor_sets.items():
        tree = cKDTree(xy[landmark])
        dist = tree.query(xy, k=1)[0]
        for group, pool in groups.items():
            if group == "myeloid" and key.startswith("myeloid"):
                continue
            use = pool & ~landmark
            for cutoff in (20, 25, 50, 100, 150):
                inside = use & (dist <= cutoff)
                outside = use & (dist > cutoff)
                rows.append(
                    {
                        "landmark": key,
                        "group": group,
                        "sites": int(landmark.sum()),
                        "radius": cutoff,
                        "n": int(use.sum()),
                        "near": int(inside.sum()),
                        "share": inside.sum() / use.sum(),
                        "median": np.median(dist[use]),
                        "p90": np.quantile(dist[use], 0.90),
                    }
                )
                if group != "tumor" or cutoff not in [25, 50, 100]:
                    continue
                for side, chosen in [("near", inside), ("far", outside)]:
                    for m in PROBES:
                        z = read[m][chosen].sum()
                        den = lib[chosen].sum()
                        ratio_rows.append(
                            {
                                "landmark": key,
                                "radius": cutoff,
                                "band": side,
                                "marker": m,
                                "n": chosen.sum(),
                                "count": z,
                                "genic": den,
                                "rate": 1e4 * z / den if den else None,
                            }
                        )
        for cut in (25, 50, 100):
            for width, shift, bysize in [
                (200, False, False),
                (200, True, False),
                (400, False, False),
                (200, False, True),
            ]:
                near = dist <= cut
                use = tumor & ~landmark & (dist <= 3 * cut)
                primary = width == 200 and not shift and not bysize and cut == 50
                m = paired(
                    near[use],
                    stratum(c, width, bysize, shift)[use],
                    kernel[use],
                    block[use],
                    seed=SEED + cut,
                    perm=999 if primary and key in ("T_core", "T_single", "myeloid_Ccr2") else 0,
                )
                comparisons.extend(
                    flatten(
                        m,
                        endpoints,
                        anchor=key,
                        view="tumor",
                        radius=cut,
                        width=width,
                        offset=shift,
                        size=bysize,
                    )
                )
    for key, landmark in {**anchor_sets, "tumor": tumor, "all": roi}.items():
        for relation, k in [("wall", "wall_um"), ("multicell", "multi_um"), ("edge", "edge")]:
            v = c[k].to_numpy()
            for r in [25, 50, 100, 200]:
                use = landmark & roi
                far = v > r
                walls.append(
                    {
                        "landmark": key,
                        "relation": relation,
                        "radius": r,
                        "n": use.sum(),
                        "near": (use & ~far).sum(),
                        "far": (use & far).sum(),
                        "near_share": (use & ~far).sum() / use.sum(),
                        "median": np.median(v[use]),
                        "near_pool": (roi & ~far).sum(),
                        "far_pool": (roi & far).sum(),
                    }
                )
    # Compare T landmarks with local non-T cells of similar depth near the same wall geometry.
    for key in ["T_core", "T_single", "T_guard", "myeloid", "myeloid_Ccr2"]:
        landmarks = anchor_sets[key]
        use = roi & (lib >= 50)
        cols = [c.wall_um.to_numpy(), c.multi_um.to_numpy(), edge]
        variables = ["wall_um", "multi_um", "edge_um"]
        for label, v in zip(variables[:], cols[:], strict=True):
            cols.append(100.0 * (v <= 50))
            variables.append(label + "_near50_pct")
        m = paired(
            landmarks[use],
            stratum(c, 200)[use],
            np.column_stack(cols)[use],
            block[use],
            seed=SEED + 33,
            perm=999,
        )
        comparisons.extend(
            flatten(
                m, variables, anchor=key, view="wall", radius=50, width=200, offset=False, size=False
            )
        )
    return {
        "reach": pd.DataFrame(rows),
        "near": pd.DataFrame(ratio_rows),
        "local": pd.DataFrame(comparisons),
        "walls": pd.DataFrame(walls),
    }


def recipient(c, sel, xy, read, ref):
    """Ligand neighborhood of receptor-positive vs receptor-undetected myeloid cells."""
    roi = c.region.to_numpy()
    lib = c.depth.to_numpy()
    block = np.floor(xy[:, 1] / 800) * 1000 + np.floor(xy[:, 0] / 800)
    sender = roi & sel["tumor"]
    features = [
        "Ccl2",
        "Ccl7",
        "Ccl12",
        "division",
        "IFN",
        "Cd274",
        "chemo_T",
        "Ngf",
        "Igf2bp1",
        "glycolysis_hypoxia",
    ]
    own = ["Arg1", "Mrc1", "Mmp12", "Mmp13", "Cd274", "IFN", "division", "Ccl2", "chemo_T", "Trem2"]
    mat = np.column_stack(
        [np.ones(len(c)), lib, *[read[k] for k in features], read["Ccl2"] > 0, read["Ccl2"] >= 3]
    )
    model = cKDTree(xy[sender])
    own_mat = np.column_stack(
        [
            per10k(np.column_stack([read[k] for k in own]), np.maximum(1, lib[:, None])),
            lib,
            c.wall_um,
            c.edge,
        ]
    )
    table = []
    marg = []
    for key, candidate in [
        ("myeloid", sel["myeloid"]),
        ("has_myeloid", sel["has_myeloid"]),
        ("guard", ref == "myeloid"),
    ]:
        use = roi & candidate
        ii = np.flatnonzero(use)
        links = cKDTree(xy[use]).sparse_distance_matrix(model, 100, output_type="coo_matrix")
        for a, b in [(10, 50), (0, 25), (20, 75), (50, 100)]:
            ok = (links.data > a) & (links.data <= b)
            conn = sparse.csr_matrix(
                (np.ones(ok.sum()), (links.row[ok], links.col[ok])), shape=links.shape
            )
            sums = conn @ mat[sender]
            pass0 = (sums[:, 0] >= 3) & (sums[:, 1] >= 500)
            nei = per10k(sums[:, 2 : 2 + len(features)], sums[:, 1, None])
            values = np.column_stack([nei, 100 * ratio(sums[:, -2:], sums[:, 0, None]), sums[:, 0]])
            names = features + ["Ccl2_detected_pct", "Ccl2_three_pct", "neighbors"]
            for threshold in [1, 2]:
                yes = read["Ccr2"][ii] >= threshold
                no = read["Ccr2"][ii] == 0
                take = pass0 & (yes | no)
                for lab, group in [("positive", yes), ("zero", no)]:
                    w = group & take
                    if w.any():
                        for gene in ["Ccl2", "Ccl7", "Ccl2_three_pct"]:
                            marg.append(
                                {
                                    "group": key,
                                    "inner": a,
                                    "outer": b,
                                    "threshold": threshold,
                                    "condition": lab,
                                    "marker": gene,
                                    "total": group.sum(),
                                    "n": w.sum(),
                                    "mean": values[w, names.index(gene)].mean(),
                                }
                            )
                for width, shift in [(200, False), (200, True), (400, False)]:
                    prim = (a, b, width, shift, threshold) == (10, 50, 200, False, 1)
                    stats = paired(
                        yes[take],
                        stratum(c, width, shift=shift)[ii][take],
                        values[take],
                        block[ii][take],
                        seed=SEED + 100,
                        perm=999 if prim else 0,
                    )
                    table.extend(
                        flatten(
                            stats,
                            names,
                            group=key,
                            inner=a,
                            outer=b,
                            width=width,
                            offset=shift,
                            threshold=threshold,
                            view="neighbor",
                        )
                    )
        yes = read["Ccr2"][ii] > 0
        stats = paired(yes, stratum(c, 200)[ii], own_mat[ii], block[ii], seed=SEED + 2, perm=999)
        table.extend(
            flatten(
                stats,
                own + ["depth", "wall_um", "edge_um"],
                group=key,
                inner=0,
                outer=0,
                width=200,
                offset=False,
                threshold=1,
                view="anchor",
            )
        )
    return {"receptor": pd.DataFrame(table), "unmatched": pd.DataFrame(marg)}


def run(name):
    c, y, _, sel, area, x, g = prepare(name)
    ref, paths = guarded(name, c)
    xy = c[["x_um", "y_um"]].to_numpy(float)
    read = {k: y[:, i] for i, k in enumerate(KEYS)}
    for key in EXTRA:
        if key not in read:
            read[key] = x[:, columns(g, [key])].toarray().ravel()
    output = point_summary(c, sel, xy, read, ref, area)
    print(output["reach"].query("radius==50 and group=='tumor'").round(3).to_string(index=False))
    output.update(recipient(c, sel, xy, read, ref))
    files = []
    for k, d in output.items():
        f = BASE / name / (k + ".tsv")
        tsv(d, f)
        files.append(f)
    p = output["receptor"]
    print(
        p.query(
            "view=='neighbor' and threshold==1 and inner==10 and not offset and width==200 and marker in ['Ccl2','Ccl7']"
        )
        .round(3)
        .to_string(index=False)
    )
    finish(
        WORK / name / "location.json",
        files,
        [
            Path(__file__),
            HERE / "followup.json",
            HERE / "discovery.json",
            HERE / "base.py",
            HERE / "robust.py",
            HERE / "expression.py",
            WORK / name / "cells.json",
            *paths,
        ],
        name=name,
        sizes={k: len(v) for k, v in output.items()},
    )


if __name__ == "__main__":
    run(sample())
