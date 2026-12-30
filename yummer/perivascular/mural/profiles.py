"""Profile proximity and exact chance support conditioned on local RNA depth and cell positions."""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.special import gammaln

from arborst.common import readj, require, sha, tsv

from ...response.base import finish, sample
from ...tumor.matrices import O
from ...tumor.measure import load_wall
from .base import HERE, SAVE, WORK, depth_strata, field, stage, territories

TESTED = [
    "mural",
    "channel",
    "contractile",
    "fibro",
    "clean_mural",
    "clean_channel",
    "clean_fibro",
    "mural_only",
    "fibro_only",
    "independent_mural",
    "independent_fibro",
]
RADII = [10, 25]
GRIDS = [200, 400, 800]
SETS = [
    "all",
    "one",
    "two_three",
    "multi",
    "four",
    "complete",
    "inner",
    "multi_inner",
    "compact",
    "ribbon",
    "junction",
]


def links(ids, profiles, xy, radius):
    """Find every profile/cell link within an inclusive radius on the integer grid.

    Coordinates in xy are integer column and row. Wall pixels are compared to the
    integer pixel containing each centroid, matching the archived distance map.
    Distances are stored squared, including exact zero links.
    """
    boxes = ndi.find_objects(ids)
    tree = cKDTree(xy)
    row, col, d2 = [], [], []
    for i, pid in enumerate(profiles):
        box = boxes[pid - 1]
        y, x = np.nonzero(ids[box] == pid)
        pixels = np.column_stack([x + box[1].start, y + box[0].start])
        center = (pixels.min(0) + pixels.max(0)) / 2
        maxdist = np.linalg.norm(pixels.max(0) - center) + radius + 1
        possible = np.asarray(tree.query_ball_point(center, maxdist), dtype=int)
        if not len(possible):
            continue
        d = cKDTree(pixels).query(xy[possible])[0]
        select = d <= radius
        col.extend(possible[select])
        row.extend([i] * int(select.sum()))
        d2.extend(np.rint(d[select] ** 2).astype(int))
    return np.array(row, dtype=int), np.array(col, dtype=int), np.array(d2, dtype=int)


def relation(row, col, d2, radius, shape, exclusive=False):
    """When exclusive, resolve exact ties by the smallest retained profile index."""
    which = np.flatnonzero(d2 <= radius**2)
    if exclusive:
        order = np.lexsort((row[which], d2[which], col[which]))
        selected = which[order]
        first = np.unique(col[selected], return_index=True)[1]
        which = selected[first]
    result = sparse.csr_matrix(
        (np.ones(len(which), dtype=np.int64), (row[which], col[which])), shape=shape
    )
    require(result.nnz == len(which), "Duplicated profile-cell pairs")
    return result


def log_none(n, k, m):
    """Log P[zero positives] with population n, positives k and draws m."""
    require(np.all((k >= 0) & (k <= n) & (m >= 0) & (m <= n)), "Invalid local hypergeometric support")
    impossible = m > n - k
    p = gammaln(n - k + 1) - gammaln(np.maximum(1, n - k - m + 1)) - gammaln(n + 1) + gammaln(n - m + 1)
    return np.where(impossible, -np.inf, np.where((k == 0) | (m == 0), 0.0, np.minimum(p, 0.0)))


def expected(link, labels, z):
    """Compute each profile's marginal probability under stratified label permutations.

    Local cell labels, including co-positives, move only among eligible cell positions.
    Each neighborhood samples positions without replacement in each represented stratum.
    """
    require(link.shape[1] == len(z) == len(labels), "Profile strata length mismatch")
    _, idx = np.unique(z, return_inverse=True)
    bucket = sparse.csr_matrix((np.ones(len(z), dtype=np.int64), (np.arange(len(z)), idx)))
    n = np.bincount(idx)
    positives = bucket.T @ labels
    groups = (link @ bucket).tocoo()
    logp = log_none(n[groups.col, None], positives[groups.col], groups.data[:, None])
    logs = np.zeros((link.shape[0], labels.shape[1]))
    np.add.at(logs, groups.row, logp)
    p = -np.expm1(logs)
    require(np.all((p >= 0) & (p <= 1)), "Invalid expected probability")
    return p


def strata(table):
    interior = table.margin_um.to_numpy() > table.radius_um.to_numpy()
    multi = table.n_cells.to_numpy() >= 2
    return {
        "all": np.ones(len(table), bool),
        "one": ~multi,
        "two_three": multi & (table.n_cells.to_numpy() < 4),
        "multi": multi,
        "four": table.n_cells.to_numpy() >= 4,
        "complete": table.fraction_inside.to_numpy() == 1,
        "inner": interior,
        "multi_inner": interior & multi,
        **{k: table.profile_class.to_numpy() == k for k in ["compact", "ribbon", "junction"]},
    }


def profile_table(name, c):
    ids, _, raw, _, p, _ = load_wall(name, "base")
    _, masks = territories(name)
    roi = masks["main"]
    membership = O / name / "profile_membership.tsv"
    verified = readj(O / "verification.json")
    require(
        sha(membership) == verified["local"][f"{name}/profile_membership.tsv"], "Profile release changed"
    )
    ref = pd.read_csv(membership, sep="\t")
    inside = roi[p.anchor_y_um.to_numpy().astype(int), p.anchor_x_um.to_numpy().astype(int)]
    require(
        np.array_equal(p.profile_id, ref.profile_id) and np.array_equal(inside, ref.anchor_inside),
        "Profile keys",
    )
    meta = ref[inside].reset_index(drop=True)
    local = p.local_id.to_numpy()[inside]
    margin = ndi.distance_transform_edt(np.pad(roi, 1))[1:-1, 1:-1]
    minimum = ndi.minimum(margin, labels=ids, index=local)
    meta["margin_um"] = minimum
    meta["direct_um2"] = np.bincount(ids[raw.astype(bool)], minlength=len(p) + 1)[local]
    meta["sample"] = name
    meta["block"] = meta.anchor_y_um.astype(int) // 800 * 100000 + meta.anchor_x_um.astype(int) // 800
    require(len(meta) == verified["counts"][name]["profiles"], "Profile count mismatch")
    sites = c[c.eligible & c.region].reset_index(drop=True)
    xy = sites[["x_um", "y_um"]].to_numpy().astype(int)
    row, col, d2 = links(ids, local, xy, max(RADII))
    require(
        np.all(sites.wall_um.to_numpy()[col] <= np.sqrt(d2) + 1e-8),
        "Cell closer to component than to full wall",
    )
    y = sites[TESTED].to_numpy(dtype=np.int64)
    depth = sites.depth.to_numpy(dtype=int)
    tables = []
    for radius in RADII:
        for exclusive in (False, True):
            link = relation(row, col, d2, radius, (len(meta), len(sites)), exclusive)
            counts = link @ y
            tab = meta.copy()
            tab["radius_um"] = radius
            tab["exclusive"] = exclusive
            tab["eligible_n"] = np.asarray(link.sum(1)).ravel()
            tab["eligible_genic"] = link @ depth
            for j, k in enumerate(TESTED):
                tab[k] = counts[:, j]
            for width in GRIDS:
                strata = field(sites, width) * 100 + depth_strata(depth)
                probs = expected(link, y, strata)
                for j, k in enumerate(TESTED):
                    tab[f"p{width}_" + k] = probs[:, j]
            tables.append(tab)
    return pd.concat(tables, ignore_index=True)


def aggregate(table):
    rows = []
    for (name, radius, exclusive), x in table.groupby(["sample", "radius_um", "exclusive"]):
        area = readj(O / "verification.json")["counts"][name]["area"]
        for subset, use in strata(x).items():
            y = x.loc[use]
            if len(y) == 0:
                continue
            for group in TESTED:
                positive = y[group].to_numpy() > 0
                n = int(positive.sum())
                rows.append(
                    dict(
                        sample=name,
                        radius_um=radius,
                        exclusive=exclusive,
                        subset=subset,
                        group=group,
                        area_um2=area,
                        profiles=len(y),
                        supported=n,
                        supported_mm2=n * 1e6 / area,
                        pct=100 * n / len(y),
                        links=int(y[group].sum()),
                        eligible_links=int(y.eligible_n.sum()),
                        profiles_with_eligible=int((y.eligible_n > 0).sum()),
                        direct_um2=y.direct_um2.sum(),
                        profile_area_um2=y.area_um2.sum(),
                        blocks=y.block.nunique(),
                        positive_blocks=y.block[positive].nunique(),
                        **{f"expected_pct_{w}": 100 * y[f"p{w}_" + group].mean() for w in GRIDS},
                    )
                )
    return pd.DataFrame(rows)


def run(name):
    out = SAVE / name
    scratch = WORK / name
    c, _ = stage(name)
    table = profile_table(name, c)
    result = aggregate(table)
    for exclusive in [True, False]:
        subset = result[
            (result.group == "mural") & (result.radius_um == 10) & (result.exclusive == exclusive)
        ]
        print(
            name,
            "exclusive",
            exclusive,
            subset[["subset", "profiles", "supported", "pct", "expected_pct_400"]]
            .round(2)
            .to_string(index=False),
        )
    table.to_parquet(scratch / "profiles.parquet", index=False)
    tsv(result, out / "profiles.tsv")
    finish(
        scratch / "profile.json",
        [out / "profiles.tsv", scratch / "profiles.parquet"],
        [
            HERE / "profiles.py",
            HERE / "base.py",
            HERE / "plan.json",
            scratch / "measured.json",
            O / name / "profile_membership.tsv",
        ],
        name=name,
    )


if __name__ == "__main__":
    run(sample())
