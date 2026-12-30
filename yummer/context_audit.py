"""Post hoc tissue comparability checks, independent of vessel outcomes in field selection."""

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csc_matrix, csr_matrix
from scipy.spatial.distance import cdist

from arborst.common import digest, readj, require, sha, tsv, writej

from .balance import estimates
from .core import CACHE, GENES, HERE, OUT, ROOT, SAMPLES, check, hashes, private, raw
from .tiles import anatomy, by_pixel, compute

PLAN = readj(HERE / "context_plan.json")
SOURCES = [
    "yummer/context_audit.py",
    "yummer/context_plan.json",
    "yummer/tiles.py",
    "yummer/balance.py",
    "yummer/core.py",
    "yummer/plan.json",
]


def matrix(name, d):
    a = anatomy(name)
    cache = CACHE / name
    input_record = readj(cache / "intake.json")
    require((d.width_um == 200).all() and d.index.is_unique and len(GENES) == 60, "Field/marker roster")
    dapi = np.load(cache / "dapi.npy", mmap_mode="r")
    idx = (d.row.to_numpy() * int(np.ceil(a.grid.shape[1] / 200)) + d.col.to_numpy()).astype(int)
    area = by_pixel(a.mask, 200, 0)[idx]
    require(np.array_equal(area, d.area), "Area for DAPI measurement changed")
    d["dapi"] = by_pixel(dapi * a.mask, 200, 0)[idx] / area
    ixiy = np.floor((a.cells[["x_um", "y_um"]].to_numpy() - a.grid.origin) / 200).astype(int)
    tile = pd.MultiIndex.from_frame(d[["col", "row"]]).get_indexer(pd.MultiIndex.from_arrays(ixiy.T))
    require(
        (tile >= 0).all() and np.array_equal(np.bincount(tile, minlength=len(d)), d.cells),
        "Centroid to field key mismatch",
    )
    source = raw(name)[0] / "cell_feature_matrix.h5"
    require(sha(source) == input_record["sources"][source.name], "Count matrix changed")
    with h5py.File(source, "r") as f:
        h = f["matrix"]
        key = pd.Index(h["barcodes"].asstr()[:])
        which = key.get_indexer(a.cells.cell_id)
        require(key.is_unique and (which >= 0).all(), "Cell barcode join")
        features = h["features"]
        gene = features["feature_type"].asstr()[:] == "Gene Expression"
        symbols = features["name"].asstr()[:]
        m = csc_matrix((h["data"][:], h["indices"][:], h["indptr"][:]), shape=h["shape"][:])
        agg = csr_matrix((np.ones(len(tile), dtype=np.int64), (tile, which)), shape=(len(d), len(key)))
        counts = (agg @ m.T).toarray()
        require(
            np.array_equal(
                counts[:, gene].sum(axis=1),
                np.bincount(tile, weights=a.cells.transcript_counts, minlength=len(d)),
            ),
            "Pooled Q20 counts mismatch",
        )
        remaining = np.flatnonzero(gene & ~np.isin(symbols, GENES))
        remaining = remaining[np.argsort(symbols[remaining])]
        ids = symbols[remaining].tolist()
        require(len(ids) == len(set(ids)) == 5006 - len(GENES), "Shared non-selected genes")
        return counts[:, remaining], digest(ids)


def hellinger(counts):
    """Symmetric Hellinger distance of empirical gene compositions, on [0,1]."""
    require((counts.sum(axis=1) > 0).all() and (counts >= 0).all(), "Missing RNA")
    q = np.sqrt(counts / counts.sum(axis=1, keepdims=True))
    # The inner product is the Bhattacharyya coefficient of the rows.
    d = np.sqrt(np.maximum(0, 1 - q @ q.T))
    np.fill_diagonal(d, 0.0)
    # Verify distances against the direct square-root definition on separated rows.
    pick = np.arange(0, len(counts), max(1, len(counts) // 10))
    require(
        np.allclose(cdist(q[pick], q) / np.sqrt(2), d[pick], atol=1e-7), "Hellinger calculation failed"
    )
    return d


def thin_distances(counts, n, draws, seed):
    require(counts.sum(axis=1).min() >= n, "Insufficient RNA in eligible fields")
    total = np.zeros((len(counts), len(counts)))
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        sample = np.stack([rng.multivariate_hypergeometric(row, n) for row in counts])
        require((sample.sum(axis=1) == n).all() and np.all(sample <= counts), "Subsample disagreement")
        total += hellinger(sample)
    return total / draws


def match(distance, valid, limit):
    require(
        distance.shape == valid.shape and (distance >= 0).all() and (distance <= 1 + 1e-8).all(),
        "Matching input range",
    )
    allow = valid & (distance <= limit)
    costs = np.where(allow, distance, min(distance.shape) + 1)
    i, j = linear_sum_assignment(costs)
    i, j = i[allow[i, j]], j[allow[i, j]]
    require(len(set(i)) == len(i) == len(set(j)), "Pairs reused")
    return i, j


def audit(df, counts, method):
    sizes = [len(d) for d in df]
    f = pd.concat(df, ignore_index=True)
    if method == "rarefied":
        dist = thin_distances(counts, PLAN["molecules_per_field"], PLAN["draws"], PLAN["seed"])
    else:
        require(method == "all", "Invalid molecular distance")
        dist = hellinger(counts)
    edge = f.edge_um.to_numpy()
    valid = np.abs(edge[:, None] - edge[None, :]) <= PLAN["edge_caliper_um"]
    xy = f[["x_um", "y_um"]].to_numpy()
    separate = cdist(xy, xy) >= PLAN["min_separation_um"]
    same = np.equal.outer(f["sample"].to_numpy(), f["sample"].to_numpy())
    within = np.where(same & valid & separate, dist, np.inf).min(axis=1)
    across = np.where(~same & valid, dist, np.inf).min(axis=1)
    nearest = pd.DataFrame(
        {
            "method": method,
            "sample": f["sample"],
            "field": np.concatenate([t.index.to_numpy() for t in df]),
            "within": np.where(np.isfinite(within), within, np.nan),
            "across": np.where(np.isfinite(across), across, np.nan),
        }
    )
    sections = []
    threshold = []
    for part in np.split(np.arange(len(f)), [sizes[0]]):
        inside = within[part]
        between = across[part]
        good = np.isfinite(inside)
        other = np.isfinite(between)
        paired = good & other
        threshold.append(float(np.quantile(inside[good], PLAN["quantile"])))
        sections.append(
            {
                "fields": len(part),
                "within_n": good.sum(),
                "across_n": other.sum(),
                "both_n": paired.sum(),
                "nearest_within_median": np.median(inside[good]),
                "nearest_across_median": np.median(between[other]),
                "within_limit": threshold[-1],
                "across_closer": int((between[paired] < inside[paired]).sum()),
                "within_closer": int((inside[paired] < between[paired]).sum()),
                "nearest_across_min": between[other].min(),
            }
        )
    limit = min(threshold)
    ix = np.s_[: sizes[0], sizes[0] :]
    i, j = match(dist[ix], valid[ix], limit)
    pairs = pd.DataFrame(
        {
            "s_field": df[0].index.to_numpy()[i],
            "r_field": df[1].index.to_numpy()[j],
            "distance": dist[ix][i, j],
            "method": method,
        }
    )
    matched = (
        [compute(t.iloc[idx], np.ones(len(idx))) for t, idx in zip(df, (i, j), strict=True)]
        if len(i)
        else []
    )
    return {"sections": sections, "limit": limit, "pairs": len(i), "estimates": matched}, pairs, nearest


def run():
    private(OUT)
    frames = []
    arrays = []
    panels = []
    all_fields = pd.read_csv(OUT / "fields.tsv", sep="\t")
    for name in SAMPLES:
        t = all_fields.loc[all_fields["sample"] == name].copy().reset_index(drop=True)
        counts, names = matrix(name, t)
        eligible = t[t.eligible].copy()
        eligible["brightness_rank"] = eligible.dapi.rank(method="average", pct=True)
        eligible["other_counts"] = counts[eligible.index].sum(axis=1)
        frames.append(eligible)
        arrays.append(counts)
        panels.append(names)
        print(
            name,
            len(eligible),
            eligible.other_counts.min(),
            eligible.dapi.quantile([0.1, 0.5, 0.9]).to_dict(),
            flush=True,
        )
    require(panels[0] == panels[1], "Different genes in the comparison")
    checks = []
    for title, lo, hi in [("eligible", 0.0, 1.0), ("upper", 0.0, 0.90), ("center", 0.10, 0.90)]:
        parts = [d[(d.brightness_rank > lo) & (d.brightness_rank <= hi)].copy() for d in frames]
        for row in estimates(parts, include=("whole", "density")):
            require(row["supported"], "Insufficient overlap after DAPI screen")
            checks.append(dict(row, screen=title, s_fields=len(parts[0]), r_fields=len(parts[1])))
    for k, key in (("s", "wall_pct"), ("r", "profile_mm2")):
        require(np.isfinite([r[k + "_" + key] for r in checks]).all(), "Incomplete morphology check")
    tab = pd.DataFrame(checks)
    tsv(tab, OUT / "brightness.tsv")
    fields = pd.concat([d.assign(field=d.index) for d in frames], ignore_index=True)
    tsv(
        fields[["sample", "field", "dapi", "brightness_rank", "other_counts"]],
        OUT / "context_fields.tsv",
    )
    print(
        tab[["screen", "design", "s_fields", "r_fields", "delta", "profile_delta"]].to_string(
            index=False
        ),
        flush=True,
    )
    molecular = {}
    pairs = []
    nearest = []
    for method in ("rarefied", "all"):
        chosen = [
            d[d.other_counts >= PLAN["molecules_per_field"]]
            if method == "rarefied"
            else d[d.other_counts > 0]
            for d in frames
        ]
        counts = np.concatenate([a[d.index] for a, d in zip(arrays, chosen, strict=True)])
        result, links, by_field = audit(chosen, counts, method)
        molecular[method] = result
        pairs.append(links)
        nearest.append(by_field)
        print(method, result, flush=True)
    tsv(pd.concat(pairs, ignore_index=True), OUT / "context_pairs.tsv")
    tsv(pd.concat(nearest, ignore_index=True), OUT / "context_nearest.tsv")
    inputs = {name: sha(CACHE / name / "intake.json") for name in SAMPLES}
    files = [
        "brightness.tsv",
        "context_fields.tsv",
        "context_pairs.tsv",
        "context_nearest.tsv",
        "fields.tsv",
    ]
    sources = hashes(ROOT, SOURCES)
    check(ROOT, sources)
    writej(
        OUT / "context_audit.json",
        {
            "id": PLAN["id"],
            "genes": counts.shape[1],
            "panel": panels[0],
            "methods": molecular,
            "inputs": inputs,
            "files": hashes(OUT, files),
            "code": sources,
        },
    )


if __name__ == "__main__":
    run()
