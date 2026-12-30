"""Panel-aware directional RNA screen, with no pseudo-replicate significance tests."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

from arborst.common import readj, require, sha, tsv, writej

from ...core import ROOT, SAMPLES, task
from .aggregate import EXTRA
from .common import CACHE_DIR, HERE, PARENT, TUMOR, P, directories, exclusions, relative


def rate(count):
    """All measurements use the full genic denominator, including excluded marker counts."""
    den = count.sum(axis=-1, keepdims=True)
    require(np.all(den > 0), "Empty genic denominator")
    return 1e4 * count / den


def contrast(s, r, prior=P["prior_per10k"]):
    return np.log2((r + prior) / (s + prior))


def get_data(group):
    data = {}
    info = {}
    inputs = [
        Path(__file__),
        HERE / "plan.json",
        HERE / "common.py",
        HERE / "aggregate.py",
        HERE / "fetch.py",
        PARENT,
        TUMOR / "boundary.json",
        CACHE_DIR / "catalog.json",
    ]
    catalog = readj(CACHE_DIR / "catalog.json")
    require(
        catalog["source_sha256"] == P["source_sha256"]
        and catalog["plan"] == sha(HERE / "plan.json")
        and catalog["catalog_script"] == sha(HERE / "fetch.py"),
        "Outdated catalog",
    )
    expected = sorted(catalog["panel"].values())
    for sample in SAMPLES:
        record = CACHE_DIR / (sample + ".json")
        p = CACHE_DIR / (sample + ".npz")
        inputs.extend([p, record])
        r = readj(record)
        require(r["sample"] == sample and r["array"] == sha(p), "Changed pools")
        for path, digest in r["inputs"].items():
            require(sha(ROOT / path) == digest, f"Rerun pool for {path}")
        info[sample] = r["pools"][group]
        with np.load(p, allow_pickle=False) as z:
            require(expected == z["genes"].tolist(), "Panel identity")
            tag = group + "_"
            data[sample] = {k[len(tag) :]: z[k] for k in z.files if k.startswith(tag)}
    return catalog, pd.Index(expected), list(data.values()), info, inputs


def eligibility(catalog, symbols, combined):
    omitted, targeted = exclusions()
    raw = catalog["panel"]
    require(set(raw.values()) == set(symbols), "Unexpected measured symbols")
    ix = {i: symbols.get_loc(g) for i, g in raw.items()}
    mapped = np.zeros(len(symbols), bool)
    members = {}
    support = (combined >= P["min_pooled"]) & ~symbols.isin(omitted)
    rows = []
    for key, spec in sorted(catalog["sets"].items()):
        full = len(spec["ids"])
        panel = np.array(sorted(ix[g] for g in spec["ids"] if g in ix), int)
        mapped[panel] = True
        keep = panel[support[panel]]
        n = len(keep)
        ok = P["min_members"] <= n <= P["max_members"] and n / full >= P["min_coverage"]
        rows.append(
            {
                "id": key,
                "name": spec["name"],
                "n_mouse": full,
                "n_panel": len(panel),
                "n_member": n,
                "coverage": n / full,
                "eligible": ok,
                "panel_genes": " ".join(symbols[panel]),
                "genes": " ".join(symbols[keep]),
            }
        )
        if ok:
            members[key] = keep
    require(mapped.sum() == catalog["n_mapped"], "Unmapped panel")
    columns = {
        "mapped": mapped,
        "omitted": symbols.isin(omitted),
        "targeted": symbols.isin(targeted),
        "supported": support,
        "eligible": mapped & support,
    }
    return pd.DataFrame(rows).set_index("id"), members, columns


def centered_ranks(rate_mean, lfc, eligible, n_bins=P["bins"]):
    """Return directional percentiles minus 50 in expression strata. Use midranks for ties."""
    ids = np.flatnonzero(eligible)
    bins = np.array_split(ids[np.argsort(rate_mean[ids], kind="stable")], n_bins)
    ranks = np.zeros(len(lfc))
    strata = np.full(len(lfc), -1, dtype=int)
    for b, ix in enumerate(bins):
        require(len(ix) > 1, "Abundance bin is too small")
        ranks[ix] = (rankdata(lfc[ix]) - (len(ix) + 1) / 2) * (100 / len(ix))
        strata[ix] = b
    return ranks, strata, bins


def membership(members, size):
    n = np.array([len(ix) for ix in members.values()])
    return sparse.csr_matrix(
        (np.ones(sum(n)), (np.repeat(np.arange(len(n)), n), np.concatenate(list(members.values())))),
        shape=(len(n), size),
    )


def calibration(matrix, rank, bins, seed, trials=P["permutations"]):
    """Joint, without-replacement shuffle of gene scores in abundance bins.

    Calculate the exact variance of the sum under finite-population sampling,
    then simulate the joint references without re-randomizing overlapping sets.
    """
    sizes = np.asarray(matrix.sum(axis=1)).ravel()
    var_sum = np.zeros(len(sizes))
    for ix in bins:
        n = len(ix)
        require(np.isclose(rank[ix].sum(), 0), "Percentiles not centered")
        k = np.asarray(matrix[:, ix].sum(axis=1)).ravel()
        var_sum += k * (n - k) / (n - 1) * np.var(rank[ix])
    require((var_sum > 0).all(), "Degenerate matched reference")
    sd_sum = np.sqrt(var_sum)
    observed = (matrix @ rank) / sd_sum
    rng = np.random.default_rng(seed)
    simulated = np.zeros((len(sizes), trials))
    for start in range(0, trials, 128):
        length = min(128, trials - start)
        permuted = np.zeros((len(rank), length))
        for ix in bins:
            permuted[ix] = rng.permuted(np.broadcast_to(rank[ix, None], (len(ix), length)), axis=0)
        simulated[:, start : start + length] = (matrix @ permuted) / sd_sum[:, None]
    maximum = np.abs(simulated).max(axis=0)
    matched = (np.abs(simulated) + 1e-12 >= np.abs(observed[:, None])).sum(axis=1)
    screen = (maximum[None, :] + 1e-12 >= np.abs(observed[:, None])).sum(axis=1)
    require((matched <= screen).all(), "Impossible family calibration")
    return pd.DataFrame(
        {
            "rank_shift": matrix @ rank / sizes,
            "matched_sd": sd_sum / sizes,
            "standardized": observed,
            "matched_exceed": matched,
            "screen_exceed": screen,
            "shuffle_mean": simulated.mean(1),
            "shuffle_sd": simulated.std(1),
        }
    )


def reductions(data):
    """Aggregate primary variation after deleting a single occupied block in either section."""
    full = [rate(a["main"]) for a in data]
    ranges = {}
    sizes = []
    for width in P["block_um"]:
        shifts = []
        for side, a in enumerate(data):
            base = a["main"]
            tile = a["counts"]
            xy = a["tile"]
            require(np.array_equal(tile.sum(0), base), "Tile ledger")
            for offset in P["origin_fractions"]:
                group = np.floor(xy / width + np.array(offset)).astype(int)
                z, b = np.unique(group, axis=0, return_inverse=True)
                removed = np.zeros((len(z), len(base)), dtype=np.int64)
                np.add.at(removed, b.ravel(), tile)
                require(np.array_equal(removed.sum(0), base), "Block partition")
                counts = removed.sum(1)
                sizes.append(
                    {
                        "sample": SAMPLES[side],
                        "width": width,
                        "origin": offset,
                        "n": len(z),
                        "largest": float(counts.max() / counts.sum()),
                        "effective": float(1 / np.sum((counts / counts.sum()) ** 2)),
                    }
                )
                omitted = rate(base - removed)
                shifts.append(contrast(full[0], omitted) if side else contrast(omitted, full[1]))
        ranges[width] = np.vstack(shifts)
    return ranges, sizes


def change_table(data):
    out = {}
    for k in [*P["territories"], *EXTRA]:
        out[k] = contrast(*(rate(a[k]) for a in data))
    out["equal"] = contrast(*(a["equal"] for a in data))
    for key, prior in [("weak", 0.01), ("strong", 0.2)]:
        out[key] = contrast(*(rate(a["main"]) for a in data), prior=prior)
    return out


def sample_rows(data, symbols, rank, columns, bins, changes, catalog):
    by_gene = {s: k for k, s in catalog["panel"].items()}
    return pd.DataFrame(
        {
            "gene": symbols,
            "ensembl": [by_gene[g] for g in symbols],
            **columns,
            "bin": bins,
            "rank": rank,
            "s": data[0]["main"],
            "r": data[1]["main"],
            "s_per10k": rate(data[0]["main"]),
            "r_per10k": rate(data[1]["main"]),
            **{k + "_log2": v for k, v in changes.items()},
        }
    )


def score(group):
    directories()
    catalog, symbols, data, info, inputs = get_data(group)
    combined = data[0]["main"] + data[1]["main"]
    annotation, members, columns = eligibility(catalog, symbols, combined)
    mean = (rate(data[0]["main"]) + rate(data[1]["main"])) / 2
    changes = change_table(data)
    main = changes["main"]
    rank, strata, bins = centered_ranks(mean, main, columns["eligible"])
    all_rank, _, _ = centered_ranks(mean, main, columns["supported"])
    matrix = membership(members, len(rank))
    calibrated = calibration(matrix, rank, bins, P["seed"] + P["strata"].index(group))
    require(
        calibrated.shuffle_mean.abs().max() < 0.1 and (calibrated.shuffle_sd - 1).abs().max() < 0.1,
        "Poor shuffle calibration",
    )
    calibrated.index = list(members)
    full = sample_rows(data, symbols, rank, columns, strata, changes, catalog)
    omitted, grids = reductions(data)
    rows = []
    for key, ix in members.items():
        selected = main[ix]
        change = {k + "_log2": float(np.median(v[ix])) for k, v in changes.items()}
        raw_s, raw_r = (float(rate(x["main"])[ix].sum()) for x in data)
        width_ranges = {}
        for w, z in omitted.items():
            medians = np.median(z[:, ix], axis=1)
            width_ranges[f"lo_{w}"] = float(medians.min())
            width_ranges[f"hi_{w}"] = float(medians.max())
        # The smallest and largest leave-one-gene medians follow removing the max and min.
        seq = np.sort(selected)
        remainder = selected[~columns["targeted"][ix]]
        unseen = float(np.median(remainder)) if len(remainder) >= 5 else None
        sign = np.sign(calibrated.loc[key, "rank_shift"])
        order = ix[np.argsort(-sign * selected, kind="stable")]
        leaders = symbols[order[sign * main[order] > 0]][:4].tolist()
        opposing = symbols[order[sign * main[order] < 0]][::-1][:3].tolist()
        align = np.sum(sign * selected > 0)
        diagnostic = {
            "s_per10k": raw_s,
            "r_per10k": raw_r,
            "pool_log2": float(contrast(raw_s, raw_r, prior=0.0)) if min(raw_s, raw_r) > 0 else None,
            "up": int((selected > 0).sum()),
            "down": int((selected < 0).sum()),
            "aligned": int(align),
            "leave_gene_lo": float(np.median(seq[:-1])),
            "leave_gene_hi": float(np.median(seq[1:])),
            "other_n": len(remainder),
            "other_log2": unseen,
            "all_panel_rank_shift": float(all_rank[ix].mean()),
            "leaders": " ".join(leaders),
            "opposing": " ".join(opposing),
        }
        required = [change[k + "_log2"] for k in [*P["territories"], "equal", "weak", "strong"]]
        required += [
            *width_ranges.values(),
            diagnostic["leave_gene_lo"],
            diagnostic["leave_gene_hi"],
            raw_r - raw_s,
        ]
        rows.append(
            dict(
                id=key,
                **change,
                **width_ranges,
                **diagnostic,
                stable=bool(align * 3 >= 2 * len(ix) and np.all(sign * np.array(required) > 0)),
            )
        )
    frame = annotation.loc[list(members)].join(calibrated).join(pd.DataFrame(rows).set_index("id"))
    frame["rank_order"] = frame.standardized.abs().rank(method="first", ascending=False).astype(int)
    frame["selected"] = False
    for direction in [1, -1]:
        picked = []
        for key, record in frame.sort_values("rank_order").iterrows():
            if not record.stable or np.sign(record.standardized) != direction:
                continue
            these = set(members[key])
            if any(2 * len(these & prev) >= min(len(these), len(prev)) for prev in picked):
                continue
            picked.append(these)
            frame.loc[key, "selected"] = True
            if len(picked) == 3:
                break
    body = frame.sort_values("rank_order").rename_axis("id").reset_index()
    body.insert(0, "stratum", group)
    full.insert(0, "stratum", group)
    coverage = annotation.reset_index()
    coverage.insert(0, "stratum", group)
    paths = []
    for key, df in [("pathways", body), ("genes", full), ("catalog", coverage)]:
        path = CACHE_DIR / f"{group}_{key}.tsv"
        tsv(df, path)
        paths.append(path)
    stats = {
        "stratum": group,
        "jobs": [os.getenv("SLURM_JOB_ID", "cpu")],
        "inputs": relative(inputs),
        "files": relative(paths),
        "bins": list(map(len, bins)),
        "n_sets": len(members),
        "n_eligible_genes": int(columns["eligible"].sum()),
        "n_supported_genes": int(columns["supported"].sum()),
        "n_omitted": int(columns["omitted"].sum()),
        "stable": int(body.stable.sum()),
        "selected": int(body.selected.sum()),
        "n_permutations": P["permutations"],
        "pools": info,
        "grids": grids,
    }
    writej(CACHE_DIR / f"{group}_screen.json", stats)
    show = [
        "id",
        "name",
        "n_member",
        "main_log2",
        "rank_shift",
        "standardized",
        "screen_exceed",
        "other_log2",
        "aligned",
        "stable",
        "selected",
        "leaders",
        "opposing",
    ]
    print(group, stats["n_eligible_genes"], stats["n_sets"], stats["stable"])
    print(body.loc[body.selected | (body.rank_order <= 12), show].round(3).to_string(index=False))


if __name__ == "__main__":
    score(P["strata"][task()])
