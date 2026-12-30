"""Descriptive module comparisons in Xenium sections.

Inputs: common.py (panel, seed, thresholds, module labels), stats.PAIRS, the
pinned external collections and panel membership in pathway_coverage.json,
and the private genes.npy, per-region .npz matrices and typed_*.parquet
tables from extract.py and typing_cells.py. No additional cell filters are
applied to the between-section comparisons.

Method map for the three tables, relative to the b24e3de analysis:
* module_levels: original section and cell-type transcript shares, with
  Poisson counting limits. No reference-set draws for these levels.
* module_contrasts: log2fc retains each original estimate. all_cells_log2fc
  is the unstratified ratio for both variants. The depth-matched version
  averages bin log ratios with minimum shared transcript depth as weight.
* module_association: log2fc now omits the tested gene from depth, bin
  eligibility, weights and denominators. cells_pos/neg count contributing
  cells only. legacy_log2fc recomputes the old, target-inclusive depth and
  denominators for the same comparison where the old bins were supported.

For contrasts and associations z and p describe a Gaussian approximation
to the reference draws. p_empirical uses an inclusive, two-sided absolute
distance from their mean with one added to numerator and denominator.
padj and padj_empirical apply BH separately to each column within a whole
table including all variants. These are descriptive gene-set comparisons.
They cannot estimate mouse-to-mouse uncertainty or test treatment effects.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import chi2, false_discovery_control, norm

if __package__:
    from .common import CACHE, GENES, GROUP_TYPES, MIN_SET_COUNTS, OUT, SAMPLES, SEED
    from .pathway_sets import checked_modules
else:
    from common import CACHE, GENES, GROUP_TYPES, MIN_SET_COUNTS, OUT, SAMPLES, SEED
    from pathway_sets import checked_modules

NULLS = 400
DEPTH = [50, 100, 200, 400, 800, 1e9]
MIN_CELLS = 150
MIN_BIN = 20_000


def matched_draws(modules, decile, excluded, seed=SEED):
    """Generate uniform sets within abundance deciles for one model group.

    Reset both streams on every call, independent of worker count or scheduling.
    Preserve each valid decile proposal from the archived seeded stream. Replace
    invalid proposals only, uniformly without replacement, using a second stream.
    Control sets may overlap the tested module, but neither focal gene may enter.
    Each row is a draw. Separate rows can coincide.
    """
    proposals = np.random.default_rng(seed)
    replacement = np.random.default_rng([seed, 1])
    decile = np.asarray(decile)
    pools = {d: np.flatnonzero(decile == d) for d in np.unique(decile)}
    eligible = {d: np.setdiff1d(p, excluded) for d, p in pools.items()}
    result = {}
    for name, idx in modules.items():
        if len(np.unique(idx)) != len(idx) or np.isin(idx, excluded).any():
            raise ValueError(f"Invalid module indices for {name}")
        draws = np.empty((NULLS, len(idx)), dtype=int)
        start = 0
        for d, n in zip(*np.unique(decile[idx], return_counts=True), strict=True):
            if n > len(eligible[d]):
                raise ValueError(f"Insufficient distinct controls for {name}, decile {d}")
            block = proposals.choice(pools[d], size=(NULLS, n))
            bad = np.isin(block, excluded).any(axis=1)
            bad |= (np.diff(np.sort(block, axis=1), axis=1) == 0).any(axis=1)
            for i in np.flatnonzero(bad):
                block[i] = replacement.choice(eligible[d], size=n, replace=False)
            draws[:, start : start + n] = block
            start += n
        if (
            np.isin(draws, excluded).any()
            or (np.diff(np.sort(draws, axis=1), axis=1) == 0).any()
            or not np.all(decile[draws] == np.sort(decile[idx]))
        ):
            raise ValueError(f"Invalid matched reference draws for {name}")
        result[name] = draws
    return result


def ratio(A, B, idx):
    """Log2 of the transcript share in B over A for one set or a matrix of sets."""
    return np.log2(((B[idx].sum(-1) + 0.5) / B.sum()) / ((A[idx].sum(-1) + 0.5) / A.sum()))


def calibrate(obs, nul):
    """Return reference-set diagnostics only. Ties count toward the empirical tail."""
    nul = np.asarray(nul, dtype=float)
    if nul.ndim != 1 or not len(nul) or not np.isfinite(nul).all() or not np.isfinite(obs):
        raise ValueError("Expected one finite estimate and finite reference draws")
    mu, sd = float(nul.mean()), float(nul.std())
    gap = abs(obs - mu)
    distance = np.abs(nul - mu)
    extreme = int(
        np.count_nonzero((distance >= gap) | np.isclose(distance, gap, atol=1e-14, rtol=1e-12))
    )
    if sd == 0 and gap > 0:
        raise ValueError("No spread among reference draws")
    z = (obs - mu) / sd if sd else 0.0
    return {
        "log2fc": obs,
        "null_mean": mu,
        "null_sd": sd,
        "z": z,
        "p": 2 * norm.sf(abs(z)),
        "draws": len(nul),
        "extreme": extreme,
        "p_empirical": (1 + extreme) / (1 + len(nul)),
    }


def bh(frame):
    """Apply reverse cumulative minima in p-value order, preserving input row order."""
    out = frame.copy()
    for src, dst in (("p", "padj"), ("p_empirical", "padj_empirical")):
        if src in out:
            out[dst] = false_discovery_control(out[src].to_numpy(dtype=float), method="bh")
    return out


def aggregate(X, key):
    """Return labels, gene totals and cell counts in the same group order."""
    labels, inv = np.unique(key, return_inverse=True)
    groups = sp.csr_matrix(
        (np.ones(len(inv)), (inv, np.arange(len(inv)))), shape=(len(labels), len(inv))
    )
    return labels, (groups @ X).toarray(), np.bincount(inv)


def depth_bin(depth):
    return np.searchsorted(DEPTH, depth, side="right") - 1


def association_bins(X, T, gene, tested_index, selected, *, legacy=False):
    """Form within-section positive vs negative strata, optionally reproducing old bins."""
    counts = T[gene].to_numpy()
    total = T.total.to_numpy()
    depth = total if legacy else total - counts
    keep = selected & (depth >= DEPTH[0])
    keys = (
        T.region
        + "|"
        + T.type
        + "|"
        + np.where(counts > 0, "pos", "neg")
        + "|"
        + depth_bin(depth).astype(str)
    )
    labels, values, cells = aggregate(X, np.where(keep, keys, "drop"))
    if not legacy:
        values[:, tested_index] = 0
    buckets = {}
    for label, totals, size in zip(labels, values, cells, strict=True):
        if label == "drop" or totals.sum() <= MIN_BIN:
            continue
        region, cell_type, side, depth_id = label.split("|")
        buckets.setdefault((region, cell_type, depth_id), {})[side] = (totals, int(size))
    out = {}
    for (r, cell_type, _), sides in buckets.items():
        if set(sides) == {"pos", "neg"}:
            a, n_neg = sides["neg"]
            b, n_pos = sides["pos"]
            out.setdefault((r, cell_type), []).append((a, b, n_neg, n_pos))
    return out


def weights(pairs):
    w = np.array([min(a.sum(), b.sum()) for a, b in pairs], float)
    return w / w.sum()


def weighted_ratio(pairs, idx, w):
    return np.average([ratio(a, b, idx) for a, b in pairs], axis=0, weights=w)


def associations(X, T, genes, mods, nulls, keep, far, name):
    rows = []
    for g in GENES:
        (j,) = np.flatnonzero(genes == g)
        if not np.array_equal(X[:, j].toarray().ravel(), T[g].values):
            raise ValueError(f"{g} does not match the assigned row order")
        for variant, sel in (("all cells", np.ones(len(T), bool)), ("away from stroma", far)):
            current = association_bins(X, T, g, j, sel)
            legacy = association_bins(X, T, g, j, sel, legacy=True)
            for (r, ct), bins in current.items():
                if ct not in keep or (variant == "away from stroma" and ct != "Tumor"):
                    continue
                npos = sum(b[3] for b in bins)
                if npos < MIN_CELLS:
                    continue
                pairs = [(a, b) for a, b, _, _ in bins]
                w = weights(pairs)
                old = [(a, b) for a, b, _, _ in legacy.get((r, ct), [])]
                old_w = weights(old) if old else None
                for m, idx in mods.items():
                    n_test = sum(b[idx].sum() for _, b in pairs)
                    if n_test < MIN_SET_COUNTS / 2:
                        continue
                    legacy_fc = float(weighted_ratio(old, idx, old_w)) if old else np.nan
                    rows.append(
                        {
                            "region": r,
                            "group": name,
                            "type": ct,
                            "gene": g,
                            "module": m,
                            "variant": variant,
                            "cells_pos": npos,
                            "cells_neg": sum(b[2] for b in bins),
                            "bins": len(bins),
                            "legacy_log2fc": legacy_fc,
                            "n_ref": int(sum(a[idx].sum() for a, _ in pairs)),
                            "n_test": int(n_test),
                            **calibrate(
                                float(weighted_ratio(pairs, idx, w)), weighted_ratio(pairs, nulls[m], w)
                            ),
                        }
                    )
    return rows


def run(name, pairs=None):
    if pairs is None:
        if __package__:
            from .stats import PAIRS as pairs
        else:
            from stats import PAIRS as pairs
    genes = np.load(CACHE / "genes.npy")
    mods = checked_modules(genes)
    T = pd.read_parquet(CACHE / f"typed_{name}.parquet")
    regs = list(dict.fromkeys(T.region))
    X = sp.vstack(
        [sp.load_npz(CACHE / f"{r}.npz")[T.row.values[(T.region == r).values]] for r in regs]
    ).tocsr()
    T = pd.concat([T[T.region == r] for r in regs], ignore_index=True)
    if X.shape != (len(T), len(genes)) or not np.array_equal(
        np.asarray(X.sum(axis=1)).ravel(), T.total.to_numpy()
    ):
        raise ValueError(f"Typed cells disagree with the {name} matrix")
    # Keep the historical decile boundaries, including the original order for ties.
    base = np.asarray(X.sum(0)).ravel().astype(float)
    decile = pd.qcut(pd.Series(base).rank(method="first"), 10, labels=False).values
    excluded = np.flatnonzero(np.isin(genes, GENES))
    nulls = matched_draws(mods, decile, excluded)
    keep = sorted(set(T.type) - {"Ambiguous", "Artifact", "Erythroid"})

    # Distance is measured within each section from the nearest annotated centroid.
    far = np.zeros(len(T), bool)
    for r in regs:
        m = (T.region == r).values
        st = T[m & T.type.isin(["Endothelial", "Mural", "Fibroblast"]).values]
        if len(st) > 20:
            far[m] = cKDTree(st[["x", "y"]].values).query(T[m][["x", "y"]].values)[0] > 30
    db = depth_bin(T.total.values)
    labd, Pd, _ = aggregate(X, T.region + "|" + T.type + "|" + db.astype(str))
    by_depth = {}
    for k, v in zip(labd, Pd, strict=True):
        r, ct, d = k.split("|")
        by_depth.setdefault((r, ct), {})[d] = v
    lab, P, _ = aggregate(X, T.region + "|" + T.type)
    pos = {k: i for i, k in enumerate(lab)}
    levels, contrasts = [], []
    for i, k in enumerate(lab):
        r, ct = k.split("|")
        if ct not in keep or P[i].sum() < 5e4:
            continue
        for m, idx in mods.items():
            n = P[i][idx].sum()
            if n >= MIN_SET_COUNTS:
                scale = 1e6 / P[i].sum()
                levels.append(
                    {
                        "region": r,
                        "type": ct,
                        "module": m,
                        "genes": len(idx),
                        "n": int(n),
                        "cpm": n * scale,
                        "lo": chi2.ppf(0.025, 2 * n) * scale / 2,
                        "hi": chi2.ppf(0.975, 2 * n + 2) * scale / 2,
                    }
                )
    for a, b, nm, kind in pairs:
        if SAMPLES[a][1] != name:
            continue
        for ct in keep:
            ka, kb = f"{a}|{ct}", f"{b}|{ct}"
            if ka not in pos or kb not in pos:
                continue
            A, B = P[pos[ka]], P[pos[kb]]
            if min(A.sum(), B.sum()) < 1e5:
                continue
            da, db = by_depth[(a, ct)], by_depth[(b, ct)]
            bins = [
                (da[d], db[d])
                for d in sorted(da.keys() & db.keys())
                if min(da[d].sum(), db[d].sum()) > MIN_BIN
            ]
            w = weights(bins) if bins else None
            for m, idx in mods.items():
                n_ref, n_test = A[idx].sum(), B[idx].sum()
                if min(n_ref, n_test) < MIN_SET_COUNTS / 2:
                    continue
                raw = float(ratio(A, B, idx))
                shared = {
                    "contrast": nm,
                    "kind": kind,
                    "type": ct,
                    "module": m,
                    "genes": len(idx),
                    "all_cells_log2fc": raw,
                }
                contrasts.append(
                    {
                        **shared,
                        "variant": "all cells",
                        "n_ref": int(n_ref),
                        "n_test": int(n_test),
                        **calibrate(raw, ratio(A, B, nulls[m])),
                    }
                )
                if bins:
                    contrasts.append(
                        {
                            **shared,
                            "variant": "depth matched",
                            "n_ref": int(sum(u[idx].sum() for u, _ in bins)),
                            "n_test": int(sum(v[idx].sum() for _, v in bins)),
                            **calibrate(
                                float(weighted_ratio(bins, idx, w)), weighted_ratio(bins, nulls[m], w)
                            ),
                        }
                    )
    assoc = associations(X, T, genes, mods, nulls, keep, far, name)
    print(
        name,
        "levels",
        len(levels),
        "comparisons",
        len(contrasts),
        "associations",
        len(assoc),
        flush=True,
    )
    return pd.DataFrame(levels), pd.DataFrame(contrasts), pd.DataFrame(assoc)


def main():
    with ProcessPoolExecutor(4) as ex:
        result = list(ex.map(run, GROUP_TYPES))
    tables = ("module_levels", "module_contrasts", "module_association")
    for i, name in enumerate(tables):
        df = pd.concat([x[i] for x in result], ignore_index=True)
        if i:
            df = bh(df)
        df.to_csv(OUT / f"{name}.tsv", sep="\t", index=False, float_format="%.12g")
        print(name, len(df), "rows", flush=True)


if __name__ == "__main__":
    main()
