"""Independent H5 recount of overlapping programs and pair responses.

Compute the sum of independent stratum-specific hypergeometric counts using
convolutions. Intervals describe the within-section allocation reference only.
"""

from math import comb

import numpy as np
import pandas as pd

from arborst.common import readj, require, tsv

from ..core import OUT, SAMPLES
from .base import HERE, RESULTS, WORK, prior, sample, save
from .replay import distance, labels, vendor

P = readj(HERE / "overlap_check.json")


def exact(n, d, i):
    """Calculate a discrete distribution, keeping deterministic mass as an offset."""
    pmf = np.array([1.0])
    offset = 0
    for m, a, b in zip(n, d, i, strict=True):
        m, a, b = map(int, (m, a, b))
        require(0 <= a <= m and 0 <= b <= m and m > 0, "Fixed margins")
        start = max(0, b + a - m)
        end = min(a, b)
        offset += start
        if end == start:
            continue
        total = comb(m, b)
        atom = np.array([comb(a, k) * comb(m - a, b - k) / total for k in range(start, end + 1)])
        pmf = np.convolve(pmf, atom)
    support = offset + np.arange(len(pmf))
    require(abs(pmf.sum() - 1) < 1e-10 and (pmf >= 0).all(), "Probability sum")
    pmf /= pmf.sum()
    mean = pmf @ support
    sd = np.sqrt(pmf @ (support - mean) ** 2)
    limits = support[np.searchsorted(np.cumsum(pmf), [0.025, 0.975])]
    return {"expect": mean, "sd": sd, "ref_lo": int(limits[0]), "ref_hi": int(limits[1])}


def matched(c, domain, case, seed):
    t = c if domain == "whole" else c[c.band == domain]
    cols = ["x", "y", "band", "size", "yield_bin"]
    if case == "single":
        t = t[t.single]
    if case == "alternate":
        cols[-1] = "alt_yield"
    if case == "nucleus":
        cols.append("nucleus")
    if case == "size_only":
        cols = cols[:-1]
    summary = t.groupby(cols, sort=False).agg(
        n=("D", "size"), d=("D", "sum"), i=("I", "sum"), z=("both", "sum"), block=("block", "first")
    )
    expected = exact(summary.n, summary.d, summary.i) if case == "main" else {}
    overlap = summary[(summary.i > 0) & (summary.i < summary.n)].copy()
    n, d, i, z = overlap[["n", "d", "i", "z"]].to_numpy(dtype=float).T
    mass = i * (n - i) / n
    pos, neg = z / i, (d - z) / (n - i)
    delta = 100 * (pos - neg)
    out = dict(
        case=case,
        band=domain,
        N=len(t),
        I=t.I.sum(),
        D=t.D.sum(),
        both=t.both.sum(),
        retained=n.sum(),
        variable=n[(d > 0) & (d < n)].sum(),
        **expected,
    )
    out["gap"] = np.average(delta, weights=mass)
    out["mass"] = mass.sum()
    if expected:
        require(
            np.isclose(out["both"] - out["expect"], out["gap"] * mass.sum() / 100), "Overlap identity"
        )
    strata = t.groupby(cols).I
    use = strata.transform("nunique") == 2
    chosen = t[use].copy()
    require(len(chosen) == out["retained"], "Unshared strata")
    # Within each stratum, all positive cells receive the negative fraction and vice versa.
    b = chosen.groupby(cols).I.transform("mean")
    chosen["w"] = np.where(chosen.I, 1 - b, b)
    for group, selected in [("eligible", chosen), ("full", t)]:
        for key in ["D", "background", "area", "mitosis", "division_RNA", "IFN_RNA"]:
            z = selected.groupby("I")[key].mean()
            out[group + "_" + key] = (100 if key == "D" else 1) * (z.loc[True] - z.loc[False])
    for key in ["D", "background", "area", "mitosis", "division_RNA", "IFN_RNA"]:
        arms = []
        for side in [True, False]:
            select = chosen[chosen.I == side]
            require(np.isclose(select.w.sum(), mass.sum()), "Arm mass")
            arms.append(np.average(select[key], weights=select.w) * (100 if key == "D" else 1))
        out["balanced_" + key] = arms[0] - arms[1]
    require(np.isclose(out["balanced_D"], out["gap"]), "Cell-level weights")
    num = (
        pd.DataFrame({"block": overlap.block.to_numpy(), "num": mass * delta, "w": mass})
        .groupby("block")
        .sum()
    )
    reps = np.random.default_rng(seed).multinomial(len(num), np.ones(len(num)) / len(num), size=3000)
    sims = (reps @ num.num.to_numpy()) / (reps @ num.w.to_numpy())
    out.update(blocks=len(num), low=np.quantile(sims, 0.025), high=np.quantile(sims, 0.975))
    return out, sims


def replay_pairs(name, c, sel, gene):
    base = OUT / name / "base"
    rec = RESULTS / name
    ledger = base / "profiles.parquet"
    calls = base / "calls.parquet"
    profile = pd.read_parquet(ledger)
    ids = pd.Index(c.index)
    v = pd.read_parquet(calls).set_index("cell_id").call.reindex(ids).eq("blood").to_numpy()
    records = profile[["local_id", "source_cell_ids"]].explode("source_cell_ids")
    r = ids.get_indexer(records.source_cell_ids)
    require(r.min() >= 0 and v[r].all(), "Blood membership")
    exposures = {}
    for marker, terms in {"CXCL": ["Cxcl9", "Cxcl10"], "Aplnr": ["Aplnr"]}.items():
        n = sum(gene(k)[0] for k in terms)
        exposures[marker] = np.bincount(records.local_id.to_numpy() - 1, weights=n[r]) > 0
    labels_path = WORK / name / "distance.npz"
    with np.load(labels_path) as a:
        member = a["id"].astype("i8") - 1
    ok = c.keep.to_numpy() & sel["tumor"] & ~v
    # The exclusive tumor gate precludes the endothelial gate.
    index = WORK / name / "profile_pairs.parquet"
    links = pd.read_parquet(index).query("case=='base'")
    table = rec / "profile_pairs.tsv"
    expected = pd.read_csv(table, sep="\t").query("case=='base' and band=='near'")
    nrows = 0
    for marker in ["CXCL", "Aplnr"]:
        link = links[links.marker == marker]
        i = link.positive.to_numpy()
        j = link.negative.to_numpy()
        require(exposures[marker][i].all() and not exposures[marker][j].any(), "Source detection")
        keep = ok & (c.band == 0).to_numpy()
        y = member[keep]
        for key in ["division", "IFN", "joint"]:
            check = expected[(expected.marker == marker) & (expected.outcome == key)].iloc[0]
            counts = np.bincount(y, minlength=len(profile))
            hits = np.bincount(y, weights=gene(key)[1][keep], minlength=len(profile))
            require(
                len(i) == check.pairs
                and counts[i].sum() == check.near_n1
                and counts[j].sum() == check.near_n0,
                "Luminal neighborhood support",
            )
            rates = 100 * hits / np.maximum(counts, 1)
            require(
                np.allclose([rates[i].mean(), rates[j].mean()], [check.with_marker, check.without]),
                "Profile outcomes",
            )
            nrows += 1
    return [ledger, calls, index, labels_path], [table], nrows


def check(name):
    parents = [
        prior(k, name) for k in ["replay", "coupling", "paired_profiles", "compartments", "local"]
    ]
    c, x, genes, cache, native = vendor(name)
    _, files, _ = distance(name, c)
    cache.extend(files)
    cfg = HERE.parent / "response/plan.json"
    sel, gene, depth = labels(c, x, genes, readj(cfg))
    links, sources, count = replay_pairs(name, c, sel, gene)
    cache.extend(links)
    base = RESULTS / name
    panel = RESULTS / "panels.tsv"
    refs = pd.read_csv(panel, sep="\t")
    mito = refs.query("panel=='mitosis' and method=='primary'").genes.item().split()
    omit = set(readj(base / "local.json")["background_excluded"])
    bg = sorted(set(genes) - omit)

    def total(names):
        ix = genes.get_indexer(names)
        require(ix.min() >= 0, "Missing outcome")
        return np.asarray(x[:, ix].sum(1)).ravel()

    yield_ = total(bg)
    accept = sel["tumor"] & c.keep.to_numpy()
    D, I = [gene(k)[1] for k in ["division", "IFN"]]
    region = pd.DataFrame(
        {
            "x": c.x_centroid.to_numpy().astype(float) // 200,
            "y": c.y_centroid.to_numpy().astype(float) // 200,
            "block": (c.x_centroid.to_numpy().astype(float) // 800)
            + 1000 * (c.y_centroid.to_numpy().astype(float) // 800),
            "band": np.array(["near", "middle", "outer", "distal"])[c.band.to_numpy()],
            "background": yield_,
            "yield_bin": yield_ // 100,
            "alt_yield": total(bg[::2]) // 50,
            "area": c.cell_area.to_numpy(),
            "size": np.digitize(c.cell_area, [50, 80, 120, 180], right=True),
            "nucleus": np.digitize(c.nucleus_area, [20, 35, 50, 80], right=True),
            "D": D,
            "I": I,
            "both": I & D,
            "mitosis": 1e4 * total(mito) / np.maximum(depth, 1),
            "division_RNA": 1e4 * gene("division")[0] / np.maximum(depth, 1),
            "IFN_RNA": 1e4 * gene("IFN")[0] / np.maximum(depth, 1),
        }
    )[accept]
    modes = ["main", "size_only", "alternate", "nucleus"]
    if "nucleus_count" in c:
        region["single"] = c.nucleus_count.to_numpy()[accept] == 1
        modes.append("single")
    info = pd.read_csv(base / "coincidence.tsv", sep="\t").query("case=='main'").set_index("band")
    blocks = []
    rows = []
    for mode in modes:
        for j, band in enumerate(["whole", "near", "middle", "outer", "distal"]):
            res, reps = matched(region, band, mode, P["seed"] + 100 * SAMPLES.index(name) + j)
            if mode == "main":
                for v, w in [
                    ("N", "N"),
                    ("I", "I"),
                    ("D", "D"),
                    ("both", "both"),
                    ("expect", "expected"),
                    ("variable", "variable_cells"),
                    ("retained", "eligible"),
                    ("gap", "delta"),
                    ("sd", "conditional_sd"),
                    ("mass", "weight"),
                ]:
                    require(
                        np.isclose(res[v], info.loc[band, w], atol=1e-8, rtol=1e-10), v + " on " + band
                    )
                blocks.append(reps)
            rows.append(res)
    tbl = pd.DataFrame(rows)
    file = base / "joint_replay.tsv"
    store = WORK / name / "joint_draws.npy"
    np.save(store, np.stack(blocks))
    print(
        tbl[
            [
                "case",
                "band",
                "N",
                "both",
                "expect",
                "ref_lo",
                "ref_hi",
                "retained",
                "variable",
                "eligible_D",
                "balanced_D",
                "low",
                "high",
                "balanced_mitosis",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    tsv(tbl, file)
    save(
        "overlap_check",
        [file],
        [
            *sources,
            *parents,
            cfg,
            panel,
            base / "coincidence.tsv",
            HERE / "overlap_check.json",
            HERE / "replay.py",
            HERE.parent / "core.py",
        ],
        name,
        [*cache, store],
        native=native,
        profile_estimates=count,
    )


if __name__ == "__main__":
    check(sample())
