"""Separate within-group RNA changes, composition and tissue sampling in the two sections."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

from arborst.common import readj, require, sha, tsv

from ..core import SAMPLES
from ..tumor.matrices import O
from .base import (
    BASE,
    GROUPS,
    HERE,
    PLAN,
    READOUTS,
    SEED,
    WORK,
    boundaries,
    columns,
    finish,
    load_cells,
    matrix,
    per10k,
    previous,
    ratio,
    rowsums,
)
from .expression import subsets

TESTS = {
    "all": "division synthesis IFN glycolysis_hypoxia Ccl2 Ccr2 CD8 cytotoxic T_core myeloid Arg1 Cd274 chemo_T matrix Ngf Axl ERK_feedback Mmp12 Vegfa",
    "tumor": "division synthesis IFN glycolysis_hypoxia Ccl2 Ccl7 Ccr2 Mki67 Cd274 chemo_T Ngf Ngfr Ntrk1 Axl ERK_feedback Vegfa Grem1 Fosl1 Dusp6 processing stress apoptosis survival",
    "myeloid": "IFN division Ccr2 Ccl2 Arg1 Mrc1 Mmp12 Mmp13 Cd274 Il10 chemo_T Trem2 glycolysis_hypoxia",
    "has_myeloid": "Ccr2 Ccl2 Arg1 Mrc1 Mmp12 Mmp13 IFN division Cd274",
    "T": "cytotoxic inhibitory Pdcd1 Gzmb Prf1 Ifng Tox IFN",
    "has_T": "cytotoxic inhibitory Pdcd1 Gzmb Prf1 Ifng Tox IFN CD8",
    "CD8_T": "cytotoxic inhibitory Pdcd1 Gzmb Prf1 Ifng Tox IFN",
    "endothelial": "chemo_T Cxcl9 Cxcl10 Angpt2 Vcam1 adhesion IFN",
    "stromal": "chemo_T Cxcl9 Cxcl10 IFN Ccl2",
    "nonimmune": "division IFN Ccl2 glycolysis_hypoxia Ngf",
}
# Ccl7 is on the full gene panel and in the original composite. Add its individual readout here.
ADDED = ["Ccl7", "Hprt", "Ogt", "Efnb2", "Ccl12"]
KEYS = [*READOUTS, *ADDED]
TARGETS = {label: v.split() for label, v in TESTS.items()}
COLS = {k: [KEYS.index(s) for s in names] for k, names in TARGETS.items()}
BINS = np.r_[0, 1, 50, 100, np.arange(150, 1201, 50), 1400, 1600, 1800, 2000, 2500, np.inf]


def prepare(name):
    c = load_cells(name)
    with np.load(WORK / name / "reads.npz") as z:
        y, seen = z["counts"], z["detected"]
    x, obs, g = matrix(name)
    require(obs.cell_id.equals(c.cell_id), "Wrong matrix order")
    y = np.column_stack([y, x[:, columns(g, ADDED)].toarray()])
    masks, d = boundaries(name)
    area = d["area"] * masks["main"]
    return c, y, seen, subsets(c, y), area, x, g


def logchoose(n, k):
    n, k = np.broadcast_arrays(n, k)
    ok = (k >= 0) & (n >= k)
    a = np.full(n.shape, -np.inf)
    a[ok] = gammaln(n[ok] + 1) - gammaln(k[ok] + 1) - gammaln(n[ok] - k[ok] + 1)
    return a


def evidence_prob(values, lib, k):
    """Exact finite-population P(>=3 molecules spanning >=2 genes) or P(>=1) for singles."""
    counts = values.sum(1)
    background = lib - counts
    require((lib >= k).all() and (background >= 0).all(), "Impossible rarefaction")
    logden = logchoose(lib, k)

    def miss(m):
        return np.exp(logchoose(m, k) - logden)

    if values.shape[1] == 1:
        return np.clip(1 - miss(background), 0, 1)

    def tail(m):
        # All other markers absent. Subtract 0, 1 and 2 successes among m.
        bulk = miss(background + m)
        for l in range(3):
            bulk -= np.exp(logchoose(m, l) + logchoose(background, k - l) - logden)
        return np.where(m < 3, 0, bulk)

    result = tail(counts)
    for v in values.T:
        result -= tail(v)
    require(result.min() >= -1e-7 and result.max() <= 1 + 1e-7, "Probability error")
    return np.clip(np.where((counts < 3) | ((values > 0).sum(1) < 2), 0, result), 0, 1)


def rare(name, dat):
    c, y, _, sel, _, x, symbols = dat
    lib = c.depth.to_numpy()
    region = c.region.to_numpy()
    result = []
    for k in (200, 400):
        keep = (lib >= k) & region
        for marker in (
            "division",
            "synthesis",
            "IFN",
            "glycolysis_hypoxia",
            "Mki67",
            "Ccl2",
            "Ccr2",
            "Cd274",
            "Arg1",
            "T_core",
            "myeloid",
            "cytotoxic",
            "inhibitory",
            "chemo_T",
            "Ngf",
            "Mmp12",
        ):
            genes = READOUTS[marker]
            values = x[:, columns(symbols, genes)].toarray()[keep].astype("i8")
            count = y[keep, KEYS.index(marker)]
            require(np.array_equal(count, values.sum(1)), "Program counts")
            score = evidence_prob(values, lib[keep], k)
            unscaled = (count > 0) if len(genes) == 1 else ((count >= 3) & ((values > 0).sum(1) >= 2))
            for label, targets in TARGETS.items():
                if marker not in targets:
                    continue
                use = sel[label][keep]
                result.append(
                    {
                        "sample": name,
                        "group": label,
                        "marker": marker,
                        "k": k,
                        "n": int(use.sum()),
                        "total": int((sel[label] & region).sum()),
                        "full_pct": 100 * unscaled[use].mean(),
                        "equal_pct": 100 * score[use].mean(),
                        "expected": score[use].sum(),
                    }
                )
    return result


def depth_match(data):
    """Use common harmonic cell weights in each occupied genic-count stratum."""
    out = []
    for group, markers in TARGETS.items():
        buckets = []
        for c, y, _, sel, *_ in data:
            use = c.region.to_numpy() & sel[group] & (c.depth.to_numpy() > 0)
            lib = c.depth.to_numpy()[use]
            ids = np.searchsorted(BINS, lib, side="right") - 1
            mat = np.zeros((len(BINS) - 1, len(markers) + 2))
            np.add.at(mat, ids, np.column_stack([np.ones(len(lib)), lib, y[use][:, COLS[group]]]))
            buckets.append(mat)
        a, b = buckets
        keep = (a[:, 0] >= 3) & (b[:, 0] >= 3)
        common = 1 / (1 / a[keep, 0] + 1 / b[keep, 0])
        require(common.sum() > 0, "Missing depth overlap")
        w = common / common.sum()
        for name, mat in zip(SAMPLES, buckets, strict=True):
            z = mat[keep]
            r = w @ per10k(z[:, 2:], z[:, 1, None])
            for key, rate in zip(markers, r, strict=True):
                out.append(
                    {
                        "group": group,
                        "sample": name,
                        "marker": key,
                        "rate": rate,
                        "retained": int(z[:, 0].sum()),
                        "total": int(mat[:, 0].sum()),
                        "ess": 1 / (w**2 / z[:, 0]).sum(),
                        "depth": w @ (z[:, 1] / z[:, 0]),
                        "bins": len(w),
                    }
                )
    return out


def spatial_data(dat, side, ox, oy):
    c, y, _, sel, area, *_ = dat

    def code(r, c):
        return ((r * 25 + oy) // side) * 1000 + (c * 25 + ox) // side

    r, j = np.nonzero(area)
    ids = code(r, j)
    unique, mass = rowsums(area[r, j, None], ids)
    use = c.region.to_numpy()
    codes = code(c.row.to_numpy(), c.col.to_numpy())
    require(np.isin(codes[use], unique).all(), "Location outside region")
    store = [mass]
    columns = []
    for group, keys in TARGETS.items():
        s = use & sel[group]
        values = np.column_stack([np.ones(s.sum(), "i8"), c.depth.to_numpy()[s], y[s][:, COLS[group]]])
        idx, agg = rowsums(values, codes[s])
        block = np.zeros((len(unique), values.shape[1]), np.int64)
        block[np.searchsorted(unique, idx)] = agg
        require(np.array_equal(block.sum(0), values.sum(0)), "Lost counts")
        store.append(block)
        columns += [(group, m) for m in ["n", "genic", *keys]]
    return np.column_stack(store).astype(float), [("all", "area"), *columns], unique


def designs(columns):
    rows = []
    for group, names in TARGETS.items():
        rows.append((group, "density", columns.index((group, "n")), 0, 1e6))
        for k in names:
            i = columns.index((group, k))
            rows.append((group, k, i, columns.index((group, "genic")), 1e4))
            if group == "all":
                rows.append((group, k + "_mm2", i, 0, 1e6))
    return rows


def resample(data):
    rows = []
    blocks = []
    rng = np.random.default_rng(SEED)
    draws = PLAN["draws"]
    for side in (400, 800, 1200):
        for ox in (0, side // 2):
            for oy in (0, side // 2):
                ds = [spatial_data(d, side, ox, oy) for d in data]
                desc = designs(ds[0][1])
                _, _, nums, dens, scale = zip(*desc, strict=True)

                def rate(z, nums=nums, scale=scale, dens=dens):
                    return ratio(z[..., list(nums)] * scale, z[..., list(dens)])

                v = []
                for name, (z, col, ids) in zip(SAMPLES, ds, strict=True):
                    if side == 800 and ox == oy == 0:
                        for num, ix, den, group, key in [
                            (w[2], j, w[3], w[0], w[1]) for j, w in enumerate(desc)
                        ]:
                            for b, row in zip(ids, z, strict=True):
                                blocks.append(
                                    (
                                        name,
                                        int(b) // 1000,
                                        int(b) % 1000,
                                        group,
                                        key,
                                        int(row[num]),
                                        int(row[den]),
                                        scale[ix],
                                    )
                                )
                    p = z.sum(0)
                    weights = rng.multinomial(len(z), np.full(len(z), 1 / len(z)), size=draws)
                    w = z[:, list(dens)]
                    v.append(
                        (
                            rate(p),
                            rate(weights @ z),
                            rate(p - z),
                            (w > 0).sum(0),
                            w.sum(0) ** 2 / (w**2).sum(0),
                        )
                    )
                a, b = v
                diff = b[1] - a[1]
                omission = np.vstack([b[0] - a[2], b[2] - a[0]])
                lo, hi = np.nanquantile(diff, [0.025, 0.975], axis=0)
                for i, (group, key, *_) in enumerate(desc):
                    rows.append(
                        {
                            "width": side,
                            "ox": ox,
                            "oy": oy,
                            "group": group,
                            "marker": key,
                            "s": a[0][i],
                            "r": b[0][i],
                            "delta": b[0][i] - a[0][i],
                            "lo": lo[i],
                            "hi": hi[i],
                            "omit_low": np.nanmin(omission[:, i]),
                            "omit_high": np.nanmax(omission[:, i]),
                            "valid": int(np.isfinite(diff[:, i]).sum()),
                            "s_blocks": a[3][i],
                            "r_blocks": b[3][i],
                            "s_eff": a[4][i],
                            "r_eff": b[4][i],
                        }
                    )
    return pd.DataFrame(rows), pd.DataFrame(
        blocks, columns=["sample", "row", "col", "group", "marker", "num", "den", "scale"]
    )


def matched(data):
    p = O / "pairs.tsv"
    require(sha(p) == readj(O / "verification.json")["local"]["pairs.tsv"], "Changed pairs")
    dt = pd.read_csv(p, sep="\t")
    rows = []
    ledger = []
    for group, keys in TARGETS.items():
        aggs = []
        for c, y, _, sel, *_ in data:
            use = c.region.to_numpy() & sel[group]
            field = ((c.row // 8) * 1000 + c.col // 8).to_numpy()
            value = np.column_stack(
                [np.ones(use.sum(), "i8"), c.depth.to_numpy()[use], y[use][:, COLS[group]]]
            )
            ids, totals = rowsums(value, field[use])
            aggs.append(pd.DataFrame(totals, index=ids))
        for scenario, rows0 in dt.groupby("scenario", sort=False):
            pairs = []
            for prefix, mat in zip(("s", "r"), aggs, strict=True):
                ids = (rows0[prefix + "_row"] * 1000 + rows0[prefix + "_col"]).to_numpy()
                require(len(ids) == len(set(ids)), "Reused field")
                pairs.append(mat.reindex(ids, fill_value=0).to_numpy())
            a, b = pairs
            keep = (a[:, 0] >= 10) & (b[:, 0] >= 10)
            if not keep.any():
                continue
            x, y1 = [per10k(q[keep, 2:], q[keep, 1, None]) for q in pairs]
            for i, key in enumerate(keys):
                rows.append(
                    {
                        "group": group,
                        "marker": key,
                        "scenario": scenario,
                        "n": int(keep.sum()),
                        "total": len(keep),
                        "s": x[:, i].mean(),
                        "r": y1[:, i].mean(),
                        "positive": int((x[:, i] < y1[:, i]).sum()),
                        "ties": int((x[:, i] == y1[:, i]).sum()),
                        "median": np.median(y1[:, i] - x[:, i]),
                    }
                )
                if scenario == "rna":
                    for rank, u, v in zip(rows0["rank"].to_numpy()[keep], a[keep], b[keep], strict=True):
                        ledger.append(
                            (group, key, rank, int(u[i + 2]), int(u[1]), int(v[i + 2]), int(v[1]))
                        )
    return pd.DataFrame(rows), pd.DataFrame(
        ledger, columns=["group", "marker", "pair", "s_count", "s_total", "r_count", "r_total"]
    )


def mixture():
    tables = [
        pd.read_csv(BASE / n / "rates.tsv", sep="\t")
        .query("scenario == 'main'")
        .set_index(["group", "marker"])
        for n in SAMPLES
    ]
    frames = []
    for key in READOUTS:
        parts = []
        for t in tables:
            sub = t.xs(key, level="marker").loc[GROUPS]
            require(
                sub.genic.sum() == t.loc[("all", key), "genic"]
                and sub["count"].sum() == t.loc[("all", key), "count"],
                "Nonexclusive partition",
            )
            parts.append((sub.genic / sub.genic.sum(), sub.rate))
        (a, x), (b, y) = parts
        delta = tables[1].loc[("all", key), "rate"] - tables[0].loc[("all", key), "rate"]
        prop = (b - a) * (x + y) / 2
        level = (y - x) * (a + b) / 2
        require(np.isclose((prop + level).sum(), delta), "Mixture accounting")
        frames.append(
            pd.DataFrame(
                {
                    "group": GROUPS,
                    "marker": key,
                    "s_share": a,
                    "r_share": b,
                    "s_rate": x,
                    "r_rate": y,
                    "mix": prop,
                    "within": level,
                    "delta": delta,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def run():
    data = []
    recs = []
    rare_rows = []
    for name in SAMPLES:
        p = WORK / name / "expression.json"
        previous(p)
        recs.extend([p, WORK / name / "cells.json"])
        dat = prepare(name)
        data.append(dat)
        rare_rows.extend(rare(name, dat))
        print("Equalized", name, flush=True)
    common = pd.DataFrame(depth_match(data))
    print("Shared depth strata", len(common))
    intervals, blocks = resample(data)
    pairs, values = matched(data)
    outputs = {
        "spatial": intervals,
        "blocks": blocks,
        "depth": common,
        "rare": pd.DataFrame(rare_rows),
        "pairs": pairs,
        "pair_values": values,
        "mixture": mixture(),
    }
    files = []
    for k, d in outputs.items():
        p = BASE / (k + ".tsv")
        tsv(d, p)
        files.append(p)
    print(
        intervals.query("group=='tumor' and width==800 and ox==oy==0")[
            ["marker", "s", "r", "lo", "hi"]
        ].round(2)
    )
    finish(
        WORK / "robust.json",
        files,
        [
            *recs,
            Path(__file__),
            O / "pairs.tsv",
            HERE / "followup.json",
            HERE / "expression.py",
            HERE / "base.py",
            HERE / "plan.json",
        ],
        sizes={k: len(v) for k, v in outputs.items()},
    )


if __name__ == "__main__":
    run()
