"""External response check in two bulk melanoma series, with prespecified contrasts."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from arborst.common import require, sha

from .base import HERE, SEED, TARGETS, WORK, before, bh, finish, loadtab, tab

PLAN = HERE / "response_plan.json"
PIN = "3b0812fa2558178b5512b05a825133f29faa63375344136c42b3d50a9e037b90"
STRATA = ["M4", "Study#2", "Study#3"]
BLOCK_WEIGHTS = np.array([0.5, 0.25, 0.25])
SIZES = [(8, 6), (17, 14), (10, 9)]
B = 99999
BOOT = 10000
CELLS = {
    "myeloid": ["Csf1r", "Adgre1", "Lyz2", "Cd68", "Itgam", "Tyrobp"],
    "endothelial": ["Pecam1", "Kdr", "Cdh5", "Tek", "Vwf"],
    "pigment": ["Mlana", "Pmel", "Dct", "Tyrp1", "Tyr", "Mitf", "Sox10"],
}
FOCUS = [
    *TARGETS,
    "Cdc42ep4",
    "ep4/Cdc42",
    "Foxc2",
    "Igf2bp1",
    "Ccl2",
    "Ccl7",
    "Ccr2",
    "wound/myeloid",
    "Rhoj/endothelial",
    "local",
]
PRIMARY = ["responder", "nonresponder"]


def score(x, projection):
    """Inputs are author RMA or log2(1+RNA-seq CPM). No outcome-dependent features."""
    require(x.columns.is_unique and x.index.is_unique, "Expression axis")
    high = projection.gene[projection.arm == "high"].tolist()
    low = projection.gene[projection.arm == "low"].tolist()
    support = []

    def avg(names, k, key):
        use = [v for v in names if v in x and x[v].notna().all()]
        support.append(
            {"panel": key, "required": k, "found": len(use), "total": len(names), "genes": "|".join(use)}
        )
        return x[use].mean(axis=1) if len(use) >= k else pd.Series(np.nan, index=x.index)

    y = pd.DataFrame(index=x.index)
    for g in FOCUS:
        if "/" not in g and g != "local":
            y[g] = avg([g], 1, g)
    for label, names in CELLS.items():
        y[label] = avg(names, 3, label)
    y["ep4/Cdc42"] = y.Cdc42ep4 - y.Cdc42
    y["Rhoj/endothelial"] = y.Rhoj - y.endothelial
    y["wound"] = avg(["Acp5", "Egln3", "Fam20c"], 3, "wound")
    y["wound/myeloid"] = y.wound - y.myeloid
    y["local"] = avg(high, (len(high) + 1) // 2, "regional high") - avg(
        low, (len(low) + 1) // 2, "regional low"
    )
    return y, pd.DataFrame(support)


def difference(x, case):
    return x[case].mean(axis=0) - x[~case].mean(axis=0)


def stratum(x, case, generator, bootstrapper, reps=B, draws=BOOT):
    """Resample animal identifiers. Permutation strata are defined by the two sources."""
    case = np.asarray(case, bool)
    n = len(x)
    n1 = sum(case)
    n0 = n - n1
    require(min(n0, n1) >= 2, "Empty treatment phenotype")
    sd = x.std(axis=0, ddof=1)
    sd = np.where(sd > 0, sd, np.nan)
    raw = difference(x, case)
    w = generator.permuted(np.broadcast_to(case, (reps, n)), axis=1)
    require((w.sum(1) == n1).all(), "Permutation count")
    null = (w.astype(float) * (1 / n0 + 1 / n1) - 1 / n0) @ x
    del w

    def draw(z):
        index = bootstrapper.integers(len(z), size=(draws, len(z)))
        return z[index].mean(1)

    boot = draw(x[case]) - draw(x[~case])
    omit = []
    for i in range(n):
        j = np.arange(n) != i
        omit.append(difference(x[j], case[j]))
    return {
        "raw": raw,
        "std": sd,
        "obs": raw / sd,
        "null": null / sd,
        "boot": boot,
        "leave": np.asarray(omit),
        "n0": n0,
        "n1": n1,
        "avg0": x[~case].mean(0),
        "avg1": x[case].mean(0),
    }


def pool(blocks, weights):
    """Keep block estimates equally weighted when a single animal is omitted."""
    require(np.isclose(sum(weights), 1), "Weight sum")
    obs = sum(x["obs"] * w for x, w in zip(blocks, weights, strict=True))
    null = sum(x["null"] * w for x, w in zip(blocks, weights, strict=True))
    ok = np.isfinite(obs)
    p = np.where(ok, (1 + (abs(null) >= abs(obs) - 1e-12).sum(0)) / (1 + len(null)), np.nan)
    out = {
        "standardized": obs,
        "p": p,
        "mc_se": np.sqrt(p * (1 - p) / (len(null) + 1)),
        "perm": len(null) + 1,
    }
    for label in ["raw", "standardized"]:
        key = "raw" if label == "raw" else "obs"
        mean = sum(b[key] * w for b, w in zip(blocks, weights, strict=True))
        boot = 0
        omit = []
        for b, w in zip(blocks, weights, strict=True):
            sd = 1 if label == "raw" else b["std"]
            boot = boot + w * b["boot"] / sd
            omit.append(mean + w * (b["leave"] / sd - b[key]))
        out[label] = mean
        out[label + "_lo"], out[label + "_hi"] = np.quantile(boot, [0.025, 0.975], axis=0)
        out[label + "_omit_min"] = np.vstack(omit).min(0)
        out[label + "_omit_max"] = np.vstack(omit).max(0)
    return out


def estimate_contrasts(meta, signals):
    rng = np.random.default_rng(SEED)
    brng = np.random.default_rng(SEED + 1)
    blocks = []
    tables = []
    for name, expected in zip(STRATA, SIZES, strict=True):
        m = meta[meta.response.isin(PRIMARY) & meta.block.eq(name)]
        a = signals.loc[m.index, FOCUS].to_numpy()
        case = m.response.eq("nonresponder").to_numpy()
        require((sum(~case), sum(case)) == expected and m.index.is_unique, "Predefined arms")
        blocks.append(stratum(a, case, rng, brng))
    for key, sub, weights in [(s, [b], [1.0]) for s, b in zip(STRATA, blocks, strict=True)] + [
        ("array", blocks[1:], [0.5, 0.5]),
        ("both", blocks, BLOCK_WEIGHTS),
    ]:
        estimates = pool(sub, weights)
        estimates.update(
            analysis=key,
            gene=FOCUS,
            responders=sum(b["n0"] for b in sub),
            nonresponders=sum(b["n1"] for b in sub),
        )
        df = pd.DataFrame(estimates)
        if key == "both":
            # Native units differ; pooling only makes sense after scaling.
            df = df.drop(columns=[k for k in df if k.startswith("raw")])
            secondary = df.gene.ne("Rhoj")
            require(secondary.sum() == 12 and df.gene.is_unique, "Secondary test family")
            df.loc[secondary, "q"] = bh(df.loc[secondary, "p"].fillna(1))
        elif len(sub) == 1:
            df["mean_resp"] = sub[0]["avg0"]
            df["mean_non"] = sub[0]["avg1"]
        tables.append(df)
    t = pd.concat(tables, ignore_index=True)
    p = t[t.gene == "Rhoj"].set_index("analysis")
    ok = p.loc["both", "p"] < 0.05 and all(
        p.loc[k, "raw"] < 0 and p.loc[k, "raw_omit_max"] < 0 for k in ["M4", "array"]
    )
    return t, bool(ok)


def sensitivity(meta, signals, alt, probes):
    rows = []
    for block in STRATA:
        s = meta[meta.block == block]
        sub = s[s.response.isin(PRIMARY)]
        case = sub.response.eq("nonresponder").to_numpy()
        cov = signals.loc[sub.index, list(CELLS)].to_numpy()
        a = np.column_stack([np.ones(len(sub)), case, cov])
        require(np.linalg.matrix_rank(a) == a.shape[1], "Dependent marker controls")
        for gene in FOCUS:
            y = signals.loc[sub.index, gene].to_numpy()
            if not np.isfinite(y).all():
                continue
            rows.append(
                {
                    "block": block,
                    "gene": gene,
                    "check": "pigment_myeloid_endothelial",
                    "n": len(y),
                    "delta": np.linalg.lstsq(a, y, rcond=None)[0][1],
                }
            )
            if block == "M4":
                y2 = alt.loc[sub.index, gene].to_numpy()
                if np.isfinite(y2).all():
                    rows.append(
                        {
                            "block": block,
                            "gene": gene,
                            "check": "RPKM",
                            "n": len(y),
                            "delta": difference(y2, case),
                        }
                    )
            else:
                r = s[s.response == "relapse"]
                rows.append(
                    {
                        "block": block,
                        "gene": gene,
                        "check": "relapse_vs_responder",
                        "n": len(r) + sum(~case),
                        "delta": signals.loc[r.index, gene].mean() - y[~case].mean(),
                    }
                )
                if block == "Study#3":
                    doses = []
                    units = 0
                    for day, d in sub.groupby("cel_day"):
                        z = d.response.eq("nonresponder").to_numpy()
                        if z.all() or (~z).all():
                            continue
                        doses.append(difference(signals.loc[d.index, gene].to_numpy(), z))
                        units += len(d)
                    require(len(doses) >= 2, "No shared days")
                    rows.append(
                        {
                            "block": block,
                            "gene": gene,
                            "check": "same_day",
                            "n": units,
                            "delta": np.mean(doses),
                        }
                    )
        if block != "M4":
            part = probes[probes.gsm.isin(sub.index)]
            for (gene, probe), values in part.groupby(["gene", "probe"]):
                z = values.set_index("gsm").loc[sub.index, "rma"].to_numpy()
                rows.append(
                    {
                        "block": block,
                        "gene": gene,
                        "check": probe,
                        "n": len(z),
                        "delta": difference(z, case),
                    }
                )
    return pd.DataFrame(rows)


def rank_comparison(meta, matrices):
    a, b = [loadtab("native_" + k).set_index("gene") for k in "SR"]
    rows = []
    for block in STRATA:
        samples = meta[meta.block.eq(block) & meta.response.isin(PRIMARY)]
        d = matrices["M4" if block == "M4" else "HGF"].loc[samples.index]
        case = samples.response.eq("nonresponder").to_numpy()
        for group in ["assigned", "tumor"]:
            u, v = a[group], b[group]
            j = d.columns.intersection(u.index[(u >= 10) & (v >= 10) & (u + v >= 50)])
            delta = np.log2((1e4 * v / v.sum() + 0.05) / (1e4 * u / u.sum() + 0.05)).loc[j]
            external = d[j].loc[case].mean() - d[j].loc[~case].mean()
            rho = spearmanr(delta, external).statistic
            rows.append(
                {
                    "block": block,
                    "local": group,
                    "n": len(j),
                    "rho": rho,
                    "agreement": (delta * external > 0).mean(),
                }
            )
    return pd.DataFrame(rows)


def main():
    require(sha(PLAN) == PIN, "Review external test plan")
    deps = [
        before("response_source", True),
        before("culture_test"),
        before("native_R"),
        before("native_S"),
    ]
    origin = loadtab("response_origin")
    origin["block"] = origin["block"].astype(str)
    require(
        len(origin) == 115 and origin.gsm.is_unique and set(origin.block) == set(STRATA), "Study sources"
    )
    meta = origin.set_index("gsm")
    proj = loadtab("culture_projection")
    panels = []
    matrices = {}
    pieces = []
    for key in ["M4", "HGF"]:
        with np.load(WORK / ("bulk_" + key + ".npz")) as z:
            frame = pd.DataFrame(z["matrix"], index=z["gsm"], columns=z["genes"])
            matrices[key] = frame
            require(
                np.isfinite(frame).all().all() and frame.index.is_unique and frame.columns.is_unique,
                "Expression format",
            )
            y, s = score(frame, proj)
            pieces.append(y)
            panels.append(s.assign(study=key))
            if key == "M4":
                alt, source = score(
                    pd.DataFrame(z["rpkm"], index=frame.index, columns=frame.columns), proj
                )
                panels.append(source.assign(study="M4_rpkm"))
    signal = pd.concat(pieces)
    require(set(signal.index) == set(meta.index) and signal.index.is_unique, "External alignment")
    results, passed = estimate_contrasts(meta, signal)
    check = sensitivity(meta, signal, alt, loadtab("response_probes"))
    rank = rank_comparison(meta, matrices)
    print(
        results.query("analysis=='both' or gene=='Rhoj'")[
            ["gene", "analysis", "raw", "standardized", "p", "q"]
        ]
        .round(5)
        .to_string(index=False)
    )
    print(check[check.gene == "Rhoj"].round(4).to_string(index=False), passed)
    print(rank)
    out = [
        tab("transfer_bulk", results),
        tab("transfer_controls", check),
        tab("transfer_rank", rank),
        tab("transfer_panels", pd.concat(panels)),
        tab("transfer_samples", meta[["series", "block", "response"]].join(signal).reset_index()),
    ]
    finish(
        "transfer_test",
        out,
        [Path(__file__), PLAN, *deps],
        success=passed,
        primary="Rhoj",
        seed=SEED,
        null=B,
        bootstrap=BOOT,
        secondary=12,
        scope="Separate melanoma models, distinct regimens, whole tumors. No local assignment.",
    )


if __name__ == "__main__":
    main()
