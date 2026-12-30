"""Fine-grained states inside each coarse cell type, and Cdc42 / Rhoj in each state.

States are scored from marker genes only (Cdc42 and Rhoj are never used). A cell keeps a state when its
marker signal beats the expectation for its depth and leads the runner-up; otherwise it stays unassigned.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import polygamma
from scipy.stats import beta

if __package__:
    from .common import CACHE, GENES, GROUP_TYPES, OUT, STATES
    from .stats import nuclear_rate, pois, quality_tier
else:
    from common import CACHE, GENES, GROUP_TYPES, OUT, STATES
    from stats import nuclear_rate, pois, quality_tier

MIN_CELLS = 40
MIN_EXPOSURE = 5000
YUMMER = ("yummer_tumor", "yummer_resistance")
RESIDUAL = "Unassigned / rare"


def inclusive_parent(n, e, parent_n, parent_e):
    """Log2 RNA share relative to the inclusive parent, with counting uncertainty.

    Preserve the original half-count descriptive effect. Given the total target
    count, the state count is a subset. Use a Jeffreys binomial posterior for
    its fraction of parent target molecules, divided by e/parent_e. The SD
    of log2(fraction) follows from the log-beta moment identity. These
    intervals condition on the labels and exposure and ignore spatial variation.
    """
    if not (0 < e <= parent_e and 0 <= n <= min(e, parent_n) and 0 <= parent_n - n <= parent_e - e):
        raise ValueError("Invalid state and parent counts or exposures")
    estimate = np.log2((n + 0.5) / e) - np.log2((parent_n + 0.5) / parent_e)
    if e == parent_e:
        return {"vs_type": 0.0, "vs_type_se": 0.0, "vs_type_lo": 0.0, "vs_type_hi": 0.0}
    if parent_n == 0:
        # No information on the target's distribution within the type.
        return {"vs_type": estimate, "vs_type_se": np.nan, "vs_type_lo": np.nan, "vs_type_hi": np.nan}
    a, b = n + 0.5, parent_n - n + 0.5
    lo, hi = np.log2(beta.ppf([0.025, 0.975], a, b) * parent_e / e)
    sd = np.sqrt(polygamma(1, a) - polygamma(1, a + b)) / np.log(2)
    return {"vs_type": estimate, "vs_type_se": sd, "vs_type_lo": lo, "vs_type_hi": hi}


def supported(s):
    return len(s) >= MIN_CELLS and s.total.sum() >= MIN_EXPOSURE


def state_summary(T, name, tiers):
    """Keep only supported labels in the public state table, retaining exact denominators."""
    rows = []
    for (r, ct), par in T.groupby(["region", "type"]):
        pe = int(par.total.sum())
        counts = {g: int(par[g].sum()) for g in GENES}
        for st, s in par.groupby("state"):
            if not supported(s):
                continue
            e, ne = int(s.total.sum()), int(s.nuc_total.sum())
            for g in GENES:
                n, nn = int(s[g].sum()), int(s["nuc_" + g].sum())
                lo, hi = pois(n, e)
                rows.append(
                    dict(
                        region=r,
                        group=name,
                        type=ct,
                        state=st,
                        gene=g,
                        cells=len(s),
                        share=len(s) / len(par),
                        median_tx=s.total.median(),
                        n=n,
                        cpm=n / e * 1e6,
                        lo=lo,
                        hi=hi,
                        nuc_cpm=nuclear_rate(nn, ne),
                        **inclusive_parent(n, e, counts[g], pe),
                        exposure=e,
                        parent_n=counts[g],
                        parent_exposure=pe,
                        parent_cells=len(par),
                        nuc_n=nn,
                        nuc_exposure=ne,
                        tier=tiers[r],
                        qc_only=tiers[r] == "C",
                    )
                )
    return pd.DataFrame(rows)


def state_decomposition(T):
    """Symmetric R minus S decomposition for the two YUMMER tumor-like populations.

    Named states have to clear the reporting thresholds on both sides.
    All other cells stay in a single residual. Weight by shares of total
    assigned RNA, never by shares of cells. Each row is an additive term,
    not a section replicate. No smoothing is applied to counts or rates.
    """
    pair = {r: T[(T.region == r) & (T.type == "Tumor")] for r in YUMMER}
    if any(s.empty or s.state.isna().any() or (s.total <= 0).any() for s in pair.values()):
        raise ValueError("Both YUMMER sections need complete tumor state labels and positive exposures")
    eligible = [
        {label for label, s in par.groupby("state") if label != "Unassigned" and supported(s)}
        for par in pair.values()
    ]
    shared = eligible[0] & eligible[1]
    aggregates = {}
    for region, par in pair.items():
        labels = par.state.where(par.state.isin(shared), RESIDUAL)
        grouped = par.groupby(labels)[["total", *GENES]].sum().astype("int64")
        grouped["cells"] = labels.value_counts()
        grouped["unassigned"] = (par.state == "Unassigned").groupby(labels).sum()
        grouped["rare"] = (
            grouped.cells - grouped.unassigned - grouped.cells.where(grouped.index != RESIDUAL, 0)
        )
        if grouped.cells.sum() != len(par) or any(
            grouped[k].sum() != par[k].sum() for k in ("total", *GENES)
        ):
            raise ValueError("State aggregation lost parent counts")
        aggregates[region] = grouped
    left, right = aggregates.values()
    if not left.index.equals(right.index):
        raise ValueError("A one-sided residual has no matched rate for the state decomposition")
    rows = []
    for g in GENES:
        block = []
        for state in left.index:
            row = {"gene": g, "state": state}
            for arm, table in (("s", left), ("r", right)):
                n, e = int(table.at[state, g]), int(table.at[state, "total"])
                pn, pe = int(table[g].sum()), int(table.total.sum())
                record = {
                    "cells": int(table.at[state, "cells"]),
                    "n": n,
                    "exposure": e,
                    "cpm": n * 1e6 / e,
                    "rna_share": e / pe,
                    "parent_cells": int(table.cells.sum()),
                    "parent_n": pn,
                    "parent_exposure": pe,
                    "parent_cpm": pn * 1e6 / pe,
                    "unassigned_cells": int(table.at[state, "unassigned"]),
                    "rare_cells": int(table.at[state, "rare"]),
                }
                row.update({f"{k}_{arm}": v for k, v in record.items()})
            ws, wr, rs, rr = (row[k] for k in ("rna_share_s", "rna_share_r", "cpm_s", "cpm_r"))
            row.update(
                composition=(wr - ws) * (rs + rr) / 2,
                within=(rr - rs) * (ws + wr) / 2,
                total=wr * rr - ws * rs,
            )
            block.append(row)
        for arm in ("s", "r"):
            if not np.isclose(sum(row[f"rna_share_{arm}"] for row in block), 1, rtol=0, atol=1e-12):
                raise ValueError("State RNA shares do not sum to one")
        delta = block[0]["parent_cpm_r"] - block[0]["parent_cpm_s"]
        if not np.isclose(sum(r["composition"] + r["within"] for r in block), delta, rtol=0, atol=1e-8):
            raise ValueError("State decomposition does not reproduce the parental rate change")
        rows.extend(block)
    return pd.DataFrame(rows)


def group(name):
    genes = np.load(CACHE / "genes.npy")
    T = pd.read_parquet(CACHE / f"typed_{name}.parquet")
    X = sp.vstack(
        [
            sp.load_npz(CACHE / f"{r}.npz")[T.row.values[(T.region == r).values]]
            for r in T.region.unique()
        ]
    ).tocsr()
    T = pd.concat([T[T.region == r] for r in T.region.unique()], ignore_index=True)
    tot = np.asarray(X.sum(1, dtype=np.float64)).ravel()
    if not np.array_equal(tot, T.total.to_numpy()):
        raise ValueError("Typed cell order disagrees with matrix RNA totals")
    # Expectation uses all sections and lineages in this model group.
    base = np.asarray(X.sum(0)).ravel().astype(float)
    base /= base.sum()
    T["state"] = "Unassigned"
    for ct, defs in STATES.items():
        m = (T.type == ct).values
        if m.sum() < MIN_CELLS:
            continue
        cols = {k: np.isin(genes, [g for g in v.split() if g not in GENES]) for k, v in defs.items()}
        S = np.column_stack([np.asarray(X[m][:, c].sum(1)).ravel() for c in cols.values()])
        D = np.column_stack([np.asarray((X[m][:, c] > 0).sum(1)).ravel() for c in cols.values()])
        E = np.outer(tot[m], [base[c].sum() for c in cols.values()])
        Z = (S - E) / np.sqrt(E + 0.5)
        srt, arg = np.sort(Z, 1), Z.argmax(1)
        ok = (srt[:, -1] > 2.5) & (srt[:, -1] > srt[:, -2] + 1) & (D[np.arange(len(D)), arg] >= 2)
        lab = np.where(ok, np.array(list(defs))[arg], "Unassigned")
        T.loc[m, "state"] = lab
    T.to_parquet(CACHE / f"states_{name}.parquet")
    extraction = pd.read_csv(OUT / "extraction.tsv", sep="\t").set_index("region")
    tiers = {
        r: quality_tier(min(extraction.loc[r, "cell_" + g] for g in GENES), len(s))
        for r, s in T.groupby("region")
    }
    if name == "YUMMER":
        if any(tiers.get(r) != "A" for r in YUMMER):
            raise ValueError("The state decomposition requires both tier A sections")
        state_decomposition(T).to_csv(
            OUT / "state_decomposition.tsv", sep="\t", index=False, float_format="%.12g"
        )
    return state_summary(T, name, tiers)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        R = pd.concat(ex.map(group, GROUP_TYPES), ignore_index=True)
    R.to_csv(OUT / "states.tsv", sep="\t", index=False, float_format="%.6g")
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 30)
    P = R[R.gene == "Rhoj"].pivot_table(index=["type", "state"], columns="region", values="cpm")
    print(P.round(0).to_string())
    print(
        R[(R.gene == "Rhoj") & ~R.qc_only & (R.state != "Unassigned")]
        .sort_values("vs_type")
        .round(2)
        .to_string()
    )
