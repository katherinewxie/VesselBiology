"""Audit the pinned discovery tables. No refitting or new estimates by clinical state."""

import io
import math

import numpy as np
import pandas as pd
from scipy import stats

from arborst.common import require, writej

from . import lock
from .sources import OUT, snapshot
from .statistics import adjust, sign_p

SCREEN = OUT / "screen.json"


def table(name):
    compressed = name == "expression"
    raw = snapshot("results/vascular/" + name + ".tsv" + (".gz" if compressed else ""))
    return pd.read_csv(io.BytesIO(raw), sep="\t", compression="gzip" if compressed else None)


def one(df, **filters):
    found = df.loc[np.logical_and.reduce([df[k] == v for k, v in filters.items()])]
    require(len(found) == 1, "Unexpected multiplicity " + str(filters))
    return found.iloc[0]


def family(d, keys, pvar):
    # The structure screen reserves its eight zero-variance smooth-muscle slots.
    missing = d[pvar].isna()
    if missing.any():
        require(
            pvar == "p_t"
            and missing.sum() == 8
            and (d.q[missing] == 1).all()
            and d.metric[missing].str.startswith("N.SMC ").all(),
            "Unexpected unavailable tests",
        )
        d = d.fillna({pvar: 1.0})
    require(d[pvar].between(0, 1).all() and d.q.between(0, 1).all(), "Incomplete screen")
    g = d.groupby(keys)
    q = g[pvar].transform(lambda v: adjust(v, "bh"))
    # Raw p and q were each written to four significant figures.
    require(np.allclose(q, d.q, rtol=0.001, atol=1e-14), "Mismatch in local BH families")
    global_q = adjust(d[pvar], "bh")
    require(np.allclose(global_q, stats.false_discovery_control(d[pvar])), "Adjustment discrepancy")
    d["global_q"] = global_q
    return {
        "rows": len(d),
        "unavailable": int(missing.sum()),
        "families": g.ngroups,
        "local": int((d.q < 0.05).sum()),
        "global": int((global_q < 0.05).sum()),
    }


def direction(row):
    return {
        "donors": int(row.n),
        "up": int(row.pos),
        "direction": "higher" if row["mean"] > 0 else "lower",
        "reported_flip": float(row.p_flip),
    }


def review():
    lock.verify()
    d = table("expression")
    s = table("screen_contrasts")
    require(
        len(d) == 170045
        and len(s) == 464
        and not d.duplicated(["target", "contrast", "gene"]).any()
        and not s.duplicated(["band", "contrast", "metric"]).any(),
        "Inconsistent screening families",
    )
    expr = family(d, ["target", "contrast"], "p")
    expr["genes"] = int(d.gene.nunique())
    structural = family(s, ["contrast"], "p_t")
    # Consistency check for all t-statistics using the branch's four prior degrees of freedom.
    delta = 0.501 * 10.0 ** (np.floor(np.log10(np.maximum(abs(d.t), 1e-16))) - 3)
    lo = 2 * stats.t.sf(abs(d.t) + delta, d.n + 3)
    hi = 2 * stats.t.sf(np.maximum(abs(d.t) - delta, 0), d.n + 3)
    require(((lo <= d.p * 1.00051) & (hi >= d.p * 0.99949)).all(), "Screen t-test inconsistent")
    roi = d.loc[d.contrast == "cuffed-uncuffed all"]
    expr["all_states"] = len(roi)
    expr["all_states_global"] = int((roi.global_q < 0.05).sum())
    expr["all_states_enriched"] = int(((roi.global_q < 0.05) & (roi.own_vs_max_other >= 1)).sum())
    expr["all_states_venule"] = len(roi.loc[roi.target == "Venule"])
    genes = {}
    for g in ["SELE", "SELP", "ICAM1", "VCAM1", "NFKB2", "RELB", "CD3E", "CCL19", "LEPR"]:
        r = one(roi, target="F1" if g == "LEPR" else "Venule", gene=g)
        genes[g] = {k: float(r[k]) for k in ("lfc", "p", "q", "global_q", "own_vs_max_other")}
        genes[g].update(donors=int(r.n), positive=int(r.pos))
    # The condition-specific rows below are published branch summaries, not a new patient analysis.
    src = table("claims_sources")
    m = src.loc[src.type == "Pericyte"].iloc[0]
    allocation = {
        gene: {"assigned": int(m[gene]), "total": int(src[gene].sum())}
        for gene in ("CCL26", "ADRA2B", "counts")
    }
    per = table("claims_pericyte")
    mat = table("claims_pericyte_matched")
    labels = table("claims_pericyte_samples")
    crew = labels[(labels.cohort == "primary") & (labels.disease == "AD") & (labels.donor != "BK27")]
    overlap = set(crew.donor[crew.state == "L"]) & set(crew.donor[crew.state == "W12"])
    hl = one(per, cohort="primary", feature="CCL26", contrast="Post-L", subset="AD dupilumab")
    eligible = overlap & {r["donor"] for r in lock.readj(lock.ROSTER) if r["reason"] == "eligible"}
    require(hl.n == len(overlap) == 7 and len(eligible) == 5, "Post-screen support changed")
    h1 = {
        "recorded_pairs": len(overlap),
        "after_holds": len(eligible),
        "best_sign": sign_p(len(eligible), 0),
        "matched_away_reported_flip": float(
            one(
                mat,
                feature="CCL26",
                contrast="Post-L",
                subset="AD dupilumab",
                cells="pericytes >15 um from any T",
            ).p_flip
        ),
    }
    h3 = {}
    for f in ("contractile", "matrix", "ADRA2B"):
        h3[f] = direction(one(per, cohort="primary", subset="all", contrast="L-NL", feature=f))
        h3[f]["other_levels"] = direction(
            one(per, cohort="replicate", subset="all", contrast="L-NL", feature=f)
        )
    h3["remote_without_ADRA2B"] = direction(
        one(
            mat,
            feature="contractile without ADRA2B",
            contrast="L-NL",
            subset="all",
            cells="pericytes >15 um from any T",
        )
    )
    h3["screen_q"] = {
        g: float(one(d, target="Pericyte", gene=g, contrast="L-NL").global_q)
        for g in ("ADRA2B", "COL4A1", "EGFL6")
    }
    h4 = {
        "original": direction(
            one(table("claims_capillary"), contrast="L-NL", feature="capillary score")
        ),
        "strict": direction(
            one(
                table("claims_capillary_strict"),
                band="0-200",
                contrast="L-NL",
                feature="capillary : venous",
            )
        ),
    }
    require(
        h4["original"]["direction"] != h4["strict"]["direction"],
        "Capillary score sign no longer reversed",
    )
    v = one(s, metric="S.BEC per mm2", contrast="L-NL", band="0-200")
    h4["density_spans_zero"] = bool(v.lo < 0 < v.hi)
    # Check all exact flip values against the attainable lattice. Missing values were not performed.
    checks = {}
    for key, n in (
        ("claims_pericyte", 512),
        ("claims_pericyte_matched", 456),
        ("claims_capillary", 16),
        ("claims_capillary_strict", 18),
        ("claims_cuffs", 432),
        ("claims_cuffs_gap2", 408),
        ("claims_cuffs_gap8", 432),
        ("ssc_cuffs", 8),
    ):
        t = table(key)
        require(len(t) == n, "Missing claim rows")
        k = next(k for k in ("n", "donors", "biopsies") if k in t)
        avail = t.p_flip.notna()
        u = 2.0 ** (1 - t.loc[avail, k])
        lattice = np.rint(t.p_flip[avail] / u) * u
        require(
            (lattice > 0).all() and np.allclose(lattice, t.p_flip[avail], atol=1e-13, rtol=0.000051),
            "Unattainable reported p",
        )
        checks[key] = {
            "rows": n,
            "flip_available": int(avail.sum()),
            "min_bh_inside_file": float(np.min(adjust(lattice, "bh"))) if avail.all() else None,
        }
    require(all(math.isfinite(v["global_q"]) for v in genes.values()), "Invalid ranking")
    return {
        "expression": expr,
        "structure": structural,
        "prior": genes,
        "allocation": allocation,
        "H1": h1,
        "H3": h3,
        "H4": h4,
        "files": checks,
        "clinical_estimate": False,
    }


if __name__ == "__main__":
    state = review()
    writej(SCREEN, state)
    print(state["expression"], state["structure"], state["H1"])
