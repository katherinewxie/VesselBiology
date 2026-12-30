"""Reconcile all mapped groups, public fold counts and raw state sums before rendering."""

import os

import numpy as np
import pandas as pd
from scipy import sparse

from arborst.common import readj, require, sha, tsv, writej

from ...core import ROOT, check, private
from ...tumor.matrices import MAIN, PUBLIC, M, O, load
from .fit import CLASSES, LABELS, OTHER, P
from .sources import HERE, QC, SAVE, WORK, off_panel
from .transfer import GATES, READS, get_fit, holdout_calls

FOCUS = [
    "cytotoxic",
    "IFN",
    "division",
    "T_core",
    "CD8",
    "inhibitory",
    "naive_memory",
    "regulatory",
    "myeloid",
    "scavenger",
    "inflammatory",
    "chemo_myeloid",
    "chemo_T",
    "processing",
    "synthesis",
    "ERK_feedback",
    "glycolysis_hypoxia",
    "stress",
    "matrix",
    "score12",
    "score35",
    "Arg1",
    "Ccl2",
    "Ccl7",
    "Ccl12",
    "Csf1",
    "Ccr2",
    "Ccr1",
    "Mmp12",
    "Mmp13",
    "Mrc1",
    "Trem2",
    "Cd163",
    "Cd274",
    "Gzmb",
    "Prf1",
    "Gzma",
    "Ifng",
    "Tox",
    "Pdcd1",
    "Tigit",
    "Lag3",
    "Havcr2",
    "Ctla4",
    "Ngf",
    "Fosl1",
    "Dusp6",
    "Grem1",
    "Egfr",
    "Axl",
    "Bmp2",
    "Cxcl9",
    "Cxcl10",
    "Il10",
    "Vegfa",
    "Mki67",
]
ROBUST = {
    "tumor": ["Ccl2", "Ccl7", "division", "IFN", "synthesis", "glycolysis_hypoxia", "Grem1", "Ngf"],
    "myeloid": [
        "Ccl2",
        "Ccl7",
        "Ccr2",
        "Mmp12",
        "IFN",
        "division",
        "glycolysis_hypoxia",
        "Arg1",
        "Mrc1",
        "Cd274",
    ],
    "T": ["Gzmb", "Prf1", "cytotoxic", "inhibitory", "IFN", "regulatory"],
}


def digest_files(paths):
    return {path.relative_to(ROOT).as_posix(): sha(path) for path in sorted(set(paths))}


def table(key):
    return pd.read_csv(SAVE / key, sep="\t")


def audit_public(fit):
    a = table("holdout.tsv")
    qc = table("cluster_check.tsv")
    marks = table("panels.tsv")
    for held in ["all", *PUBLIC]:
        for key, genes in fit["models"][held].items():
            assigned = marks.loc[(marks.omit == held) & (marks.group == key)]
            require(
                assigned.gene.tolist() == genes
                and assigned.ratio.min() >= P["ratio"]
                and assigned.lower.min() >= P["floor"],
                "Unsupported transfer marker",
            )
    for d in [a, qc]:
        require(
            (d[list(LABELS)].sum(axis=1) == d.n).all()
            and not d.duplicated(["library", "design", "proxy"]).any(),
            "Public count ledger",
        )
    counts = a[a.design == "primary"].groupby("library").n.sum()
    require(set(counts.index) == set(PUBLIC), "Six public holdouts required")
    clusters = pd.read_parquet(QC / "assign.parquet")
    for name in PUBLIC:
        raw = off_panel(name)
        require(
            len(raw) == readj(M / name / "receipt.json")["shape"][0]
            and len(clusters[clusters["sample"] == name]) == counts[name],
            "Holdout test set",
        )
    output = {
        "n": int(counts.sum()),
        "features": len(fit["allowed"]),
        "markers": {k: len(v) for k, v in fit["models"]["all"].items()},
        "validation": {},
        "skin": {},
        "cluster18": {},
    }
    for scenario in ["primary", "guard", "depth"]:
        subset = a[a.design == scenario]
        scores = {}
        for key in LABELS:
            z = subset[subset.proxy == key]
            require(len(z) == 6, "Held-out proxy missing")
            scores[key] = {
                "anchors": int(z.n.sum()),
                "recovered": int(z[key].sum()),
                "abstained": int(z.unassigned.sum()),
                "fold_min": float((z[key] / z.n).min()),
                "fold_max": float((z[key] / z.n).max()),
            }
        output["validation"][scenario] = scores
    output["anchored"] = sum(output["validation"]["primary"][k]["anchors"] for k in CLASSES)
    for name, challenge, cluster in [
        ("primary", "skin", "prior_cluster"),
        ("guard", "skin_guard", "guard"),
    ]:
        rows = a[a.design == challenge]
        output["skin"][name] = {"n": int(rows.n.sum()), "tumor": int(rows.tumor.sum())}
        check18 = qc[(qc.design == cluster) & (qc.proxy == 18)]
        require(len(check18) == 6, "Missing matrix-rich public cells")
        output["cluster18"][name] = {"n": int(check18.n.sum()), "tumor": int(check18.tumor.sum())}
    return output


def tabulate_variants(s):
    proof = readj(SAVE / s / "transfer.json")
    require(
        proof["code"] == sha(HERE / "transfer.py")
        and proof["fit"] == sha(SAVE / "fit.json")
        and proof["source"] == sha(M / s / "receipt.json")
        and proof["cache"] == sha(WORK / s / "calls.npz")
        and proof["sample"] == s,
        "Outdated transfer",
    )
    check(SAVE / s, proof["files"])
    rows = table(s + "/counts.tsv")
    gates = table(s + "/agreement.tsv")
    keys = ["sample", "region", "rule", "label", "cells", "support", "area_um2", "molecules", "eligible"]
    require(
        rows[keys].equals(gates[keys]) and not rows.duplicated(["region", "rule", "label"]).any(),
        "Different partitions in RNA and overlap ledgers",
    )
    require((gates[[*GATES, "mixed", "other"]].sum(1) == rows.cells).all(), "Gate cross-tabulation")
    require((rows[list(READS)] >= 0).all().all(), "Negative molecules")
    totals = rows.groupby(["region", "rule"])
    require(
        (totals.size() == len(LABELS)).all()
        and (totals.cells.sum() == totals.support.first()).all()
        and (totals.support.nunique() == 1).all(),
        "Dropped cells",
    )
    counts = rows[rows.region == "main"].set_index(["rule", "label"])
    agree = gates[gates.region == "main"].set_index(["rule", "label"])
    return counts, agree


def raw_replay(s, counts, agree):
    """Repeat aggregation in gene space and compare calls to the independently exported cell mask."""
    prior = readj(O / "verification.json")
    path = O / s / "territory_groups.csv"
    require(sha(path) == prior["local"][s + "/territory_groups.csv"], "Mask export changed")
    region = pd.read_csv(path)
    x, obs, g, _ = load(s)
    require(obs.cell_id.equals(region.cell_id), "Cell key order mismatch")
    includes = region.group.eq("Tumor-rich territory").to_numpy()
    support = prior["counts"][s]
    require(includes.sum() == support["cells"], "Count export mismatch")
    total = obs.transcript_counts.to_numpy()
    gate, evidence = holdout_calls(x, g, total)
    details = {"total": int(includes.sum()), "area_um2": int(support["area"])}
    subsets = []
    with np.load(WORK / s / "calls.npz", allow_pickle=False) as assignments:
        require(set(assignments.files) == set(counts.index.get_level_values(0)), "Missing assignments")
        for design in assignments.files:
            labels = assignments[design]
            require((labels[~includes] == "outside").all(), "Mapped cell outside region")
            for group in LABELS:
                cell = labels == group
                r = counts.loc[design, group]
                require(
                    cell.sum() == r.cells and total[cell].sum() == r.molecules,
                    "Saved labels disagree with assigned molecules",
                )
            if design not in ["primary", "guard"]:
                continue
            require((labels != "outside").sum() == includes.sum(), "Dropouts omitted")
            details[design] = {}
            selector = np.stack([labels == v for v in LABELS])
            # Pool the original 5,006-gene rows first, then evaluate each overlapping module.
            pools = (sparse.csr_matrix(selector.astype("i8")) @ x).toarray()
            for i, group in enumerate(LABELS):
                r = counts.loc[design, group]
                a = agree.loc[design, group]
                require(
                    pools[i].sum() == r.molecules and r.area_um2 == details["area_um2"],
                    "Raw aggregate mismatch",
                )
                for k, v in READS.items():
                    idx = g.get_indexer(v)
                    require(
                        (idx >= 0).all() and pools[i, idx].sum() == r[k],
                        "Failed independent RNA replay " + k,
                    )
                detail = {
                    "n": int(r.cells),
                    "library": int(r.molecules),
                    "counts": {k: int(r[k]) for k in FOCUS},
                }
                details[design][group] = detail
                if group == OTHER:
                    continue
                detail["has_gate"] = int(a["has_" + group])
                detail["clean_gate"] = int(a[group])
                # Post hoc concordance strata isolate sensitivity to marker mixtures.
                both = selector[i] & evidence[group]
                clean = selector[i] & (gate == group)
                mixed = both & (gate == "mixed")
                require(
                    both.sum() == detail["has_gate"]
                    and clean.sum() == detail["clean_gate"]
                    and np.array_equal(both, clean | mixed),
                    "Unsupported gate overlap",
                )
                for kind, use in [
                    ("confirmed", both),
                    ("single", clean),
                    ("mixed", mixed),
                    ("without_gate", selector[i] & ~evidence[group]),
                ]:
                    z = np.asarray(x[use].sum(0)).ravel()
                    row = {
                        "sample": s,
                        "rule": design,
                        "label": group,
                        "subset": kind,
                        "n": int(use.sum()),
                        "library": int(z.sum()),
                    }
                    row.update({k: int(z[g.get_indexer(READS[k])].sum()) for k in FOCUS})
                    subsets.append(row)
    return details, subsets


def ratios(pair):
    def calc(rule, group, key):
        x, y = [df.loc[rule, group] for df in pair]
        if key == "density":
            return y.cells * x.area_um2 / (x.cells * y.area_um2) if x.cells else None
        if x[key] and x.molecules and y.molecules:
            return float(y[key] * x.molecules / (x[key] * y.molecules))
        return None

    result = {}
    for guard, prefix in [("primary", ""), ("guard", "guard_")]:
        result[guard] = {}
        for group, keys in ROBUST.items():
            result[guard][group] = {}
            for key in ["density", *keys]:

                def span(names, group=group, key=key, prefix=prefix):
                    z = [calc(prefix + k, group, key) for k in names]
                    valid = [i for i in z if i is not None]
                    return [min(valid), max(valid)] if len(valid) == len(z) else None

                result[guard][group][key] = {
                    "ratio": calc(guard, group, key),
                    "omit": span(PUBLIC),
                    "eligible": calc(prefix + "eligible", group, key),
                    "depth": span([f"depth{j}" for j in range(P["draws"])]),
                }
    return result


def verify():
    private(SAVE)
    fit = get_fit()
    public = audit_public(fit)
    samples = {}
    inputs = [HERE / f for f in ["sources.py", "fit.py", "transfer.py", "verify.py", "plan.json"]]
    inputs += [
        HERE.parent / "plan.json",
        O / "verification.json",
        O / "reference.json",
        O / "boundary.json",
        O / "localization.tsv",
        QC / "assign.parquet",
    ]
    inputs += [M / s / "receipt.json" for s in [*PUBLIC, *MAIN]]
    inputs += [WORK / s / key for s in PUBLIC for key in ["anchors.tsv", "anchors.json"]]
    inputs += [M / s / key for s in MAIN for key in ["rna.npz", "obs.parquet"]]
    inputs += [O / s / key for s in MAIN for key in ["regions.npz", "territory_groups.csv"]]
    tables = [SAVE / f for f in ["fit.json", "panels.tsv", "holdout.tsv", "cluster_check.tsv"]]
    cross = []
    pair = []
    for s in MAIN:
        counts, agree = tabulate_variants(s)
        samples[s], subsets = raw_replay(s, counts, agree)
        pair.append(counts)
        cross.extend(subsets)
        tables.extend(SAVE / s / k for k in ["counts.tsv", "agreement.tsv", "transfer.json"])
        inputs.append(WORK / s / "calls.npz")
    tsv(pd.DataFrame(cross), SAVE / "concordance.tsv")
    result = {
        "id": P["id"],
        "status": "verified",
        "public": public,
        "samples": samples,
        "sensitivity": ratios(pair),
        "units": "Counts of assigned molecules. Divide counts by library and multiply by 10000. Area is in square micrometres. Sensitivity ranges are R/S ratios.",
    }
    writej(SAVE / "summary.json", result)
    tables += [SAVE / "concordance.tsv", SAVE / "summary.json"]
    writej(
        SAVE / "verification.json",
        {
            "status": "verified",
            "study": P["id"],
            "job": os.getenv("SLURM_JOB_ID", "cpu"),
            "inputs": digest_files(inputs),
            "files": digest_files(tables),
            "readouts": len(READS),
            "cells": sum(q["total"] for q in samples.values()),
            "public": public["n"],
        },
    )
    print("Verified", P["id"], public["n"], "public cells", len(READS), "RNA checks per group")
    print(result["sensitivity"]["guard"])


if __name__ == "__main__":
    verify()
