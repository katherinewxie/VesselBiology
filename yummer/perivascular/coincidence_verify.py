"""Reconcile the exploratory tumor IFN and matched-profile follow-ups and their source hashes."""

import os

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv, writej

from ..core import ROOT, SAMPLES
from ..response.base import check, sign
from .base import BANDS, HERE, RESULTS, WORK, prior, setup
from .compartments import CONFIG
from .verify import merge

STEPS = [
    "compartments",
    "coupling",
    "paired_profiles",
    "background",
    "overlap_check",
    "endothelial_sites",
]


def records():
    files, inputs, cache, jobs = {}, {}, {}, {}
    parent = RESULTS / "verification.json"
    study = readj(parent)
    require(study["status"] == "verified" and study["study"] == "yummer-pv-1", "Earlier contrasts")
    merge(inputs, sign([parent, HERE / "coincidence_verify.py", HERE / "verify.py"]))
    for name in SAMPLES:
        for stage in STEPS:
            receipt = prior(stage, name)
            r = readj(receipt)
            merge(files, sign([receipt]), r["files"])
            merge(inputs, r["inputs"])
            merge(cache, r["cache"])
            jobs[name + "/" + stage] = r["job"]
    combined = {}
    merge(combined, files, inputs, cache, study["inputs"], study["files"])
    require(sha(WORK / "audit.json") == study["restricted_audit_sha256"], "Parent cache")
    original = readj(WORK / "audit.json")["cache"]
    for k, v in cache.items():
        if k in original:
            require(v == original[k], "Original cell input changed")
    check(combined)
    for path in set(files) & set(inputs):
        del inputs[path]
    require(
        all(
            (ROOT / k).is_file() and k.startswith(("yummer/", "results/yummer/")) for k in files | inputs
        ),
        "Link scope",
    )
    return files, inputs, cache, jobs


def comparisons(name):
    def load(p):
        return pd.read_csv(RESULTS / name / (p + ".tsv"), sep="\t")

    raw = readj(RESULTS / name / "compartments.json")
    echo = readj(RESULTS / name / "overlap_check.json")
    base = readj(RESULTS / name / "recount.json")
    native = readj(RESULTS / "endothelium/verification.json")
    require(
        raw["native"] == native["native"][name]
        and echo["native"] == base["native"]
        and echo["profile_estimates"] == 6
        and raw["targets"] == 26,
        "Native inputs or outcomes",
    )
    c = load("coincidence")
    sub = load("compartments")
    check = load("joint_replay")
    order = ["whole", *BANDS]
    v = c.query("case=='main'").set_index("band").loc[order]
    for case in ["main", "nuclear", "interior"]:
        xx = c[c["case"] == case].set_index("band")
        group = sub[(sub["group"] == "tumor") & (sub["mode"] == ("Q20" if case == "main" else case))]
        for label, j in [("D", "division"), ("I", "IFN")]:
            require(
                xx.loc["whole", label]
                == group[group.marker == j].positive.item()
                == xx.loc[BANDS, label].sum(),
                "Program calls",
            )
    e = check.query("case=='main'").set_index("band").loc[order]
    require(
        np.allclose(e.expect, v.expected)
        and np.allclose(e.gap, v.delta)
        and np.allclose(e.sd, v.conditional_sd)
        and (e.retained == v.eligible).all()
        and np.allclose(v.total_excess_pp * v.N, v.delta * v.weight)
        and np.allclose(v.delta, v.with_I - v.without_I),
        "Recount or conditional expectation",
    )
    pairs = load("profile_pairs")
    bg = load("background")
    for k in [pairs, bg]:
        require(np.allclose(k.with_marker - k.without, k.delta), "Direction of profile differences")
    for marker in ["CXCL", "Aplnr"]:
        h = pairs.query("case=='base' and marker==@marker and band=='near'").set_index("outcome")
        l = bg.query("case=='base' and marker==@marker").set_index("outcome").loc[h.index]
        for key in ["delta", "pairs", "higher", "lower", "drop_min", "drop_max"]:
            require(np.allclose(l[key], h[key]), "Pair agreement " + marker)
    s = load("endothelial_sites")
    alt = load("similar_genes")
    tally = load("site_specificity")
    require(
        len(tally) == 28 and (s.pairs > 0).all() and np.allclose(s.with_marker - s.without, s.delta),
        "Index contrasts",
    )
    for q in tally.itertuples():
        sample = alt[(alt.gate == q.gate) & (alt.marker == q.marker)]
        value = s[
            (s.gate == q.gate)
            & (s["case"] == "main")
            & (s.marker == q.marker)
            & (s.outcome == q.outcome)
        ].delta.item()
        require(
            len(sample) == q.controls == sample.gene.nunique() == 60
            and not set(sample.gene).intersection({"Cxcl9", "Cxcl10", "Aplnr"})
            and (sample[q.outcome] >= value).sum() == q.higher_equal
            and np.isclose(q.delta, value),
            "Comparison panel",
        )
    return v, {
        "cells": int(v.N.iloc[0]),
        "both": int(v.both.iloc[0]),
        "coincidence": len(c),
        "profiles": len(pairs),
        "background": len(bg),
        "centroids": len(s),
        "controls": len(alt),
        "exact": len(e),
    }


def main():
    setup()
    files, inputs, cache, jobs = records()
    sides, counts = {}, {}
    sims = []
    for n in SAMPLES:
        sides[n], counts[n] = comparisons(n)
        sims.append(np.load(WORK / n / "joint_draws.npy"))
    s, r = [sides[n] for n in SAMPLES]
    delta = sims[1] - sims[0]
    require(delta.shape == (5, 3000) and np.isfinite(delta).all(), "Spatial comparison")
    effect = pd.DataFrame(
        {
            "band": s.index,
            "S": s.delta,
            "R": r.delta,
            "change": r.delta - s.delta,
            "lo": np.quantile(delta, 0.025, axis=1),
            "hi": np.quantile(delta, 0.975, axis=1),
        }
    )
    path = RESULTS / "joint_changes.tsv"
    tsv(effect, path)
    merge(files, sign([path]))
    require(all(not (ROOT / k).stat().st_mode & 0o077 for k in files), "Private measurements")
    audit = WORK / "coincidence_audit.json"
    writej(audit, {"cache": cache, "status": "verified"})
    out = RESULTS / "coincidence_verification.json"
    writej(
        out,
        {
            "study": CONFIG["study"],
            "job": os.getenv("SLURM_JOB_ID"),
            "status": "verified",
            "jobs": jobs,
            "files": files,
            "inputs": inputs,
            "restricted_audit_sha256": sha(audit),
            "checks": counts,
        },
    )
    print(effect.round(2).to_string(index=False))
    print(sha(out), len(files), len(inputs), len(cache), counts)


if __name__ == "__main__":
    main()
