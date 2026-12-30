"""Donor-balanced evidence for the five post-screen checks and their controls."""

import argparse
import os

import numpy as np
import pandas as pd

from arborst.common import now, readj, require, sha, tsv, writej

from . import atlas, lock, measure, statistics
from .sources import CACHE, LOG, OUT

CONTROL_GENES = (
    "activation",
    "SELE",
    "SELP",
    "ICAM1",
    "VCAM1",
    "NFKB2",
    "RELB",
    "T spill",
    "identity",
    "matrix",
    "selectins",
    "rest",
    "CCL19",
    "CD3E",
)
ALLOC = [
    "observed",
    "gene",
    "expected",
    "assigned",
    "rna",
    "cells",
    "all_cells",
    "positive",
    "all_positive",
]
GROUP = [
    "events_high",
    "events_low",
    "high",
    "low",
    "cells_high",
    "cells_low",
    "total_high",
    "total_low",
    "strata",
]
DATA = OUT / "evidence.json"
DONORS = OUT / "donors.tsv"
PRIMARY = OUT / "checks.tsv"
SENS = OUT / "sensitivity.tsv"


def codes():
    ds = sorted({r["donor"] for r in atlas.rows() if r["cohort"] == "primary"})
    return dict(
        zip(
            ds,
            np.random.default_rng(23917).permutation([f"V{i:02d}" for i in range(1, len(ds) + 1)]),
            strict=True,
        )
    )


def effect(x, is_allocation):
    cols = ALLOC if is_allocation else GROUP
    require(x.sid.is_unique and len(x) > 0, "Sample omitted or repeated")
    names = sorted(set(x.donor))
    if is_allocation:
        total = x.groupby("donor", sort=True)[cols].sum()
        y = np.log2((total.observed + 0.5) / (total.expected + 0.5))
    else:
        y = x.groupby("donor", sort=True).estimate.mean()
    require(y.index.tolist() == names, "Donor order changed")
    v = statistics.summarize(y.to_numpy())
    totals = {k: float(x[k].sum()) if k == "expected" else int(x[k].sum()) for k in cols}
    v.update(samples=len(x), slides=x.slide.nunique())
    return v, totals, y.to_dict()


def comparisons(a, v):
    for (tag, f), x in a.groupby(["tag", "feature"]):
        yield ("allocation", tag, f), x
    for (target, tag, f), x in v.groupby(["target", "tag", "feature"]):
        if target == "F1":
            if f != "LEPR":
                continue
        elif f not in CONTROL_GENES or (
            f not in ("activation", "SELE", "T spill", "identity", "selectins", "rest")
            and tag not in ("all", "away", "nuclear", "nuclear_away")
        ):
            continue
        yield (target, tag, f), x


def evaluate(a, v):
    estimates = []
    people = []
    data = {}
    mapping = codes()
    chosen = {vals: k for k, vals in measure.PRIMARY.items()}
    for key, x in comparisons(a, v):
        target, tag, f = key
        for roster, mask in (
            ("all", x.sid >= 0),
            ("filtered", x.reason == "eligible"),
            ("no_BK27", (x.reason == "eligible") & (x.donor != "BK27")),
        ):
            if not mask.any() or (roster == "no_BK27" and key not in chosen):
                continue
            q = x[mask]
            summary, totals, person = effect(q, target == "allocation")
            names = {"roster": roster, "target": target, "analysis": tag, "feature": f}
            data[roster, *key] = summary | {
                "totals": totals,
                "values": {mapping[k]: w for k, w in person.items()},
            }
            estimates.append(names | summary)
            if key in chosen or (
                roster == "filtered"
                and (
                    target == "allocation"
                    or f in ("activation", "SELE", "selectins", "rest", "T spill", "LEPR", "identity")
                )
            ):
                counts = q.groupby("donor").size()
                for k, w in person.items():
                    people.append(
                        names | {"donor": mapping[k], "samples": int(counts.loc[k]), "log2": w}
                    )
    return data, pd.DataFrame(estimates), pd.DataFrame(people)


def choose(data):
    tests = []
    for k, key in measure.PRIMARY.items():
        r = data.get(("filtered", *key), {})
        tests.append(r.get("p_sign"))
    plan = lock.verify()
    adj = statistics.adjust(np.array(tests, float))
    decisions = {}
    for k, q, direction in zip(measure.PRIMARY, adj, plan["statistics"]["direction"], strict=True):
        key = measure.PRIMARY[k]
        subset = {r: data[r, *key] for r in ("all", "filtered", "no_BK27") if (r, *key) in data}
        v = subset.get("filtered", {})
        keep = bool(
            np.isfinite(q)
            and q < 0.05
            and v["positive"] + v["negative"] >= 8
            and direction * min(v["lo"], v["omit_min"]) > 0
            and direction * max(v["hi"], v["omit_max"]) > 0
            and subset.get("all", {}).get("mean", 0.0) * direction > 0
        )
        decisions[k] = {
            "comparison": key,
            "rosters": subset,
            "holm": float(q) if np.isfinite(q) else None,
            "numerical_rule": keep,
            "direction": direction,
        }
    return decisions


def summarize(preview=False):
    a = measure.load_outputs("source")
    v = measure.load_outputs("group")
    if not preview:
        a = pd.concat([a, measure.load_outputs("source", True)], ignore_index=True)
        v = pd.concat([v, measure.load_outputs("group", True)], ignore_index=True)
    require(
        a.sid.nunique() == 60 and a[a.reason == "eligible"].sid.nunique() == 47, "Incomplete samples"
    )
    data, estimates, persons = evaluate(a, v)
    decision = choose(data)
    for key, item in decision.items():
        print(key, item["numerical_rule"], item["holm"])
        for roster, v in item["rosters"].items():
            print(
                roster,
                v["samples"],
                v["n"],
                v["positive"],
                v["negative"],
                v["ties"],
                *[round(v[k], 5) if v[k] is not None else None for k in ("mean", "lo", "hi", "p_sign")],
            )
        print(item["rosters"].get("filtered", {}).get("totals"))
    base = CACHE / "preliminary" if preview else OUT
    vals = []
    for k, item in decision.items():
        r = item["rosters"]["filtered"]
        vals.append(
            {
                "key": k,
                **{k: v for k, v in r.items() if k not in ("totals", "values")},
                "holm": item["holm"],
                "numerical_rule": item["numerical_rule"],
            }
        )
    source = readj(OUT / "screen.json")
    for g in measure.SOURCE:
        s = decision[g]["rosters"]["all"]["totals"]
        require(
            s["observed"] == source["allocation"][g]["assigned"]
            and s["gene"] == source["allocation"][g]["total"]
            and s["rna"] == source["allocation"]["counts"]["total"]
            and s["assigned"] == source["allocation"]["counts"]["assigned"],
            "Source attribution mismatch",
        )
    for r in readj(OUT / "cuffs.json")["groups"]:
        if r["cohort"] != "primary":
            continue
        tag = ("away" if r["away"] else "all") + ("" if r["gap"] == 4 else str(r["gap"]))
        for row in r["pooled"]:
            if row["feature"] not in ("activation", "SELE", "T spill", "identity"):
                continue
            q = data["all", "venule", tag, row["feature"]]
            require(
                np.isclose(q["mean"], row["log2RR"], rtol=0, atol=1e-12)
                and q["positive"] == row["pos"]
                and q["n"] == row["donors"],
                "Mismatched donor aggregation",
            )
    writej(
        base / DATA.name,
        {
            "checks": decision,
            "clinical_estimate": False,
            "plan": sha(lock.PLAN),
            "status": "exploratory",
            "totals": [
                {"roster": k[0], "target": k[1], "analysis": k[2], "feature": k[3], **e["totals"]}
                for k, e in data.items()
                if k[0] == "filtered"
                and (k[1] == "allocation" or k[3] in ("activation", "SELE", "LEPR", "T spill"))
            ],
        },
    )
    tsv(pd.DataFrame(vals), base / PRIMARY.name)
    tsv(estimates.sort_values(["roster", "target", "analysis", "feature"]), base / SENS.name)
    tsv(persons.sort_values(["roster", "target", "analysis", "feature", "donor"]), base / DONORS.name)
    if not preview:
        writej(
            LOG / "summary.json",
            {
                "outputs": {str(p): sha(p) for p in (DATA, DONORS, PRIMARY, SENS)},
                "produced": now(),
                "job": os.getenv("SLURM_JOB_ID"),
                "comparisons": len(estimates),
                "individual_entries": len(persons),
                "status": "complete",
                "n_tests": len(decision),
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview", action="store_true")
    summarize(p.parse_args().preview)
