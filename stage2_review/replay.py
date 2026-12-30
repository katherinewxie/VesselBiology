"""Check the entire set of within-tissue tables against the source. Retain only pooled summaries."""

import argparse
import os

import numpy as np
import pandas as pd

from arborst.common import now, readj, require, sha, writej

from . import atlas, groups, regions, screen
from .sources import CACHE, LOG, OUT
from .statistics import draws, flip, rounded

VARS = [*groups.POOLED, *[n for v in groups.POOLED.values() for n in v]]
COHORTS = [("primary", False), ("primary", True), ("replicate", False), ("validation", False)]
STATES = {
    "all": None,
    "lesional": {"L"},
    "treated": {"W12", "W8"},
    "non-lesional": {"NL", "NL_res"},
    "remission/never": {"Never", "PastL"},
}
DIR = CACHE / "group_replay"
INPUT = [
    "fine",
    "broad",
    "x",
    "y",
    "total",
    "area",
    "depth",
    "gap_um",
    "tdist",
    "tdist_core",
    "t_gap",
    "blood_core",
    "mural_core",
    "t_core",
    "marker_t",
    "clear_t",
    "tied_t",
    *[k + str(g) for g in regions.GAPS for k in ("g", "n", "t")],
    *groups.INDIVIDUAL,
]


def cells(sid, extras=()):
    cols = list(dict.fromkeys(INPUT + list(extras)))
    return pd.read_parquet(regions.DATA / str(sid) / "cells.parquet", columns=cols)


def rows_from_sections(sections, features=VARS):
    """Reproduce grouping in source order before bootstrapping to preserve the original RNG."""
    donors = list(dict.fromkeys(r["donor"] for r in sections))
    d = np.stack([np.mean([r["effects"] for r in sections if r["donor"] == k], axis=0) for k in donors])
    n = len(d)
    result = []
    for j, feature in enumerate(features):
        v = d[:, 0, j]
        other = d[:, 1:, j].mean(0)
        lo, hi = np.percentile(v[draws(n, 10000, 5306)].mean(1), [2.5, 97.5])
        increase = np.abs(other - other.mean()) >= abs(v.mean() - other.mean())
        result.append(
            {
                "feature": feature,
                "donors": n,
                "sections": len(sections),
                "cuffed_units": sum(r["high"] for r in sections),
                "uncuffed_units": sum(r["low"] for r in sections),
                "log2RR": float(v.mean()),
                "lo": float(lo),
                "hi": float(hi),
                "pos": int((v > 0).sum()),
                "p_flip": flip(v) if n <= 16 else None,
                "null_mean": float(other.mean()),
                "p_perm": float((1 + increase.sum()) / (1 + len(other))),
            }
        )
    return result


def replay(gap, cohort, away):
    original = screen.table("claims_cuffs" + ("" if gap == 4 else f"_gap{gap}"))
    subset = "EC >15 um from any T" if away else "all venular EC"
    original = original.loc[(original.cells == subset) & (original.cohort == cohort)]
    rng = np.random.default_rng(5306)
    sections = []
    for row in atlas.rows():
        if row["cohort"] != cohort:
            continue
        c = cells(row["sid"])
        u = groups.group_rows(c, groups.Design(gap=gap, away=away))
        h = groups.evaluate(u, rng, features=VARS)
        if h is not None:
            sections.append(h | {"donor": row["donor"], "state": row["state"]})
    pooled = []
    rows = []
    for name, states in STATES.items():
        ss = [x for x in sections if states is None or x["state"] in states]
        if len({x["donor"] for x in ss}) < 3:
            continue
        r = rows_from_sections(ss)
        rows.extend([v | {"group": name} for v in r])
        if name == "all":
            pooled = r
    ix = ["group", "feature"]
    new = pd.DataFrame(rows).set_index(ix).sort_index()
    old = original.set_index(ix).sort_index().drop(columns=["cohort", "cells"])
    require(new.index.equals(old.index), "Groups differ")
    require(set(old.columns) == set(new.columns), "Missing measurements")
    problems = {}
    for name in old:
        a, b = new[name].to_numpy(float), old[name].to_numpy(float)
        if not rounded(a, b):
            bad = [(k, x, y) for k, x, y in zip(old.index, a, b, strict=True) if not rounded(x, y)]
            problems[name] = len(bad)
            print(gap, cohort, subset, name, len(bad), bad[:2], flush=True)
    print(gap, cohort, subset, len(old), "rows", problems, flush=True)
    require(not problems, "Check mismatch in archived spatial summaries")
    return {
        "gap": gap,
        "cohort": cohort,
        "away": away,
        "rows": len(old),
        "fields": len(old.columns),
        "pooled": pooled,
        "job": os.getenv("SLURM_ARRAY_JOB_ID"),
    }


def task(index):
    g = regions.GAPS[index // 4]
    rec = replay(g, *COHORTS[index % 4])
    writej(DIR / f"{index}.json", rec)


def finish():
    rows = [readj(DIR / f"{k}.json") for k in range(12)]
    require(
        [sum(r["rows"] for r in rows if r["gap"] == g) for g in regions.GAPS] == [408, 432, 432],
        "Incomplete gap comparisons",
    )
    writej(OUT / "cuffs.json", {"groups": rows, "replayed": sum(r["rows"] for r in rows)})
    writej(
        LOG / "cuffs.json",
        {
            "data": sha(OUT / "cuffs.json"),
            "date": now(),
            "job": os.getenv("SLURM_JOB_ID"),
            "status": "verified",
            "patient_inference": False,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--index", type=int, default=int(os.getenv("SLURM_ARRAY_TASK_ID", "0")))
    args = p.parse_args()
    if args.collect:
        finish()
    else:
        task(args.index)
