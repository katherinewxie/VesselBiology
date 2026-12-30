"""Within-sample measurements. All analyses here pool visits and diagnoses."""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, writej

from . import atlas, groups, lock, regions, replay
from .groups import Design
from .sources import CACHE

DIR = CACHE / "measure"
SOURCE = ("CCL26", "ADRA2B")
PRIMARY = {
    "CCL26": ("allocation", "base", "CCL26"),
    "ADRA2B": ("allocation", "base", "ADRA2B"),
    "panel": ("venule", "away", "activation"),
    "SELE": ("venule", "all", "SELE"),
    "LEPR": ("F1", "all", "LEPR"),
}


def tags(nuclear=False):
    if nuclear:
        for target in ("venule", "F1"):
            for away in [False, True]:
                yield ("nuclear_away" if away else "nuclear"), Design(target, 4, away)
        return
    for target in ("venule", "F1", "BEC"):
        for away in (False, True):
            key = "away" if away else "all"
            yield key, Design(target, 4, away)
            if target == "BEC":
                continue
            for gap in (2, 8):
                yield key + str(gap), Design(target, gap, away)
            for alt in [
                "finer",
                "local",
                "local1000",
                "rna_yield",
                "markers",
                "raw_per_cell",
                "no_ties",
                "pure",
                "within_venule",
            ]:
                if target == "F1" and alt in {"pure", "within_venule"}:
                    continue
                yield key + "_" + alt, Design(target, 4, away, alt)
            if away:
                for alt in ("polygon", "farther"):
                    yield alt, Design(target, 4, True, alt)


def allocation(c, m, nuclear=False):
    """Tabulate observed counts and the expectation at identical within-sample rates."""
    non_epi = regions.selected(c).to_numpy()
    peri = (c.broad == "Pericyte").to_numpy()
    masks = {
        "base": (non_epi, peri),
        "p1": (non_epi, (c.fine == "Pericyte1").to_numpy()),
        "p2": (non_epi, (c.fine == "Pericyte2_VSMC").to_numpy()),
        "marker": (non_epi, c.mural_core.to_numpy()),
        "both": (non_epi, peri & c.mural_core.to_numpy()),
        "depth": (non_epi & (c.depth > 0).to_numpy() & (c.depth <= 800).to_numpy(), peri),
        "t_remote": (non_epi & (c.tdist > 15).to_numpy(), peri),
        "without_endo": (non_epi & ~c.blood_core.to_numpy(), peri),
        "all_cells": (np.ones(len(c), bool), peri),
    }
    y = m[["total", *SOURCE]].to_numpy(np.int64)
    for tag, (eligible, assigned) in masks.items():
        a = eligible & assigned
        total = y[eligible].sum(0)
        group = y[a].sum(0)
        for j, gene in enumerate(SOURCE, 1):
            yield {
                "tag": ("nuclear_" if nuclear else "") + tag,
                "feature": gene,
                "observed": int(group[j]),
                "gene": int(total[j]),
                "expected": group[0] / total[0] * total[j] if total[0] else 0.0,
                "assigned": int(group[0]),
                "rna": int(total[0]),
                "cells": int(a.sum()),
                "all_cells": int(eligible.sum()),
                "positive": int((y[a, j] > 0).sum()),
                "all_positive": int((y[eligible, j] > 0).sum()),
            }


def single(sid, nuclear=False):
    c = replay.cells(sid, ["row"])
    if nuclear:
        from .nuclei import load

        m = load(sid, c)
    else:
        m = c
    source = pd.DataFrame(allocation(c, m, nuclear))
    entries = []
    for tag, design in tags(nuclear):
        u = groups.group_rows(c, design, m)
        s = groups.evaluate(u)
        if s is None:
            continue
        for j, feature in enumerate(groups.OUTCOMES):
            entries.append(
                dict(
                    tag=tag,
                    target=design.target,
                    feature=feature,
                    estimate=float(s["effects"][0, j]),
                    events_high=int(s["counts_high"][j]),
                    events_low=int(s["counts_low"][j]),
                    **{k: v for k, v in s.items() if not isinstance(v, np.ndarray)},
                )
            )
    cols = [
        "tag",
        "target",
        "feature",
        "estimate",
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
    summ = pd.DataFrame(entries, columns=cols)
    dest = DIR / ("nuclear" if nuclear else "standard") / str(sid)
    dest.mkdir(exist_ok=True, parents=True)
    source.to_parquet(dest / "source.parquet", index=False)
    summ.to_parquet(dest / "group.parquet", index=False)
    writej(
        dest / "record.json",
        {
            "source": sha(dest / "source.parquet"),
            "group": sha(dest / "group.parquet"),
            "sid": sid,
            "job": os.getenv("SLURM_ARRAY_JOB_ID"),
            "designs": len(entries) // len(groups.OUTCOMES),
        },
    )
    print(sid, len(source), len(entries), flush=True)


def load_outputs(kind, nuclear=False):
    out = []
    for r in atlas.rows():
        if r["cohort"] != "primary":
            continue
        d = DIR / ("nuclear" if nuclear else "standard") / str(r["sid"])
        p = d / f"{kind}.parquet"
        rec = readj(d / "record.json")
        require(sha(p) == rec[kind], "Stale analysis")
        table = pd.read_parquet(p)
        if len(table):
            out.append(table.assign(**{k: r[k] for k in ("sid", "donor", "reason", "slide")}))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nuclear", action="store_true")
    parser.add_argument("--parts", type=int, default=12)
    parser.add_argument("--index", type=int, default=int(os.getenv("SLURM_ARRAY_TASK_ID", "0")))
    args = parser.parse_args()
    lock.verify()
    eligible = [r["sid"] for r in atlas.rows() if r["cohort"] == "primary"]
    for sid in eligible[args.index :: args.parts]:
        single(sid, args.nuclear)
