"""Post-preview comparisons on common spatial support. No visit contrasts."""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from arborst.common import now, readj, require, sha, writej

from . import atlas, groups, lock, replay, statistics
from .sources import CACHE, LOG, OUT

DIR = CACHE / "local"
LIMITS = {"unlimited": np.inf, "1000": 1000.0, "500": 500.0, "250": 250.0, "500_strict": 500.0}
ENDPOINTS = {"venule": ["SELE", "activation"], "F1": ["LEPR"]}


def verify():
    lock.verify()
    record = readj(LOG / "local_plan.json")
    require(
        record["plan"]
        == sha("stage2_review/local_plan.json")
        == "17e8a97bb6303f3e81eef0d5fde43f5320f165c7134d94192abfddd083ce6a8c",
        "Changed spatial supplement",
    )


def pairs(dist, valid):
    """Maximum cardinality followed by minimum total distance, with free dummy slots."""
    require(
        dist.shape == valid.shape and np.all(np.isfinite(dist)) and (dist >= 0).all(), "Invalid costs"
    )
    m, n = dist.shape
    if not valid.any():
        return np.array([], int), np.array([], int)
    # Losing any match costs more than all possible differences in physical distance.
    skip = 1 + float(dist[valid].max()) * min(m, n)
    cost = np.full((m, n + m), skip)
    cost[:, :n] = np.where(valid, dist, np.inf)
    i, j = linear_sum_assignment(cost)
    return i[j < n], j[j < n]


def match(u, centers, rule):
    """Match one high group to one free group on the original stratum."""
    parts = []
    offset = 0
    for _, x in u.groupby("stratum"):
        a = x[x.high]
        b = x[~x.high]
        if a.empty or b.empty:
            continue
        dist = cdist(centers.loc[a.index].to_numpy(), centers.loc[b.index].to_numpy())
        valid = dist <= LIMITS[rule]
        if rule == "500_strict":
            valid &= np.abs(np.subtract.outer(a.depth.to_numpy(), b.depth.to_numpy())) <= 50
            ratio = np.divide.outer((a.library / a.cells).to_numpy(), (b.library / b.cells).to_numpy())
            valid &= (ratio >= 0.5) & (ratio <= 2)
        i, j = pairs(dist, valid)
        if len(i):
            together = pd.concat((a.iloc[i], b.iloc[j])).copy()
            together["separation"] = np.tile(dist[i, j], 2)
            together["stratum"] = np.tile(np.arange(len(i)) + offset, 2)
            parts.append(together)
            offset += len(i)
    if offset < 5:
        return None
    z = pd.concat(parts)
    require(
        z.index.is_unique and (z.groupby("stratum").high.sum() == 1).all() and len(z) == 2 * offset,
        "Reused neighborhood",
    )
    return z


def differences(u, features):
    """Absolute high-minus-free rate per 10,000, using the same stratum weights."""
    vals = pd.DataFrame(
        {f: u[groups.EXTENDED[f]].sum(1) if f in groups.EXTENDED else u[f] for f in features}
    )
    z = vals.assign(total=u.total).groupby([u.stratum, u.high]).sum()
    a, b = z.xs(True, level=1), z.xs(False, level=1)
    weight = a.total * b.total / (a.total + b.total)
    delta = a[features].div(a.total, axis=0) - b[features].div(b.total, axis=0)
    return 10000 * delta.mul(weight, axis=0).sum(0) / weight.sum()


def compare(c, target, away):
    features = ENDPOINTS[target]
    centers = c.loc[c.broad == "BEC"].groupby("g4")[["x", "y"]].mean()
    u = groups.overlap(groups.group_rows(c, groups.Design(target, 4, away)))
    if u is None:
        return []
    rows = []
    comparisons = {"original": u, **{name: match(u, centers, name) for name in LIMITS}}
    for name, arm in (("grid500", "local"), ("grid1000", "local1000")):
        comparisons[name] = groups.overlap(groups.group_rows(c, groups.Design(target, 4, away, arm)))
    for name, z in comparisons.items():
        if z is None:
            continue
        s = groups.evaluate(z, features=features)
        delta = differences(z, features)
        sep = z.loc[z.high, "separation"].tolist() if name in LIMITS else []
        for i, f in enumerate(features):
            value = float(s["effects"][0, i])
            require(
                abs(value) <= 1e-10 or np.sign(value) == np.sign(delta[f]), "Inconsistent difference"
            )
            rows.append(
                {
                    "rule": name,
                    "feature": f,
                    "target": target,
                    "selection": "away" if away else "all",
                    "events_high": int(s["counts_high"][i]),
                    "events_low": int(s["counts_low"][i]),
                    "estimate": value,
                    "difference": float(delta[f]),
                    "separations": sep,
                    **{
                        k: s[k]
                        for k in ("high", "low", "total_high", "total_low", "cells_high", "cells_low")
                    },
                }
            )
    return rows


def run(index):
    verify()
    os.umask(0o077)
    rows = [r for r in atlas.rows() if r["reason"] == "eligible"]
    for r in rows[index::8]:
        sid = r["sid"]
        c = replay.cells(sid)
        data = [x for target in ENDPOINTS for away in [False, True] for x in compare(c, target, away)]
        writej(DIR / f"{sid}.json", {"job": os.getenv("SLURM_ARRAY_JOB_ID"), "data": data})
        print(sid, len(data), flush=True)


def collect():
    verify()
    samples = []
    jobs = set()
    for r in atlas.rows():
        if r["reason"] == "eligible":
            rec = readj(DIR / f"{r['sid']}.json")
            jobs.add(rec["job"])
            samples.extend([x | {"sid": r["sid"], "donor": r["donor"]} for x in rec["data"]])
    data = pd.DataFrame(samples)
    rows = []
    for (target, feature, tag), x in data.groupby(["target", "feature", "selection"]):
        original = x[x.rule == "original"].set_index("sid")
        for rule, y in x.groupby("rule"):
            require(y.sid.is_unique, "Repeated sample")
            supported = original.loc[y.sid]
            a = y.groupby("donor")[["estimate", "difference"]].mean()
            b = supported.groupby("donor").estimate.mean()
            require(a.index.equals(b.index), "Unmatched samples")
            sep = [d for values in y.separations for d in values]
            s = {
                "target": target,
                "feature": feature,
                "selection": tag,
                "rule": rule,
                "samples": len(y),
                "median_um": float(np.median(sep)) if sep else None,
                "max_um": max(sep) if sep else None,
                "matched": statistics.summarize(a.estimate),
                "same_sections": statistics.summarize(b),
                "difference_per_10k": statistics.summarize(a.difference),
                **{
                    k: int(y[k].sum())
                    for k in (
                        "high",
                        "low",
                        "total_high",
                        "total_low",
                        "events_high",
                        "events_low",
                        "cells_high",
                        "cells_low",
                    )
                },
            }
            rows.append(s)
            m = s["matched"]
            print(
                target,
                feature,
                tag,
                rule,
                len(y),
                s["high"],
                s["low"],
                m["n"],
                m["positive"],
                *[
                    round(v, 3) if v is not None else None
                    for v in (m["mean"], m["lo"], m["hi"], b.mean(), a.difference.mean())
                ],
            )
    writej(
        OUT / "local.json",
        {"scope": "post-preview sensitivity", "clinical_estimate": False, "rows": rows},
    )
    writej(
        LOG / "local.json",
        {
            "date": now(),
            "jobs": sorted(jobs),
            "collection": os.getenv("SLURM_JOB_ID"),
            "data": sha(OUT / "local.json"),
            "plan": sha(LOG / "local_plan.json"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        collect()
    else:
        run(int(os.environ["SLURM_ARRAY_TASK_ID"]))
