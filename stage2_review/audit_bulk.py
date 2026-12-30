"""Recreate the within-section screen and check both archived capillary definitions.

Verification operates only on entries that already exist in the pinned
tables. Do not issue new disease, treatment or patient estimates.
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

from arborst.common import now, require, sha, writej

from . import atlas, bulk, lock, pericyte, replay, screen, statistics
from .sources import CACHE, LOG, OUT

DIR = CACHE / "capillary"
TRAIN = {"BK43", "BK46", "BK49", "BK50", "BK51"}
EXCLUDE = {
    "SELE",
    "SELP",
    "ICAM1",
    "VCAM1",
    "CCL19",
    "CXCL9",
    "CXCL10",
    "CXCL11",
    "NFKB2",
    "RELB",
    "TNC",
    "COL4A1",
    "COL4A2",
}
CONTROL = {"Never", "NL", "NL_res"}


def ratios(rows, pool):
    """This compares donor medians to the highest competitor, not local ambient RNA."""
    result = {}
    for label in bulk.LEVELS:
        v = (
            pd.DataFrame([pool[r["sid"], label][1] for r in rows])
            .groupby([r["donor"] for r in rows])
            .sum()
        )
        v = v[v.sum(1) > 20000]
        result[label] = np.median((v + 0.5).div(v.sum(1), axis=0) * 10000, axis=0)
    return {
        name: v / np.amax([other for k, other in result.items() if k != name], axis=0)
        for name, v in result.items()
    }


def within(frame, rows, pool, genes):
    target = frame.target.iloc[0]
    states = frame.contrast.iloc[0].split(" ")[1].split("|")
    keep = []
    for r in rows:
        if states != ["all"] and r["state"] not in states:
            continue
        if min(pool[r["sid"], target + "_" + tag][0] for tag in ("rich", "free")) >= 20:
            keep.append(r)
    x = np.stack([pool[r["sid"], target + "_" + tag][1] for r in keep for tag in ("free", "rich")])
    v = np.log2((x + 0.5) * 1e4 / (x.sum(1, keepdims=True) + 1))
    z = pd.DataFrame(v[1::2] - v[::2]).groupby([r["donor"] for r in keep]).mean().to_numpy()
    var = z.var(axis=0, ddof=1)
    n = len(z)
    shrink = (4 * np.median(var[var > 0]) + (n - 1) * var) / (n + 3)
    score = z.mean(0) / np.sqrt(shrink / n)
    p = 2 * stats.t.sf(np.abs(score), n + 3)
    abundance = 1e4 * x.sum(0) / x.sum()
    idx = genes.get_indexer(frame.gene)
    require(
        (idx >= 0).all() and np.array_equal(np.flatnonzero(abundance > 0.3), np.sort(idx)),
        "Wrong feature set for " + target,
    )
    expected = {
        "n": n,
        "pos": (z > 0).sum(0)[idx],
        "lfc": z.mean(0)[idx],
        "t": score[idx],
        "p": p[idx],
        "q": statistics.adjust(p[idx], "bh"),
        "cp10k": abundance[idx],
    }
    for name, col in expected.items():
        require(statistics.rounded(col, frame[name], 4), f"Screen disagreement {target} {name}")


def screen_review(rows, pool, genes, ratio):
    table = screen.table("expression")
    for key, frame in table.groupby("target"):
        label = {"Capillary": "BEC", "Arteriole": "BEC", "Venule": "BEC", "Pericyte1": "Pericyte"}.get(
            key, key
        )
        j = genes.get_indexer(frame.gene)
        require(
            (j >= 0).all() and statistics.rounded(ratio[label][j], frame.own_vs_max_other, 4),
            "Wrong specificity in " + key,
        )
    x = table[table.contrast.str.startswith("cuffed-uncuffed ")]
    checks = x.groupby(["target", "contrast"])
    for _, frame in checks:
        within(frame, rows, pool, genes)
    return {"expression_specificity": len(table), "spatial_screen": len(x), "families": checks.ngroups}


def signatures(rows, pool, genes, ratio):
    def combine(keep, name):
        return np.sum([pool[r["sid"], name][1] for r in keep], axis=0)

    controls = [r for r in rows if r["state"] in CONTROL]
    d = []
    for name in ("top_cap", "top_ven"):
        y = combine(controls, name)
        d.append(np.log2(10000 * (y + 0.5) / (y.sum() + 1)))
    dif = pd.Series(d[0] - d[1], index=genes)[combine(controls, "top_all") >= 200]
    original = (dif.nlargest(40).index, dif.nsmallest(40).index)
    inputs = [r for r in rows if r["donor"] in TRAIN]
    d = []
    for donor in sorted(TRAIN):
        keep = [r for r in inputs if r["donor"] == donor]
        total = [sum(pool[r["sid"], kind][0] for r in keep) for kind in ("full_cap", "full_ven")]
        if min(total) < 30:
            continue
        a, b = (combine(keep, name) for name in ("full_cap", "full_ven"))
        d.append(np.log2((a + 2) / a.sum()) - np.log2((b + 2) / b.sum()))
    dif = np.mean(d, axis=0)
    stable = (np.sign(d) == np.sign(dif)).mean(0) >= 0.8
    eligible = stable & (ratio["BEC"] >= 1) & ~genes.isin(EXCLUDE)
    diff = pd.Series(dif, index=genes)[eligible]
    strict = diff.nlargest(25).index, diff.nsmallest(25).index
    meta = {
        "original_training_samples": len(controls),
        "strict_training_samples": len(inputs),
        "strict_training_donors": len(d),
        "outside_description": sum(r["state"] not in {"Never", "PastL"} for r in inputs),
        "candidate_genes": int(eligible.sum()),
        "shared_up": len(original[0].intersection(strict[0])),
        "shared_down": len(original[1].intersection(strict[1])),
    }
    return original, strict, meta


def run(index):
    os.umask(0o077)
    lock.verify()
    rows, pool = bulk.collect()
    genes = atlas.genes()
    ratio = ratios(rows, pool)
    orig, _, _ = signatures(rows, pool, genes, ratio)
    DIR.mkdir(parents=True, exist_ok=True)
    for r in rows[index::8]:
        sid = r["sid"]
        c = replay.cells(sid, ["row"])
        a, x = atlas.load(sid)
        require(a.row.equals(c.row), "Mismatched RNA")
        m = ((c.broad == "BEC") & (c.depth > 0) & (c.depth <= 200)).to_numpy()
        y = x[m]
        up, dn = [y[:, genes.get_indexer(names)].sum(1).A1 for names in orig]
        row = pd.DataFrame(
            {
                "unit": c.n4.to_numpy()[m],
                "is_cap": (c.fine == "VE4_Cap").to_numpy()[m],
                "total": y.sum(1).A1,
                "cap": up,
                "ven": dn,
                "value": np.log2((up + 0.5) / (dn + 0.5)),
            }
        )
        require(
            len(row) == pool[sid, "top_all"][0] and row.total.sum() == pool[sid, "top_all"][1].sum(),
            "Wrong endothelial subset",
        )
        row.to_parquet(DIR / f"{sid}.parquet", index=False)
        print(sid, len(row), flush=True)


def check_capillary(rows, pool, genes, ratio):
    orig, strict, meta = signatures(rows, pool, genes, ratio)
    s = pd.DataFrame(rows).set_index("sid")
    cells = pd.concat([pd.read_parquet(DIR / f"{sid}.parquet").assign(sid=sid) for sid in s.index])
    cut = cells.value[cells.sid.isin(s.index[s.state.isin(CONTROL)])].median()
    totals = cells.assign(above=cells.value > cut).groupby("sid")
    f = pd.DataFrame(
        {
            "capillary score": np.log2((totals.cap.sum() + 0.5) / (totals.ven.sum() + 0.5)),
            "VE4_Cap share (published label)": totals.is_cap.mean(),
            "EC per unit": totals.unit.mean(),
            "share of EC above uninflamed median": totals.above.mean(),
            "cells": totals.size(),
            "counts": totals.total.sum(),
        }
    )
    f = f[f.cells >= 40]
    n = pericyte.compare_rows("claims_capillary_samples", f)
    old = screen.table("claims_capillary")
    second = screen.table("claims_capillary_strict")
    for row in old.itertuples():
        pericyte.check_values(pericyte.paired(f[[row.feature]], s, row.contrast)[row.feature], row)
    for band, col in [("0-200", "top_all"), ("200-800", "deep_all")]:
        eligible = [r["sid"] for r in rows if r["donor"] not in TRAIN and pool[r["sid"], col][0] >= 40]
        x = np.stack([pool[i, col][1] for i in eligible])
        a, b = [x[:, genes.get_indexer(arm)].sum(1) + 0.5 for arm in strict]
        v = pd.DataFrame(
            {
                "capillary genes / all counts": np.log2(a / x.sum(1)),
                "venous genes / all counts": np.log2(b / x.sum(1)),
                "capillary : venous": np.log2(a / b),
            },
            index=eligible,
        )
        for row in second[second.band == band].itertuples():
            pericyte.check_values(pericyte.paired(v[[row.feature]], s, row.contrast)[row.feature], row)
    details = {
        label: {"up": a.tolist(), "down": b.tolist()}
        for label, (a, b) in [("original", orig), ("strict", strict)]
    }
    return (
        {
            "claims_capillary_samples": n,
            "claims_capillary": len(old),
            "claims_capillary_strict": len(second),
        },
        meta,
        details,
    )


def collect():
    lock.verify()
    rows, pool = bulk.collect()
    genes = atlas.genes()
    ratio = ratios(rows, pool)
    verified = screen_review(rows, pool, genes, ratio)
    print(verified, flush=True)
    counts, meta, details = check_capillary(rows, pool, genes, ratio)
    print(counts, meta, flush=True)
    writej(
        OUT / "screen_check.json",
        {
            "checked": verified | counts,
            "strict_review": meta,
            "signatures": details,
            "clinical_estimate": False,
        },
    )
    writej(
        LOG / "screen_check.json",
        {"date": now(), "collection": os.getenv("SLURM_JOB_ID"), "data": sha(OUT / "screen_check.json")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        collect()
    else:
        run(int(os.environ["SLURM_ARRAY_TASK_ID"]))
