"""Verify the exploratory summaries against independent scalar calculations.

Run in the primary checkout. Only aggregate outputs and their hashes are
needed on the machine that assembles the offline report.
"""

import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from arborst.common import hash_files, now, readj, require, sha, writej

from . import atlas, groups, lock, markers, measure, regions, replay, screen, summary
from . import sources as src

HERE = Path("stage2_review")
PROOF = src.LOG / "audit.json"
LEDGERS = [
    "atlas",
    "cuffs",
    "external",
    "local",
    "local_plan",
    "marker_plan",
    "markers",
    "masked",
    "mural",
    "nuclei",
    "plan",
    "quality",
    "screen_check",
    "summary",
    "transfer",
    "transfer_plan",
    "views",
]
RELATED = [
    "rna_review/fit.py",
    "rna_review/likelihood.py",
    "rna_review/sources.py",
    "src/arborst/common.py",
    "src/arborst/acquire.py",
    "src/arborst/crosswalk.py",
    "visual_review/extract.py",
    "scripts/env.sh",
    "visual_review/review.sbatch",
]


def weighted(u, feature):
    """Direct risk-set sums from separate arm totals. Do not call the matrix estimator."""
    hi = lo = scale = exposure = 0.0
    rich = free = 0
    for _, frame in u.groupby("stratum"):
        a, b = frame[frame.high], frame[~frame.high]
        if a.empty or b.empty:
            continue
        rich += len(a)
        free += len(b)
        x, y = float(a.total.sum()), float(b.total.sum())
        ah = float(a[feature].to_numpy().sum())
        bl = float(b[feature].to_numpy().sum())
        hi += ah * y / (x + y)
        lo += bl * x / (x + y)
        scale += x * y / (x + y)
        exposure += x + y
    if min(rich, free) < 5:
        return None
    eps = scale / (2 * exposure)
    return np.log2((hi + eps) / (lo + eps))


def direct():
    ref = readj(summary.DATA)["checks"]
    groups_by_donor = defaultdict(list)
    names = summary.codes()
    for r in atlas.rows():
        if r["reason"] != "eligible":
            continue
        c = replay.cells(r["sid"])
        q = c[regions.selected(c)]
        d = q[q.broad == "Pericyte"]
        for f in measure.SOURCE:
            observed = int(d[f].sum())
            expected = int(q[f].sum()) * int(d.total.sum()) / int(q.total.sum())
            groups_by_donor[names[r["donor"]], f].append((observed, expected))
        for f in ("panel", "SELE", "LEPR"):
            target, tag, feat = measure.PRIMARY[f]
            u = groups.group_rows(c, groups.Design(target, 4, tag == "away"))
            estimate = weighted(u, groups.EXTENDED.get(feat, [feat]))
            if estimate is not None:
                groups_by_donor[names[r["donor"]], f].append(estimate)
    count = 0
    for key, record in ref.items():
        result = record["rosters"]["filtered"]
        observed = {}
        n = 0
        for (code, f), values in groups_by_donor.items():
            if f != key:
                continue
            if key in measure.SOURCE:
                a, b = np.sum(values, axis=0)
                value = np.log2((a + 0.5) / (b + 0.5))
            else:
                value = np.mean(values)
            observed[code] = value
            n += len(values)
        require(
            set(observed) == set(result["values"])
            and n == result["samples"]
            and all(abs(x - result["values"][k]) < 1e-11 for k, x in observed.items()),
            "Donor discrepancy",
        )
        v = np.array([observed[d] for d in names.values() if d in observed])
        count += len(v)
        nonzero = v[abs(v) > 1e-12]
        p = stats.binomtest(int((nonzero > 0).sum()), len(nonzero)).pvalue
        lo, hi = np.quantile(
            np.random.default_rng(23917).choice(v, size=(20000, len(v))).mean(1), [0.025, 0.975]
        )
        require(
            np.allclose(
                [v.mean(), lo, hi, p],
                [result[k] for k in ("mean", "lo", "hi", "p_sign")],
                atol=1e-11,
                rtol=0,
            ),
            "Statistical discrepancy",
        )
    return count


def records():
    lock.freeze(check=True)
    require(screen.review() == readj(screen.SCREEN), "Branch summaries changed")
    ledgers = {k: readj(src.LOG / f"{k}.json") for k in LEDGERS}
    require(markers.verify().items() <= ledgers["markers"].items(), "Marker inputs changed")
    output = ledgers["summary"]["outputs"].copy()
    for name in (
        "quality",
        "views",
        "markers",
        "cuffs",
        "local",
        "masked",
        "mural",
        "external",
        "transfer",
        "screen_check",
    ):
        output[str(src.OUT / f"{name}.json")] = ledgers[name]["output" if name == "external" else "data"]
    require(all(sha(p) == h for p, h in output.items()), "Published artifact differs from its receipt")
    output[str(screen.SCREEN)] = sha(screen.SCREEN)
    raw = {}
    for k, name, n in (
        ("regions", "regional", 294),
        ("external", "external", 50),
        ("transcripts", "transcripts", 53),
    ):
        p = src.STORE / f"{k}.json"
        manifest = readj(p)
        require(
            sha(p) == ledgers["nuclei" if k == "transcripts" else "quality"][name]
            and len(manifest) == n,
            "Raw material receipt",
        )
        check = {}
        for path, rec in manifest.items():
            require(
                Path(path).stat().st_size == rec["bytes"] and sha(path) == rec["sha256"],
                "Changed raw object",
            )
            check[rec["url"]] = rec["sha256"]
        require(len(check) == n, "Duplicate input")
        from arborst.common import digest

        raw[k] = {
            "files": n,
            "bytes": sum(r["bytes"] for r in manifest.values()),
            "content_digest": digest(check),
        }
    require(
        ledgers["external"]["retrieval"] == ledgers["quality"]["external"],
        "Inconsistent transfer cohort",
    )
    return ledgers, output, raw


def main(check=False):
    ledgers, output, raw = records()
    inputs = [
        *HERE.glob("*.py"),
        *HERE.glob("*plan.json"),
        *(Path(p) for p in RELATED),
        *(src.LOG / (s + ".json") for s in LEDGERS),
    ]
    q = readj(src.OUT / "quality.json")
    nuc = ledgers["nuclei"]
    require(
        nuc["results"]["mismatches"] == 0
        and nuc["verified"] == 53
        and q["cohorts"]["eligible"]["cells"] == nuc["results"]["filtered"]["cells"],
        "Mismatch in primary counts",
    )
    counts = direct()
    require(counts == 70, "Unexpected total of donor estimates")
    for x in ledgers["plan"]["frozen"]:
        require(sha(x) == lock.FIXED[x], "Stale qualification")
    state = {
        "source": src.REV,
        "baseline": lock.PREVIOUS,
        "patient_inference": False,
        "status": "verified",
        "counts_checked": counts,
        "raw": raw,
        "inputs": hash_files(inputs) | lock.FIXED,
        "outputs": output,
    }
    if check:
        old = readj(PROOF)
        require(all(old[k] == v for k, v in state.items()), "Current study changed")
    else:
        writej(PROOF, state | {"date": now(), "job": os.getenv("SLURM_JOB_ID")})
    print(
        "Checked",
        len(state["inputs"]),
        "inputs and",
        len(output),
        "aggregate files,",
        counts,
        "donor values",
        sha(PROOF),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    main(p.parse_args().check)
