"""Post-screen check of Igf2bp1 in the public libraries and after excluding all 26 candidates.

After the verified refcheck, run from the repository root.

sbatch --parsable --job-name=ym-reflead --output=runs/cache/yummer/response/refcheck/%x-%A_%a.log yummer/run.sbatch yummer.response.refcheck.lead_check

Keep the public QC, anchors and fixed territory unchanged. Recompute both the reference
marker ranking and the local stromal guard denominator with the reduced gene universe.
Count Igf2bp1 in all public cells and the fixed QC subset to expose weak public support.
Public and spatial rates are assay-specific, with no between-platform calibration.
"""

import os
from itertools import chain

import numpy as np
import pandas as pd

from arborst.common import readj, require, tsv, writej

from ...core import ROOT, check, private
from ...tumor.discover import normal, top
from ...tumor.matrices import MAIN, PUBLIC, REF, load
from .fit import CLASSES, LABELS, P, classify, guarded, matrix_rich, panel, proxy_labels, rates
from .sources import HERE, SAVE, WORK, off_panel
from .transfer import get_fit
from .verify import digest_files

TARGET = "Igf2bp1"
DISCOVERY = HERE.parent / "discovery.json"
EXTRA = set(readj(DISCOVERY)["genes"].split())


def measure(z, total, use):
    library = int(total[use].sum())
    count = int(z[use].sum())
    return {
        "n": int(use.sum()),
        "library": library,
        "count": count,
        "detected": int(np.count_nonzero(z[use])),
        "multiple": int(np.count_nonzero(z[use] >= 2)),
        "rate": 10000 * count / library if library else None,
    }


def refit(fit, allowed):
    counts = {}
    genes = None
    rows = []
    for name in PUBLIC:
        x, obs, g, keep = load(name)
        require(TARGET in keep and allowed <= keep, "Missing public symbol")
        require(genes is None or g.equals(genes), "Mismatched feature order")
        genes = g
        y, qc = proxy_labels(x, obs, g, off_panel(name))
        sel = g.isin(allowed)
        filtered = x[qc]
        counts[name] = np.stack([rates(filtered[y == k], sel) for k in CLASSES])
        z = top(x, g, [TARGET]).ravel()
        total = np.asarray(x.sum(1)).ravel()
        for rule, use in [("all", np.ones(len(obs), dtype=bool)), ("qc", qc)]:
            rows.append(dict(library_id=name, group=rule, **measure(z, total, use)))
        for label in LABELS:
            rows.append(dict(library_id=name, group=label, **measure(z[qc], total[qc], y == label)))
        require(
            sum(r["count"] for r in rows if r["library_id"] == name and r["group"] in LABELS)
            == z[qc].sum(),
            "Public counts do not partition",
        )
    skin, valid = normal("5w", genes)
    require(allowed <= valid, "Missing skin symbol")
    fib = matrix_rich(skin, genes)
    background = np.vstack([rates(skin[a], sel) for a in [fib, ~fib]])
    changes = {}
    for omit, previous in fit["models"].items():
        marks, _ = panel([s for s in PUBLIC if s != omit], counts, background, sel, genes)
        require(not (set(chain.from_iterable(marks.values())) & EXTRA), "Discovery marker leak")
        changes[omit] = {
            k: sorted(set(previous[k]) ^ set(marks[k]))
            for k in CLASSES
            if set(previous[k]) != set(marks[k])
        }
        if omit == "all":
            model = marks
    table = pd.DataFrame(rows)
    summary = {}
    for kind, block in table.groupby("group"):
        v = {key: int(block[key].sum()) for key in ["n", "library", "count", "detected", "multiple"]}
        v["positive_libraries"] = int((block["count"] > 0).sum())
        summary[kind] = v
    return summary, table, model, changes


def section(name, model, allowed, former):
    x, obs, g, keep = load(name)
    require(TARGET in keep and allowed <= keep, "Missing spatial symbol")
    z = top(x, g, [TARGET]).ravel()
    total = np.asarray(x.sum(1)).ravel()
    require(np.array_equal(obs.transcript_counts, total), "Local depth mismatch")
    with np.load(WORK / name / "calls.npz", allow_pickle=False) as cache:
        primary = cache["primary"]
        guard = cache["guard"]
    region = primary != "outside"
    ix = pd.Index(list(chain.from_iterable(model.values())))
    calls = classify(top(x, g, ix), ix, model)
    base = np.asarray(x[:, g.isin(allowed)].sum(1)).ravel()
    screened = guarded(x, g, base, model, calls)
    prior_depth = np.asarray(x[:, g.isin(former["allowed"])].sum(1)).ravel()
    drop_target = guarded(x, g, prior_depth - z, former["models"]["all"], primary)
    result = {
        "region": measure(z, total, region),
        "primary_changed": int(np.sum(region & (primary != calls))),
        "guard_changed": int(np.sum(region & (guard != screened))),
        "guard_changed_dropping_target_only": int(np.sum(region & (guard != drop_target))),
    }
    for key, labels in [("primary", calls), ("guard", screened)]:
        result[key] = {k: measure(z, total, region & (labels == k)) for k in LABELS}
        for item in ["n", "count", "library", "detected", "multiple"]:
            require(
                sum(info[item] for info in result[key].values()) == result["region"][item],
                "Spatial measurements do not partition",
            )
    return result


def run():
    out = private(SAVE / "lead_check")
    source = SAVE / "verification.json"
    prior = readj(source)
    require(prior["status"] == "verified", "Unverified transfer")
    check(ROOT, prior["files"])
    check(ROOT, prior["inputs"])
    fit = get_fit()
    old = set(fit["allowed"])
    require(len(EXTRA) == 26 and TARGET in old & EXTRA, "Audit plan changed")
    used = {m for model in fit["models"].values() for genes in model.values() for m in genes}
    guard_genes = set(chain.from_iterable(v.split() for v in P["guard_genes"].values()))
    require(not (EXTRA & (used | guard_genes)), "Discovery marker contributes to original votes")
    allowed = old - EXTRA
    public, ledger, model, changes = refit(fit, allowed)
    data = {
        "target": TARGET,
        "post_hoc": True,
        "additional_exclusions": sorted(old & EXTRA),
        "eligible": len(allowed),
        "marker_changes": changes,
        "public": public,
        "samples": {name: section(name, model, allowed, fit) for name in MAIN},
    }
    writej(out / "summary.json", data)
    tsv(ledger, out / "public.tsv")
    writej(
        out / "verification.json",
        {
            "job": os.getenv("SLURM_JOB_ID"),
            "status": "verified",
            "inputs": digest_files([HERE / "lead_check.py", source, DISCOVERY, REF / "skin.json"]),
            "files": digest_files([out / "summary.json", out / "public.tsv"]),
        },
    )
    print("Public", public, "panel changes", changes)
    for name, result in data["samples"].items():
        print(name, result["guard_changed"], result["guard"]["tumor"])


if __name__ == "__main__":
    run()
