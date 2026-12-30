"""Repeat the spatial follow-ups without changing evidence used by the report.

Run after the individual analyses. The array writes to its own cache. Aggregate
only a successful array by passing --finish with that array ID. An optional
archive comparison uses the retained pre-cleanup run from this workspace.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from unittest.mock import patch

from arborst.common import digest, hash_files, require, sha
from discovery import (
    atlas_context,
    context,
    context_local,
    context_scale,
    context_selection,
    core,
    neighbors,
    ordering,
    transcripts,
)
from refinement import records

LOG = Path("runs/discovery")
ROOT = core.CACHE / "repeat"
OLD = core.CACHE / "replay0" / "results"
MODS = (context, ordering, neighbors, transcripts)
STANDALONE = (atlas_context, context_local, context_selection)


def folder(jobid):
    require(jobid.isdigit(), "Expected numeric array ID")
    return ROOT / jobid


def section_equal(first, second):
    a, b = (records.receipt(p) for p in (first, second))
    for key in ("job", "array", "task", "completed", "elapsed_s", "peak_mib"):
        a.pop(key)
        b.pop(key)
    require(a == b, "Different RNA analysis")
    require(
        sha(first.with_suffix(".bits")) == sha(second.with_suffix(".bits")) == b["bits"],
        "Different native positions",
    )
    return digest(a)


def cache(module, work):
    key = "ROOT" if module is transcripts else "CACHE"
    path = getattr(module, key)
    return patch.object(module, key, work / path.name)


def check_parts(work, i):
    stamps = {}
    if i < 20:
        for mod in MODS:
            path = transcripts.ROOT if mod is transcripts else mod.CACHE
            first = path / f"{i:02d}.json"
            second = work / path.name / first.name
            if mod is transcripts:
                stamps[path.name] = section_equal(first, second)
            else:
                require(sha(first) == sha(second), f"Different {path.name} in section {i}")
                stamps[path.name] = sha(first)
    elif i < 22:
        mod = (ordering, neighbors)[i - 20]
        first = mod.CACHE / "extra.json"
        require(
            sha(first) == sha(work / mod.CACHE.name / "extra.json"), "Different extra donor positions"
        )
        stamps[mod.CACHE.name] = sha(first)
    else:
        mod = STANDALONE[i - 22]
        require(sha(mod.OUT) == sha(work / mod.OUT.name), "Different epithelial context result")
        stamps[mod.OUT.stem] = sha(mod.OUT)
    return stamps


def run(i):
    work = folder(os.environ["SLURM_ARRAY_JOB_ID"])
    work.mkdir(exist_ok=True, parents=True)
    if i < 20:
        for mod, fn in zip(
            MODS, (context.run, ordering.run, neighbors.wall, transcripts.measure), strict=True
        ):
            with cache(mod, work):
                fn(i)
    elif i < 22:
        mod = (ordering, neighbors)[i - 20]
        with cache(mod, work):
            mod.extra()
    else:
        mod = STANDALONE[i - 22]
        records.seal(work / mod.OUT.name, mod.collect())
    stamps = check_parts(work, i)
    records.seal(
        work / f"part_{i:02d}.json", {"index": i, "script": sha(Path(__file__)), "results": stamps}
    )
    print("Equal", i, sorted(stamps))


def old_release():
    """The earlier run predates source cleanup. Retain all scientific fields."""
    files = {}
    for filename in ("bands.tsv", "donors.tsv", "effects.tsv", "sensitivity.tsv", "views.npz"):
        require(sha(OLD / filename) == sha(core.RESULT / filename), f"Earlier output differs {filename}")
        files[filename] = sha(OLD / filename)
    comparisons = {}
    for name in ("summary", "views", "molecules", "adhesion", "posthoc", "protein", "verify"):
        a, b = (records.receipt(p / f"{name}.json") for p in (OLD, core.RESULT))
        different = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        require(
            set(different)
            <= {
                "sources",
                "job",
                "elapsed_s",
                "completed",
                "peak_mib",
                "sealed_sections_sha256",
                "private_receipts",
                "receipts_sha256",
            },
            f"Numerical results differ in {name}",
        )
        comparisons[name] = {
            "changed_metadata": different,
            "unchanged_fields": sorted(set(a) - set(different)),
            "before": sha(OLD / f"{name}.json"),
            "after": sha(core.RESULT / f"{name}.json"),
        }
    return {"identical_files": files, "same_measurements": comparisons}


def finish(jobid, include_archive):
    work = folder(jobid)
    code = sha(Path(__file__))
    stamps = []
    for i in range(25):
        rec = records.receipt(work / f"part_{i:02d}.json")
        require(
            rec["script"] == code and rec["index"] == i and rec["results"] == check_parts(work, i),
            "Stale replay",
        )
        stamps.append(rec)
    equal = {}
    for mod, fn in zip(
        MODS,
        (context.summarize, ordering.summary, neighbors.summary, transcripts.summarize),
        strict=True,
    ):
        name = "PUBLIC" if mod is transcripts else "OUT"
        original = getattr(mod, name)
        fresh = work / original.name
        with cache(mod, work), patch.object(mod, name, fresh):
            fn()
        if mod is transcripts:
            a, b = records.receipt(original), records.receipt(fresh)
            for data in (a, b):
                data.pop("receipts_sha256")
            require(a == b, "Different native RNA results in the summary")
        else:
            require(sha(original) == sha(fresh), f"Reaggregation changed {original.name}")
            equal[original.name] = sha(fresh)
    for mod in STANDALONE:
        equal[mod.OUT.name] = sha(work / mod.OUT.name)
    # The density check explicitly requires the exact original private section hashes.
    target = work / context_scale.OUT.name
    with cache(context, work), patch.object(context_scale, "OUT", target):
        context_scale.run()
    require(sha(target) == sha(context_scale.OUT), "Scale sensitivity changed")
    equal[target.name] = sha(target)
    result = {
        "status": "verified",
        "job": os.getenv("SLURM_JOB_ID"),
        "array": jobid,
        "script": code,
        "part_digest": digest(stamps),
        "checked_sections": 20,
        "checked_additional_samples": 22,
        "identical_files": equal,
        "native_rna": "All positions, panel counts, strata, effects and intervals identical. Excluded section execution metadata and its dependent summary fingerprint.",
        "signed_inputs": hash_files([transcripts.PUBLIC, *[core.RESULT / k for k in equal]]),
    }
    if include_archive:
        result["previous"] = old_release()
    records.seal(LOG / "replay.json", result)
    print("Replayed", jobid, sorted(equal))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--finish")
    cli.add_argument("--archive", action="store_true")
    options = cli.parse_args()
    if options.finish:
        finish(options.finish, options.archive)
    else:
        run(records.job_index(None, 25))
