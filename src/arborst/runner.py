"""Content-checked sequential runs. No biological endpoints are implemented."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .common import (
    DATA,
    ROOT,
    RUN,
    SEED,
    atomic,
    digest,
    hash_files,
    label,
    now,
    output_dir,
    readj,
    require,
    sha,
    verify,
    writej,
)

STAGES = ["audit", "register", "reference", "geometry", "train", "benchmark", "report"]
MODULES = ["audit", "registration", "reference", "geometry", "training", "benchmark", "report"]


@dataclass
class Result:
    inputs: list
    outputs: list
    summary: dict
    status: str = "complete"
    exclusions: list = field(default_factory=list)
    deviations: list = field(default_factory=list)
    needs: list = field(default_factory=list)
    next_task: str = ""
    commands: list = field(default_factory=list)
    configs: list = field(default_factory=list)


def short_cmd(args):
    return f"python -m arborst.cli {args.command} --mode {args.mode}"


def run_tests(n, folder):
    files = sorted(Path("tests").glob(f"test_{n:02d}_*.py"))
    require(files, "No stage tests")
    cmd = [sys.executable, "-m", "pytest", "-q", "--disable-warnings", *map(str, files)]
    cp = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    atomic(folder / f"{n:02d}-tests.log", cp.stdout)
    print(cp.stdout, flush=True)
    require(cp.returncode == 0, "Stage tests failed")
    passed = re.findall(r"(\d+) passed", cp.stdout)
    require(passed, "No test result")
    return int(passed[-1])


def portable_environment():
    versions = {
        k: importlib.metadata.version(k)
        for k in (
            "numpy",
            "pandas",
            "pyarrow",
            "scipy",
            "shapely",
            "scikit-image",
            "opencv-python-headless",
            "tifffile",
            "imagecodecs",
            "matplotlib",
            "h5py",
            "pymupdf",
            "torch",
            "requests",
        )
    }
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        versions=versions,
        module=os.environ.get("LOADEDMODULES"),
        cpus=len(os.sched_getaffinity(0)),
        slurm_job=os.environ.get("SLURM_JOB_ID"),
        allocated_mb=os.environ.get("SLURM_MEM_PER_NODE"),
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "none on controller"),
        free_gib=round(shutil.disk_usage(DATA).free / 2**30, 1),
    )


def provenance(src):
    return {label(p): sha(p) for p in src if p.is_file()}


def dependencies(n):
    src = ROOT / "src" / "arborst"
    active = [src / (k + ".py") for k in (MODULES[n - 1], "common", "plotting")]
    if n == 1:
        active.extend(
            src / (k + ".py")
            for k in ("metadata", "pairing", "crosswalk", "acquire", "components", "xenium", "qptiff")
        )
    if n == 2:
        active.extend(src / (k + ".py") for k in ("warp", "landmarks"))
    if n == 3:
        active.extend(src / (k + ".py") for k in ("design", "weak", "readers", "sampling"))
    if n == 4:
        active.append(src / "geo_stage.py")
    if n in [4, 5, 6, 7]:
        active += [src / "profiles.py"]
    if n == 5:
        active.extend(src / (k + ".py") for k in ("network", "channels", "inference", "learning"))
    if n == 6:
        active.extend(
            src / (k + ".py")
            for k in ("metrics", "score_fields", "frozen", "estimates", "uncertainty", "qualification", "benchplots")
        )
    if n == 7:
        active.extend(
            src / (k + ".py")
            for k in ("bundle", "bundle_loader", "paperplots", "manuscript", "typeset",
                      "coverageplots", "fieldplate", "evidence", "check_values")
        )
        active += [src / "paper_preamble.tex", ROOT / "scripts" / "check_benchmark.py"]
    return [
        *active,
        ROOT / "uv.lock",
        ROOT / "pyproject.toml",
        ROOT / "ArborST_proposal.tex",
        *sorted((ROOT / "prompts" / "prompts").glob(f"{n:02d}_*.md")),
        *sorted((ROOT / "tests").glob(f"test_{n:02d}_*.py")),
    ]


def record_path(n, mode="full"):
    return (RUN if mode == "full" else RUN / "pilot") / f"{n:02d}.json"


def validate(n, mode="full", deep=True):
    path = record_path(n, mode)
    require(path.exists(), f"Missing stage {n:02d} ({mode})")
    rec = readj(path)
    require(rec["stage"] == n and rec["mode"] == mode, "Unexpected receipt")
    require(
        digest(rec["source_hashes"]) == rec["source_sha256"]
        and digest(rec["config_hashes"]) == rec["config_sha256"],
        "Invalid receipt",
    )
    require(rec["status"] in ("complete", "partial"), f"Stage {n} is blocked")
    verify(rec["source_hashes"])
    verify(rec["config_hashes"])
    if n > 1:
        require(
            sha(record_path(n - 1, mode)) == rec["parent_sha256"], "Stale dependency. Rerun in order."
        )
    if deep:
        verify(rec["output_hashes"])
        verify(rec["input_hashes"])
    return rec


def worker(args):
    n = STAGES.index(args.command) + 1
    require(n > 1, "Use the audit preparation commands for the first stage")
    for parent in range(1, n):
        validate(parent, args.mode, deep=False)
    if args.mode == "pilot":
        require(not record_path(n, "full").exists(), "Full series already released")
    module = importlib.import_module("arborst." + MODULES[n - 1])
    module.worker(args)


def status():
    lines = [
        "# Stage I run status",
        "",
        "The full series is authoritative. Pilot files exercise the same code on a bounded scope. No Stage II analyses are enabled.",
        "",
    ]
    for mode in ["full", "pilot"]:
        lines += [
            "## " + mode.capitalize(),
            "",
            "| Step | State | Tests | Handoff |",
            "|---|---|---:|---|",
        ]
        stale = False
        for n, name in enumerate(STAGES, 1):
            f = record_path(n, mode)
            if not f.exists():
                continue
            r = readj(f)
            try:
                validate(n, mode, False)
            except (ValueError, FileNotFoundError):
                stale = True
            state = "stale" if stale else r["status"]
            lines.append(
                f"| [{n:02d} {name}]({f.relative_to(RUN)}) | {state} | {r['tests_passed']} | {r['next_task']} |"
            )
        lines += [""]
    atomic(RUN / "status.md", "\n".join(lines))


def execute(args):
    if args.command == "verify":
        for n in range(1, args.through + 1):
            validate(n, args.mode, True)
            print("Checked", n, STAGES[n - 1], flush=True)
        print("Inputs, outputs, code, configuration and stage chain verified")
        return
    n = STAGES.index(args.command) + 1
    start = time.monotonic()
    stamp = now()
    path = record_path(n, args.mode)
    folder = output_dir(path.parent)
    if args.mode == "pilot" and record_path(n, "full").exists():
        raise ValueError(
            "Run pilots in a fresh project root after a full release, to protect the full outputs."
        )
    if n > 1:
        for parent in range(1, n):
            validate(parent, args.mode, deep=parent == n - 1)
    source = provenance(dependencies(n))
    if path.exists() and not args.force:
        try:
            r = validate(n, args.mode)
            require(r["source_hashes"] == source, "Code changed")
            print("Reused verified stage", n, r["summary"])
            return
        except (FileNotFoundError, ValueError) as exc:
            print("Invalidated", path, exc, flush=True)
    tests = run_tests(n, folder)
    env = portable_environment()
    module = importlib.import_module("arborst." + MODULES[n - 1])
    result = module.execute(args)
    require(source == provenance(dependencies(n)), "Source changed during execution")
    require(result.status in ("complete", "partial", "blocked"), "Missing run status")
    require(result.outputs, "A stage may not produce an empty release")
    config = hash_files([ROOT / "pyproject.toml", *result.configs])
    record = dict(
        stage=n,
        mode=args.mode,
        status=result.status,
        commands=[*result.commands, short_cmd(args)],
        summary=result.summary,
        source_hashes=source,
        source_sha256=digest(source),
        controller_hashes=provenance(
            [ROOT / "src" / "arborst" / (k + ".py") for k in ["cli", "runner"]]
            + [ROOT / "scripts" / k for k in ["cpu.sbatch", "env.sh", "gpu.sbatch"]]
        ),
        config_hashes=config,
        config_sha256=digest(config),
        tests_passed=tests,
        release="S-BIAD3788 + CellAtlas.io Xenium with validation",
        input_hashes=hash_files(result.inputs),
        output_hashes=hash_files(result.outputs),
        parent_sha256=sha(record_path(n - 1, args.mode)) if n > 1 else None,
        seed=SEED,
        started=stamp,
        finished=now(),
        elapsed_s=round(time.monotonic() - start, 3),
        peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2),
        environment=env,
        exclusions=result.exclusions,
        deviations=result.deviations,
        unresolved=result.needs,
        next_task=result.next_task,
    )
    if path.exists():
        atomic(
            output_dir(folder / "history") / (path.stem + "-" + sha(path)[:12] + ".json"),
            path.read_bytes(),
        )
    writej(path, record)
    status()
    print(result.summary, flush=True)
