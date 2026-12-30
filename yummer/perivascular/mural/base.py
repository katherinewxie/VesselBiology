"""Read the frozen YUMMER inputs and apply the mural and stromal RNA evidence rules."""

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha

from ...core import CACHE, OUT, ROOT
from ...response.base import BASE as RESPONSE
from ...response.base import WORK as OLD
from ...response.base import check, load_cells, matrix, previous, readouts
from ...tumor.domains import expand, read_masks, support
from ...tumor.matrices import M, O, T

HERE = Path(__file__).resolve().parent
SAVE = OUT / "perivascular/mural"
WORK = CACHE / "perivascular/mural"
P = readj(HERE / "plan.json")
GATES = P["gates"]
PROGRAMS = {k: v.split() for k, v in P["programs"].items()}
GENES = sorted(
    set(P["individual"].split()).union(*PROGRAMS.values(), *(v["genes"].split() for v in GATES.values()))
)
READS = {**PROGRAMS, **{k: [k] for k in GENES}}
LABELS = list(GATES)
GATE_PANEL = sorted(set().union(*(d["genes"].split() for d in GATES.values())))
CLEAN = ["clean_mural", "clean_channel", "clean_fibro"]
TARGETS = [*LABELS, *CLEAN, "double", "mural_only", "fibro_only", "mural_no_fibro", "fibro_no_mural"]
AREAS = ["whole", "main", "inner100", "panel_b", "no_strip"]
VARIANTS = ["base", "direct", "multi", "four", "strict"]
BANDS = ["all", *P["bands"], "immediate", "adjacent", "within50"]
IMMUNE = ["T", "NK", "B", "myeloid"]


def ratio(x, y, scale=1):
    return float(x) * scale / float(y) if y else None


def read_panel(a, genes, depth, rule="primary"):
    """Apply gates without using position, wall status or response label."""
    need, threshold, factor = {"primary": (2, 3, 1), "tight": (3, 5, 1.5), "loose": (2, 2, 0.5)}[rule]
    out = {}
    for label, spec in GATES.items():

        def z(key, spec=spec):
            cols = genes.get_indexer(spec[key].split())
            require((cols >= 0).all(), "Unmeasured gate member")
            return a[:, cols]

        counts = z("genes")
        k = counts.sum(1)
        out[label] = (
            ((counts > 0).sum(1) >= need)
            & (k >= threshold)
            & (k * 10000 >= spec["per10k"] * depth * factor)
            & (z("anchor").sum(1) > 0)
        )
    return out


def classify(hits, eligible, clean):
    """Preserve cross-lineage overlaps plus high-specificity alternatives."""
    flags = {k: v & eligible for k, v in hits.items()}
    m, f = flags["mural"], flags["fibro"]
    flags.update({k: flags[k[6:]] & clean for k in CLEAN})
    flags.update(
        double=m & f,
        mural_only=m & ~f & clean,
        fibro_only=f & ~m & clean,
        mural_no_fibro=m & ~f,
        fibro_no_mural=f & ~m,
    )
    return flags


def overlap(group, marker):
    """Show direct gate/readout overlap, including dual-positive labels."""
    gates = [k for k in LABELS if group == k]
    if group in CLEAN:
        gates = [group[6:]]
    if group in ("double", "mural_only", "fibro_only", "mural_no_fibro", "fibro_no_mural"):
        gates = ["mural", "fibro"]
    if group == "tumor":
        gates = []
    return sorted(set(READS[marker]) & {g for k in gates for g in GATES[k]["genes"].split()})


def paired_data(name):
    """Use the complete prior source chain for the matrix, cell rows, gates and territory."""
    receipt = readj(RESPONSE / "verification.json")
    require(receipt["status"] == "verified", "Response inputs not released")
    check(receipt["inputs"])
    before = readj(RESPONSE / "audit.json")
    old = OLD / name
    require(
        before["parents"][str((old / "cells.json").relative_to(ROOT))] == sha(old / "cells.json"),
        "Unsigned cells",
    )
    previous(old / "cells.json")
    info = readj(O / "verification.json")
    require(info["local"][f"{name}/regions.npz"] == sha(O / name / "regions.npz"), "Changed territory")
    base = OUT / name / "base"
    x, obs, g = matrix(name)
    c = load_cells(name)
    require(
        np.array_equal(obs.cell_id, c.cell_id) and np.array_equal(obs.transcript_counts, c.depth),
        "Cell order or count mismatch",
    )
    require(not (set(g) & {"Rgs5", "Acta2", "Myl9", "Col3a1", "Dcn"}), "Check unavailable markers")
    require(set(GENES) <= set(g), "Mural panel changed")
    require(
        sha(base / "calls.parquet") == readj(base / "receipt.json")["files"]["calls.parquet"],
        "Blood evidence changed",
    )
    blood = pd.read_parquet(base / "calls.parquet").set_index("cell_id").call
    evidence = blood.reindex(c.cell_id)
    require(
        blood.index.is_unique
        and len(blood) == c.main.sum()
        and np.array_equal(evidence.notna(), c.main),
        "Blood labels missing",
    )
    c["wall_call"] = evidence.fillna("outside").to_numpy()
    c["eligible"] = (c.wall_call != "blood") & ~c.has_endothelial
    c["immune"] = c[["has_" + k for k in IMMUNE]].any(axis=1)
    c["clean"] = c.eligible & ~c.immune & ~c.has_tumor
    c["blood"] = c.wall_call == "blood"
    c["tumor"] = c.group == "tumor"
    c["myeloid"] = c.group == "myeloid"
    c["all"] = True
    measures, _ = readouts(x, g, READS)
    require(
        np.array_equal(
            measures[:, list(READS).index("Col1a1")], x[:, g.get_loc("Col1a1")].toarray().ravel()
        ),
        "Readout alignment",
    )
    gate_matrix = measures[:, pd.Index(READS).get_indexer(GATE_PANEL)]
    for rule in ("primary", "loose", "tight"):
        hits = read_panel(gate_matrix, pd.Index(GATE_PANEL), c.depth.to_numpy(), rule)
        if rule == "primary":
            require(np.array_equal(hits["fibro"], c.has_stromal), "Frozen stromal gate not reproduced")
            for k, v in hits.items():
                c["raw_" + k] = v
        flags = classify(hits, c.eligible.to_numpy(), c.clean.to_numpy())
        for k, v in flags.items():
            c[k if rule == "primary" else rule + "_" + k] = v
    return c, measures


def territories(name):
    tissue = support(name)
    masks = read_masks(name)
    with np.load(T / name / "bright.npz") as z:
        masks["no_strip"] = masks["main"] & ~z["drop"]
    return tissue, {k: expand(masks[k], tissue) for k in AREAS}


def sources(name):
    f = OUT / name / "base"
    s = [
        HERE.parent.parent / "core.py",
        HERE.parent.parent / "run.sbatch",
        HERE.parent.parent / "tumor/domains.py",
        HERE.parent.parent / "tumor/matrices.py",
        HERE.parent.parent / "tumor/measure.py",
        HERE.parent.parent / "response/base.py",
        HERE.parent.parent / "response/plan.json",
        HERE.parent.parent / "plan.json",
        O / "verification.json",
        O / "boundary.json",
        O / name / "regions.npz",
        OUT / "verification.json",
        OUT / name / "evidence.json",
        RESPONSE / "verification.json",
        RESPONSE / "audit.json",
        HERE / "base.py",
        HERE / "plan.json",
        f / "maps.npz",
        f / "profiles.parquet",
        f / "calls.parquet",
        f / "receipt.json",
        CACHE / name / "intake.json",
        CACHE / name / "support.npz",
        T / name / "bright.npz",
        M / name / "receipt.json",
        M / name / "rna.npz",
        M / name / "obs.parquet",
        OLD / name / "cells.json",
        OLD / name / "cells.parquet",
    ]
    for variant in ["strict"]:
        d = CACHE / name / variant
        s.extend(d / k for k in ["maps.npz", "profiles.parquet", "receipt.json"])
    return s


def stage(name):
    folder = WORK / name
    previous(folder / "measured.json")
    c = pd.read_parquet(folder / "cells.parquet")
    with np.load(folder / "counts.npz", allow_pickle=False) as z:
        y = z["y"]
    require(y.shape == (len(c), len(READS)), "Inconsistent markers")
    return c, y


def field(c, width, shift=0):
    return np.floor((c.y_um.to_numpy() + shift) / width).astype(int) * 100000 + np.floor(
        (c.x_um.to_numpy() + shift) / width
    ).astype(int)


def depth_strata(depth):
    return np.digitize(depth, [50, 100, 200, 300, 450, 600, 800, 1000, 1250, 1500, 2000])


def band_index(dist):
    return np.searchsorted(P["edges_um"], dist, side="left")


def groups(dist):
    bands = band_index(dist)
    return {
        "all": np.ones(len(dist), bool),
        **{k: bands == j for j, k in enumerate(P["bands"])},
        "immediate": dist <= 10,
        "adjacent": (dist > 10) & (dist <= 25),
        "within50": dist <= 50,
    }
