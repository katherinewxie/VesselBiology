"""Attribute the receptor and other RNAs to independent gates and distances to blood evidence."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.stats import hypergeom

from arborst.common import readj, require, tsv, writej

from ...alternative import alternative
from ...core import CHECKS, OUT, ROOT, RULE, SAMPLES, raw, task
from ...molecules import index
from .common import HERE, MARKERS, WORKDIR, signed, source
from .tables import design, divide, read, records, transform

CONFIG = HERE / "local_plan.json"
L = readj(CONFIG)
FEATURES = {k: MARKERS[k] for k in L["readouts"].split()}


def molecular(name, c, genes, x):
    path = raw(name)[0] / "transcripts.parquet"
    buf = path.read_bytes()
    fingerprint = hashlib.sha256(buf).hexdigest()
    require(
        fingerprint == readj(OUT / name / "evidence.json")["molecules"]["parquet_sha256"],
        "Feature digest",
    )
    matrix = design(genes, FEATURES)
    active = np.sort(np.unique(matrix.indices))
    ids = pd.Index(c.cell_id)
    tags = genes[active]
    modes = ["Q20", "Q30", "nuclear", "Q30_nuclear"]
    depth = {k: np.zeros(len(c), dtype=np.int64) for k in modes}
    counts = {k: np.zeros((len(c), len(active)), dtype=np.int32) for k in modes}
    cols = ["qv", "is_gene", "cell_id", "feature_name", "overlaps_nucleus"]
    pf = pq.ParquetFile(pa.BufferReader(buf))
    for part in pf.iter_batches(450000, columns=cols, use_threads=False):
        mask = (part["qv"].to_numpy() >= 20) & pc.fill_null(part["is_gene"], False).to_numpy(
            zero_copy_only=False
        )
        b = part.filter(mask)
        row = index(b["cell_id"], ids, allow_unassigned=True)
        target = index(b["feature_name"], tags)
        own = row >= 0
        high = b["qv"].to_numpy() >= 30
        nucleus = b["overlaps_nucleus"].to_numpy() > 0
        for key, eligible in zip(
            modes, [own, own & high, own & nucleus, own & high & nucleus], strict=True
        ):
            depth[key] += np.bincount(row[eligible], minlength=len(c))
            j = eligible & (target >= 0)
            np.add.at(counts[key], (row[j], target[j]), 1)
    require(np.array_equal(c.depth, depth["Q20"]), "Per-cell total replay")
    require(np.array_equal(x[:, active].toarray(), counts["Q20"]), "Readout-level replay")
    require(all(np.all(v <= counts["Q20"]) for v in counts.values()), "Unexpected molecule subset")
    return {k: (transform(counts[k], matrix[active]), depth[k]) for k in modes}, fingerprint


def disjoint(c, base, alt):
    additional = alt | c.has_endothelial.to_numpy()
    group = c.group.to_numpy(dtype=str)
    immune = np.isin(group, ["T", "B", "NK"])
    return np.select(
        [
            base,
            additional,
            group == "tumor",
            group == "myeloid",
            immune,
            group == "stromal",
            group == "mixed",
        ],
        ["blood", "other_EC", "tumor", "myeloid", "lymphocytes", "stromal", "mixed"],
        default="other",
    )


def breakdown(c, z, base, alt, modes):
    region = c.region.to_numpy()
    bucket = disjoint(c, base, alt)
    primary = c.group.eq("tumor").to_numpy() & region
    vascular = z[RULE["core"] + RULE["blood"] + CHECKS["held"]].sum(1).to_numpy() > 0
    strict = (
        primary
        & c.panel_b.eq("tumor").to_numpy()
        & ~base
        & ~alt
        & ~c.has_endothelial.to_numpy()
        & ~vascular
        & (c.depth.to_numpy() >= 200)
    )
    bins = np.digitize(c.wall_um, L["distance_breaks_um"], right=True)
    broad = {k: region & (bucket == k) for k in sorted(set(bucket[region]))}
    require(np.array_equal(sum(broad.values()), region.astype(int)), "Partition coverage")
    tumor = {
        "tumor": primary,
        "guarded_tumor": strict,
        "blood": region & base,
        "nonblood": region & ~base,
    }
    out = []

    def pool(source, panel, tag, bin_, selection, y, d, full):
        tally = y[selection].sum(0, dtype=np.int64)
        lib = d[selection].sum()
        return pd.DataFrame(
            {
                "mode": source,
                "family": panel,
                "group": tag,
                "band": bin_,
                "marker": list(FEATURES),
                "cells": int(selection.sum()),
                "library": int(lib),
                "n": tally,
                "positive": (y[selection] > 0).sum(0),
                "region": full,
                "per10k": divide(1e4 * tally, lib),
                "share_pct": 100 * divide(tally, full),
            }
        )

    for key, (y, d) in modes.items():
        full = y[region].sum(0, dtype=np.int64)
        for tag, use in broad.items():
            out.append(pool(key, "partition", tag, "all", use, y, d, full))
        for tag, use in tumor.items():
            out.append(pool(key, "distance", tag, "all", use, y, d, full))
            for i, band in enumerate(["le10", "10_30", "30_100", "gt100"]):
                out.append(pool(key, "distance", tag, band, use & (bins == i), y, d, full))
            out.append(pool(key, "distance", tag, "gt30", use & (bins >= 2), y, d, full))
    return pd.concat(out, ignore_index=True)


def detection(z, n, draw):
    require((n >= draw).all() and (z <= n[:, None]).all(), "Fixed-depth support")
    return 1 - hypergeom.pmf(0, n[:, None], z, draw)


def prevalence(c, base, modes, clean, multi, profile):
    y, n = modes["Q20"]
    mask = c.region.to_numpy() & base
    y, n = y[mask], n[mask]
    minimum = L["sampling_depth"]
    rows = []
    for key, q in [("base", np.ones(len(n), bool)), ("clean", clean), ("multi", multi)]:
        use = q & (n >= minimum)
        prob = detection(y[use], n[use], minimum)
        values = {
            "subset": key,
            "marker": list(FEATURES),
            "total": int(q.sum()),
            "supported": int(use.sum()),
            "draw": minimum,
            "detected_pct": 100 * (y[use] > 0).mean(0),
            "fixed_pct": 100 * prob.mean(0),
        }
        included = q & (profile > 0)
        p, ix = np.unique(profile[included], return_inverse=True)
        agg = np.zeros((len(p), len(FEATURES) + 1), dtype=np.int64)
        np.add.at(agg, ix.ravel(), np.column_stack([n[included], y[included]]))
        values.update(
            {
                "profiles": len(p),
                "members": int(included.sum()),
                "profile_pct": 100 * (agg[:, 1:] > 0).mean(0),
                "profile_per10k": (1e4 * agg[:, 1:] / agg[:, :1]).mean(0),
            }
        )
        rows.append(pd.DataFrame(values))
    return pd.concat(rows, ignore_index=True)


def coexpression(y, depth, clean):
    idx = list(FEATURES)
    data = []
    for a, b in [
        ("Aplnr", "Apln"),
        ("Aplnr", "Angpt2"),
        ("Aplnr", "Mki67"),
        ("CXCL", "Cd274"),
        ("Ackr1", "Selp"),
    ]:
        left = y[:, idx.index(a)]
        right = y[:, idx.index(b)]
        for tag, selected in [("base", np.ones(len(depth), bool)), ("clean", clean)]:
            k = L["sampling_depth"]
            use = selected & (depth >= k)
            probs = detection(np.column_stack([left, right, left + right])[use], depth[use], k)
            ox, oy = left[selected], right[selected]
            data.append(
                {
                    "subset": tag,
                    "first": a,
                    "second": b,
                    "cells": int(selected.sum()),
                    "a": int((ox > 0).sum()),
                    "b": int((oy > 0).sum()),
                    "both": int(((ox > 0) & (oy > 0)).sum()),
                    "supported": int(use.sum()),
                    "draw": k,
                    "fixed_a_pct": 100 * probs[:, 0].mean(),
                    "fixed_b_pct": 100 * probs[:, 1].mean(),
                    "fixed_joint_pct": 100 * (probs[:, 0] + probs[:, 1] - probs[:, 2]).mean(),
                }
            )
    return pd.DataFrame(data)


def run(i):
    name = SAMPLES[i]
    x, c, g, z, base, files = source(name)
    files.extend(
        records()
        + [
            Path(__file__),
            HERE / "tables.py",
            CONFIG,
            ROOT / "yummer/alternative.py",
            ROOT / "yummer/molecules.py",
        ]
    )
    d = read(name)
    alt = c.main.to_numpy() & (alternative(z) == "blood")
    main = base & c.region.to_numpy()
    s = d["m"].loc[d["m"].is_base]
    require(np.array_equal(s["index"], np.flatnonzero(main)), "Order")
    clean = s.is_clean.to_numpy()
    multi = s.is_multi.to_numpy()
    prof = pd.read_parquet(OUT / name / "base/profiles.parquet").explode("source_cell_ids")
    labels = (
        prof.set_index("source_cell_ids").local_id.reindex(c.cell_id[main]).fillna(0).to_numpy(dtype=int)
    )
    require(len(labels) == len(s), "Profile assignment")
    modes, digest = molecular(name, c, g, x)
    for tag in ["Q30", "nuclear"]:
        require(
            np.array_equal(modes[tag][0][main], transform(d["native"][tag], design(g, FEATURES))),
            "Native readout disagreement",
        )
    results = {
        "ownership": breakdown(c, z, base, alt, modes),
        "prevalence": prevalence(c, base, modes, clean, multi, labels),
        "coexpression": coexpression(modes["Q20"][0][main], modes["Q20"][1][main], clean),
    }
    ledger = results["ownership"]
    print(
        ledger[
            (ledger.marker == "Aplnr")
            & (ledger["mode"] == "Q20")
            & ((ledger.family == "partition") | ledger.group.isin(["tumor", "guarded_tumor"]))
        ]
        .round(4)
        .to_string(index=False)
    )
    print(results["coexpression"].round(3).to_string(index=False))
    paths = []
    for key, frame in results.items():
        frame.insert(0, "sample", ["S", "R"][i])
        path = WORKDIR / f"{key}_{i}.tsv"
        tsv(frame, path)
        paths.append(path)
    writej(
        WORKDIR / f"origin{i}.json",
        {
            "inputs": signed(files),
            "files": signed(paths),
            "raw": digest,
            "job": os.environ["SLURM_JOB_ID"],
        },
    )


if __name__ == "__main__":
    run(task())
