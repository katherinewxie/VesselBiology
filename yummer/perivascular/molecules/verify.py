"""Check the provenance graph and export aggregate, offline-verifiable study tables."""

import os
from itertools import chain

import numpy as np
import pandas as pd

from arborst.common import atomic, readj, require, sha, writej

from ...core import ROOT, SAMPLES, check, hashes, private
from . import CONTROLS, DEST, HERE, MARKERS, PLAN, TMP, relative
from .analysis import divide, gradient
from .local import LOC, TUMOR, tile_arms

STEPS = ["extract", "measure", "local", "shifts", "followup", "audit", "reference"]
STATS = ["fold", "fold_area", "delta_per10k", "delta_mm2"]


def identical(actual, expected, key):
    require(
        np.allclose(
            np.asarray(actual, dtype=float),
            np.asarray(expected, dtype=float),
            equal_nan=True,
            rtol=1e-9,
            atol=1e-9,
        ),
        f"Numerical replay failed for {key}",
    )


def receipts():
    inputs, private_files, raw, jobs = {}, {}, {}, {}
    records = {}
    for name in [*SAMPLES, "pair"]:
        records[name] = {}
        jobs[name] = {}
        for step in ["screen", "spatial", "reference_pair"] if name == "pair" else STEPS:
            folder = TMP / name
            path = folder / f"{step}.json"
            rec = readj(path)
            require(rec["sample"] == name, "Receipt swap")
            for k in ["code", "inputs", "cache"]:
                check(ROOT, rec[k])
                destination = private_files if k == "cache" else inputs
                destination.update(rec[k])
            check(folder, rec["files"])
            private_files[str(path.relative_to(ROOT))] = sha(path)
            private_files.update(
                {str((folder / k).relative_to(ROOT)): s for k, s in rec["files"].items()}
            )
            jobs[name][step] = rec["job"]
            records[name][step] = rec
        if name != "pair":
            raw[name] = records[name]["extract"]["raw_sha256"]
            require(records[name]["audit"]["checks"]["raw_sha256"] == raw[name], "Raw hash changed")
    scripts = sorted(chain(HERE.glob("*.py"), HERE.glob("*.json"), HERE.glob("*.md")))
    inputs.update(hashes(ROOT, relative(scripts)))
    require(not any(k.startswith("runs/") for k in inputs), "Offline cache dependency")
    return inputs, private_files, raw, jobs, records


def annotate(data):
    role = np.select(
        [data.marker == "tumor12", data.marker.isin(CONTROLS), data.marker.isin(MARKERS)],
        ["composition", "technical", "planned"],
        default="followup",
    )
    return data.assign(role=role)


def collect():
    def load(name, filename):
        return pd.read_csv(TMP / name / (filename + ".tsv"), sep="\t")

    def concat(*keys):
        return pd.concat([load(n, k) for n in SAMPLES for k in keys], ignore_index=True)

    frames = {k: load("pair", k) for k in ["uncertainty", "omissions", "distance_mix", "screen"]}
    frames.update(
        {k: load("pair", k) for k in ["reference", "reference_gradients", "reference_uncertainty"]}
    )
    frames.update({k: concat(k) for k in ["context", "shifts", "support", "exposures"]})
    frames["bands"] = concat("bands", "posthoc_bands")
    grads = concat("gradients", "local", "interior", "posthoc_gradients")
    both = []
    for name in SAMPLES:
        with np.load(TMP / name / "extended.npz") as z:
            val = z["tiles"].sum(0)
            labels = z["labels"]
        both.append(gradient(name, "combined50", np.stack([val[:4].sum(0), val[4]]), labels))
    frames["gradients"] = pd.concat([grads, *both], ignore_index=True)
    for key, df in frames.items():
        if "marker" in df:
            frames[key] = annotate(df)
    return frames


def validate_pairs(name, grad, ctx):
    folder = TMP / name
    with np.load(folder / "extended.npz") as z:
        x, y, labels, tiles = (z[k] for k in ["x", "y", "labels", "tiles"])
    count = 0
    for path, tab in [("pairs.npz", grad), ("context_pairs.npz", ctx)]:
        with np.load(folder / path) as z:
            for key in z.files:
                a, b = z[key].T
                require(len(np.unique(z[key])) == z[key].size, "Pair reuses a tile")
                require(
                    all(
                        (u[a] // LOC["pair_block_um"] == u[b] // LOC["pair_block_um"]).all()
                        for u in (x, y)
                    )
                    and np.hypot(x[a] - x[b], y[a] - y[b]).max() <= LOC["distance_um"],
                    "Pair location",
                )
                val = tile_arms(tiles, key.endswith("_ring"))
                pieces = [val[a, 0], val[b, 1]]
                density = np.stack([v[:, 1] / v[:, 0] for v in pieces])
                tumor = np.stack([v[:, TUMOR] * 1e4 / v[:, 1] for v in pieces])
                require(
                    (density.max(0) / density.min(0) <= LOC["density_ratio"] + 1e-10).all()
                    and (
                        key.startswith("density")
                        or np.max(np.ptp(tumor, axis=0)) <= LOC["tumor_caliper"] + 1e-10
                    ),
                    "Covariate caliper",
                )
                df = tab[(tab["sample"] == name) & (tab.design == key)]
                indices = pd.Index(labels).get_indexer(df.marker)
                require((indices >= 0).all() and len(indices) > 0, "Missing paired endpoint")
                for side, v in zip(["near", "far"], pieces, strict=True):
                    require(
                        v[:, 0].min() >= LOC["min_tile_area_um2"]
                        and v[:, 1].min() >= LOC["min_tile_genic"],
                        "Tile support",
                    )
                    hit = v[:, indices + 2]
                    identical(df[side + "_count"], hit.sum(0), "matched count")
                    identical(df[side + "_per10k"], (hit / v[:, 1, None]).mean(0) * 1e4, "matched rates")
                    identical(df[side + "_mm2"], (hit / v[:, 0, None]).mean(0) * 1e6, "matched area")
                count += len(a)
    return count


def validate(frames, records):
    g = frames["gradients"]
    b = frames["bands"]
    u = pd.concat([frames["uncertainty"], frames["reference_uncertainty"]], ignore_index=True)
    key = ["sample", "design", "marker"]
    require(
        not g.duplicated(key).any()
        and not b.duplicated(key + ["band"]).any()
        and not u.duplicated(key).any(),
        "Duplicate aggregate",
    )
    for norm, denom, k in (("per10k", "genic", 1e4), ("mm2", "area_um2", 1e6)):
        identical(b[norm], b["count"] / b[denom] * k, "band " + norm)
        for df in (g, frames["context"]):
            first, last = df["near_" + norm], df["far_" + norm]
            identical(df["delta_" + norm], first - last, "difference " + norm)
            identical(
                df["fold" if norm == "per10k" else "fold_area"], divide(first, last), "ratio " + norm
            )
        pooled = g[~g.design.str.startswith(("field", "matched", "density"))]
        for side in ("near_", "far_"):
            identical(
                pooled[side + norm], k * pooled[side + "count"] / pooled[side + denom], "pooled " + norm
            )
    require((g["sparse"] == (g[["near_count", "far_count"]].min(1) < 20)).all(), "Low-count flags")
    gt = pd.concat([g, frames["reference_gradients"]], ignore_index=True).set_index(
        key, verify_integrity=True
    )
    for row in frames["reference"].itertuples():
        s, r = [gt.loc[(name, row.method, row.panel)] for name in SAMPLES]
        identical(
            [row.s_near, row.s_outer, row.r_near, row.r_outer, row.delta],
            [s.near_per10k, s.far_per10k, r.near_per10k, r.far_per10k, r.delta_per10k - s.delta_per10k],
            "reference panel",
        )
        require(
            row.n == len(set(row.genes.split())) and row.positive + row.negative <= row.n,
            "Invalid reference gene count",
        )
    for side, band in [("near_", "0-25"), ("far_", ">50-100")]:
        rows = b[(b.design == "primary") & (b.band == band)].set_index(key)
        for k in ("area_um2", "genic", "count", "per10k", "mm2"):
            identical(rows[k], gt.loc[rows.index, side + k], "band replay " + side + k)
    for metric in STATS:
        actual = u.loc[u["sample"] != "R_over_S"].set_index(key)
        identical(actual[metric], gt.loc[actual.index, metric], "spatial point " + metric)
        estimates = u.set_index(key)[metric]
        a, r = (estimates.loc[n] for n in SAMPLES)
        expected = divide(r, a) if metric.startswith("fold") else r - a
        identical(estimates.loc["R_over_S"], expected, metric + " pair")
        require(
            ((u[metric + "_finite"] <= u.draws) & (u[metric + "_finite"] > 0)).all()
            and (u[metric + "_lo"] <= u[metric + "_hi"]).all(),
            "Invalid spatial interval",
        )
    summary = {}
    for name in SAMPLES:
        q = records[name]
        rows = b.loc[(b["sample"] == name) & (b.design == "primary") & (b.marker == "division")]
        require(
            rows.area_um2.sum() == q["audit"]["checks"]["tumor_um2"]
            and rows.genic.sum() == q["audit"]["checks"]["verified_genic"]
            and q["measure"]["main_Q20"] == q["audit"]["checks"]["verified_genic"],
            "Band mass",
        )
        summary[name] = {
            "raw_checks": q["audit"]["checks"],
            "pairs_with_repeats_across_checks": validate_pairs(name, g, frames["context"]),
            "area_checks": q["measure"]["area_check"],
            "translation_sites": q["shifts"]["positions"],
            "bands": rows[["band", "area_um2", "genic"]].to_dict("records"),
        }
    screen = frames["screen"]
    require(
        len(screen) == 5006
        and not (screen.excluded & screen.eligible).any()
        and screen.loc[screen.excluded, "primary"].isna().all(),
        "Panel log",
    )
    return summary


def main():
    dest = private(DEST)
    inputs, cache, raw, jobs, records = receipts()
    frames = collect()
    checks = validate(frames, records)
    panel = records["pair"]["screen"]
    extra = records[SAMPLES[0]]["followup"]
    summary = {
        "study": PLAN["study"],
        "scope": PLAN["scope"],
        "checks": checks,
        "panels": MARKERS,
        "controls": CONTROLS,
        "screen": {k: panel[k] for k in ["eligible", "excluded", "consistent", "measured"]},
        "posthoc_top": extra["top"],
        "posthoc_genes": extra["extra"],
        "reference_panels": records["pair"]["reference_pair"]["panels"],
        "rows": {k: len(v) for k, v in frames.items()},
    }
    for key, df in frames.items():
        path = dest / (key + ".tsv")
        atomic(path, df.to_csv(sep="\t", index=False, float_format="%.12g", lineterminator="\n"))
        replay = pd.read_csv(path, sep="\t")
        pd.testing.assert_frame_equal(
            df, replay, check_dtype=False, check_exact=False, atol=1e-10, rtol=1e-10
        )
    writej(dest / "summary.json", summary)
    files = hashes(ROOT, relative([dest / (k + ".tsv") for k in frames] + [dest / "summary.json"]))
    require(all(not (ROOT / k).stat().st_mode & 0o077 for k in files), "Public aggregate")
    writej(
        dest / "verification.json",
        {
            "study": PLAN["study"],
            "status": "verified",
            "job": os.environ["SLURM_JOB_ID"],
            "jobs": jobs,
            "files": files,
            "inputs": inputs,
            "cache": cache,
            "raw": raw,
            "summary_sha256": sha(dest / "summary.json"),
            "checks": checks,
        },
    )
    print(
        "Verified",
        summary["rows"],
        "sources",
        len(inputs),
        "private inputs",
        len(cache),
        "receipt",
        sha(dest / "verification.json"),
    )


if __name__ == "__main__":
    main()
