"""Independently read back the mixed-stain rings, displays and cell counts before release."""

import base64
import io
import os

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from arborst.common import readj, require, sha, writej

from ..core import CACHE, OUT, ROOT, SAMPLES
from ..response.base import check, sign
from .base import BANDS, HERE, RESULTS, WORK, setup
from .focus import LABELS, P
from .verify import merge


def signatures():
    inputs, files, cache, jobs = {}, {}, {}, {}
    merge(inputs, sign([HERE / "stain_verify.py", HERE / "verify.py"]))
    for n in SAMPLES:
        for marker in LABELS:
            p = WORK / n / ("focus_" + marker + ".json")
            t = readj(p)
            require(
                t["label"] == marker
                and t["sample"] == n
                and t["status"] == "verified"
                and t["study"] == P["study"],
                "Focus identity",
            )
            merge(cache, t["cache"], sign([p]))
            merge(inputs, t["inputs"])
            jobs[n + "/" + marker] = t["job"]
    for n, d in [("stains", s) for s in SAMPLES] + [("tissue", ""), ("optical", "")]:
        path = RESULTS / d / (n + ".json")
        t = readj(path)
        require(
            t["stage"] == n and t["status"] == "verified" and (t["sample"] or "") == d, "Image stage"
        )
        merge(files, t["files"], sign([path]))
        merge(inputs, t["inputs"])
        merge(cache, t["cache"])
        jobs[(d + "/" if d else "") + n] = t["job"]
    for key in set(files) & set(inputs):
        del inputs[key]
    combined = {}
    merge(combined, files, inputs, cache)
    check(combined)
    previous = readj(RESULTS / "verification.json")
    merge(combined, previous["files"], previous["inputs"], readj(WORK / "audit.json")["cache"])
    require(all(not (ROOT / p).stat().st_mode & 0o077 for p in files), "Private image outputs")
    return files, inputs, cache, jobs


def picture(s):
    with Image.open(io.BytesIO(base64.b64decode(s, validate=True))) as img:
        require(img.size == (144, 144) and img.mode == "L" and img.format == "PNG", "Unexpected preview")
        return np.asarray(img)


def by_channel(name, record, views):
    # Regenerate all grayscale examples from their native measurements.
    work = WORK / name
    anchors = pd.read_csv(work / "optical_anchors.tsv", sep="\t")
    require(len(views) == len(anchors) == 6, "Review fields")
    areas = []
    for t, ex in zip(anchors.itertuples(), views, strict=True):
        y, x = int(t.anchor_y_um), int(t.anchor_x_um)
        areas.append(np.s_[y - 72 : y + 72, x - 72 : x + 72])
        require(
            ex["area"] == t.area_um2 and ex["sources"] == t.n_cells and ex["mural"] == bool(t.mural),
            "Field labels",
        )
    for ch in LABELS:
        p = work / f"focus_{ch}.npz"
        stats = record["stats"][ch]
        require(
            stats["source"] == readj(p.with_suffix(".json"))["image_sha256"]
            and stats["native_checks"] == 6144,
            "Focus pixel check",
        )
        with np.load(p) as z:
            a = z["native"]
        for ex, crop in zip(views, areas, strict=True):
            # Match the double-precision numpy quantiles used to generate the display.
            low, high = np.asarray([stats["p01"], stats["p998"]], dtype="f8")
            im = np.rint(np.sqrt(np.clip((a[crop] - low) / (high - low), 0.0, 1.0)) * 255).astype("u1")
            require(
                np.array_equal(im, picture(ex["channels"][ch])), f"Display pixels {name} {ch} {crop}"
            )
    return anchors, areas


def verify_stain(name, side, summary):
    work = WORK / name
    img = readj(RESULTS / name / "stain_views.json")
    views = img["views"]
    anchors, crops = by_channel(name, img, views)
    pixels = readj(RESULTS / name / "stains.json")["support"]
    f = pd.read_parquet(work / "optical.parquet").set_index("local_id", verify_integrity=True)
    with np.load(OUT / name / "base/maps.npz") as z:
        walls = z["ids"]
    with np.load(OUT / "tumor" / name / "regions.npz") as z:
        region = z["main"]
    with np.load(CACHE / name / "support.npz") as z:
        tissue = z["main"]
    y, x = np.where(tissue)
    keep = region[y // 25, x // 25]
    y, x = y[keep], x[keep]
    region = np.zeros_like(walls, bool)
    region[y, x] = True
    require(len(y) == pixels, "Coverage mask")
    # Test direct squared distances and independent percentile calculation.
    nearest = ndi.distance_transform_edt(walls == 0, return_distances=False, return_indices=True)
    owner = walls[tuple(nearest)]
    yy, xx = np.indices(walls.shape, dtype="i4")
    square = (nearest[0] - yy) ** 2 + (nearest[1] - xx) ** 2
    del nearest, yy, xx
    inner = region & (square > 4) & (square <= 100)
    outer = region & (square > 225) & (square <= 625)
    for t, crop, ex in zip(anchors.itertuples(), crops, views, strict=True):
        overlay = picture(ex["layer"])
        a = owner[crop] == t.local_id
        require(
            np.array_equal(overlay == 3, a & (walls[crop] > 0) & region[crop])
            and np.array_equal(overlay == 4, a & inner[crop])
            and np.array_equal(overlay == 5, a & outer[crop])
            and np.array_equal((overlay == 2) | (overlay == 3), walls[crop] > 0),
            "Displayed mask",
        )
        for ch in LABELS:
            require(
                np.allclose(ex[ch], f.loc[t.local_id, [ch + "_inner", ch + "_outer"]].to_numpy(float)),
                "Field intensity",
            )
    with np.load(work / "focus_mixed.npz") as z:
        mixed = z["native"]
    vals, counts = np.unique(mixed[region], return_counts=True)
    mid = (np.cumsum(counts) - counts / 2) * 100 / pixels
    values = []
    for use, col in [(inner, "inner"), (outer, "outer")]:
        valid = owner[use]
        agg = np.bincount(valid, minlength=len(f) + 1)[1:]
        value = np.bincount(valid, weights=mid[np.searchsorted(vals, mixed[use])], minlength=len(f) + 1)[
            1:
        ]
        ind = f.eligible.to_numpy()
        values.append(value[ind] / agg[ind])
        require(
            np.array_equal(agg, f[col + "_area"])
            and np.allclose(values[-1], f.loc[ind, "mixed_" + col], rtol=1e-7),
            "Annulus markers",
        )
    estimate = values[0] - values[1]
    require(np.allclose(estimate, f.loc[f.eligible, "mixed_rank"], atol=1e-6), "Mixed interior ranks")
    main = summary[
        (summary.section == side) & (summary.rule == "all") & (summary.score == "mixed_rank")
    ].iloc[0]
    require(
        len(estimate) == main.profiles and np.isclose(estimate.mean(), main["mean"], atol=1e-6),
        "Profile weighted measurement",
    )
    return {
        "views": len(views),
        "profiles": len(estimate),
        "mural": int(main.mural),
        "pixels": len(y),
        "native_checks": sum(img["stats"][ch]["native_checks"] for ch in LABELS),
        "mixed_rank": float(main["mean"]),
    }


def audit_density(t, name, side):
    # Cross the field ledger with the separately counted section tables.
    a = pd.read_csv(RESULTS / name / "bands.tsv", sep="\t")
    z = a[
        (a["case"] == "base") & (a["group"] == "tumor") & (a["marker"] == "division") & (a.unit == "pct")
    ].set_index("band")
    for b in ["all", *BANDS]:
        sub = z if b == "all" else z.loc[[b]]
        n, y, area = sub.z.sum(), sub.y.sum(), sub.area_um2.sum()
        for tag, level in [
            ("population", n * 1e6 / area),
            ("dividing", y * 1e6 / area),
            ("fraction", 100 * y / n),
        ]:
            hits = t[(t.side == side) & (t.band == b) & (t.metric == tag)]
            require(len(hits) == 4 and np.allclose(hits.estimate, level), "Areal rate")
    return {"area": int(z.area_um2.sum()), "calls": int(z.y.sum()), "tumor_like": int(z.z.sum())}


def main():
    setup()
    files, inputs, cache, jobs = signatures()
    density = pd.read_csv(RESULTS / "density.tsv", sep="\t")
    opt = pd.read_csv(RESULTS / "optical.tsv", sep="\t")
    changes = pd.read_csv(RESULTS / "optical_changes.tsv", sep="\t").set_index(
        ["rule", "score"], verify_integrity=True
    )
    joined = opt.pivot(index=["rule", "score"], columns="section", values="mean").loc[changes.index]
    require(np.allclose(changes.estimate, joined.R - joined.S), "Optical direction")
    pairs = pd.read_csv(RESULTS / "optical_pairs.tsv", sep="\t")
    require(
        np.allclose(pairs.delta, pairs.with_marker - pairs.without) and (pairs.pairs > 0).all(),
        "Optical pair means",
    )
    mat = density.query("side=='R-S' and band!='gradient'").pivot(
        index=["offset", "width", "band"], columns="metric", values="estimate"
    )
    require(
        np.allclose(mat.dividing, mat.net) and np.allclose(mat.packing + mat.positivity, mat.net),
        "Areal decomposition",
    )
    checks = {}
    for name, side in zip(SAMPLES, ["S", "R"], strict=True):
        count = audit_density(density, name, side)
        stats = verify_stain(name, side, opt)
        require(count["area"] == stats["pixels"], "Optical and division area support")
        checks[side] = {**count, **stats}
        print(side, checks[side], flush=True)
    audit = WORK / "stain_audit.json"
    writej(audit, {"status": "verified", "cache": cache})
    dest = RESULTS / "stain_verification.json"
    writej(
        dest,
        {
            "study": P["study"],
            "status": "verified",
            "checks": checks,
            "job": os.getenv("SLURM_JOB_ID"),
            "files": files,
            "inputs": inputs,
            "jobs": jobs,
            "restricted_audit_sha256": sha(audit),
        },
    )
    print(sha(dest), len(files), len(inputs), len(cache), len(jobs))


if __name__ == "__main__":
    main()
