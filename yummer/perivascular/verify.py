"""Lock the blood-neighborhood study using numeric checks and all component digests."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv, writej

from ..core import ROOT, SAMPLES
from ..response.base import check, sign
from .base import BANDS, HERE, PLAN, RESULTS, WORK, setup

PER_SIDE = (
    "geometry",
    "measure",
    "local",
    "expression",
    "junction",
    "thin",
    "state",
    "contacts",
    "conditional",
    "boundary",
    "chemokine",
    "context",
    "atlas",
    "replay",
)
ACROSS = ("contrast", "expression", "balance", "size", "context", "selection")
COMPANIONS = {
    "endothelium": "yummer-perivascular-ec-1",
    "mural": "yummer-perivascular-mural-v1",
    "mural/coexist": "mural_coexist",
    "molecules": "yummer-raw-wall-gradients-1",
}
SOURCES = {
    "ec": "endothelium/verification.json",
    "mural": "mural/verification.json",
    "raw": "molecules/verification.json",
}


def merge(target, *sources):
    for source in sources:
        for key, v in source.items():
            require(
                isinstance(v, str) and len(v) == 64 and target.setdefault(key, v) == v,
                f"Inconsistent hashes {key}",
            )


def records():
    inputs, files, cache, jobs = {}, {}, {}, {}
    sources = [(RESULTS / n / (k + ".json"), n, k) for n in SAMPLES for k in PER_SIDE]
    sources.extend((RESULTS / (k + ".json"), None, k) for k in ACROSS)
    for p, n, stage in sources:
        r = readj(p)
        require(
            r["sample"] == n
            and r["stage"] == stage
            and r["study"] == PLAN["study"]
            and r["status"] == "verified",
            "Incomplete evidence",
        )
        jobs[str(p.relative_to(RESULTS))] = r["job"]
        merge(inputs, r["inputs"])
        merge(files, sign([p]), r["files"])
        merge(cache, r["cache"])
    for n in [*(f"GSM95241{z}" for z in range(30, 38)), "S", "R"]:
        f = readj(RESULTS / "public" / (n + ".json"))
        require(f["status"] == "verified" and len(set(f["common"])) == 274, "Public comparison")
        merge(inputs, f["inputs"])
        merge(cache, f["cache"])
        jobs["public/" + n] = f["job"]
    for module, name in COMPANIONS.items():
        key = module + "/verification.json"
        f = RESULTS / key
        r = readj(f)
        require(r["status"] == "verified" and r["study"] == name, "Incomplete " + module)
        jobs[key] = r["job"]
        merge(files, sign([f]), r["files"])
        merge(inputs, r["inputs"])
        merge(cache, r.get("cache", {}))
        if module.startswith("mural"):
            src = WORK / module / ("audit.json" if module == "mural" else "inputs.json")
            require(sha(src) == r["restricted_audit_sha256"], "Restricted profile records")
            merge(cache, sign([src]), readj(src)["sources"] if module == "mural" else readj(src))
    merge(inputs, sign([Path(__file__).resolve(), HERE / "__init__.py"]))
    combined = {}
    merge(combined, inputs, files, cache)
    check(combined)
    for key in list(inputs):
        if key in files:
            del inputs[key]
    require(
        all(
            x.startswith(("results/yummer/", "yummer/"))
            or x in ("src/arborst/common.py", "scripts/env.sh")
            for x in [*inputs, *files]
        ),
        "Restricted dependency",
    )
    require(all(not (ROOT / x).stat().st_mode & 0o077 for x in files), "File permissions")
    return inputs, files, cache, jobs


def table(p):
    return pd.read_csv(RESULTS / p, sep="\t")


def screen():
    raw = table("molecules/screen.tsv").set_index("gene", verify_integrity=True)
    public = table("screen.tsv")
    keys = ["s_near", "s_outer", "r_near", "r_outer"]
    genes = pd.DataFrame(index=raw.index.sort_values())
    summary = {}
    for label in ("all", "tumor", "myeloid", "positions"):
        if label != "positions":
            sel = public[public.group == label].set_index("gene", verify_integrity=True)
            frames = [sel[k + "_count"] for k in keys]
            depth = [sel[k + "_depth"].unique().item() for k in keys]
        else:
            frames = [raw[k] for k in ("S_near", "S_far", "R_near", "R_far")]
            g = (
                table("molecules/gradients.tsv")
                .query("marker=='division' and design=='primary'")
                .set_index("sample")
            )
            depth = [g.loc[n, kind + "_genic"] for n in SAMPLES for kind in ("near", "far")]
        for k, values, expected in zip(keys, frames, depth, strict=True):
            require(
                int(values.sum()) == expected
                and len(values) == len(genes) == 5006
                and genes.index.isin(values.index).all()
                and values.min() >= 0,
                "Panel sum",
            )
            genes[label + "_" + k] = values.astype("i8")
        summary[label] = [int(v) for v in depth]
    f = RESULTS / "distance_genes.tsv"
    tsv(genes.reset_index(), f)
    return f, summary


def integrity():
    df = table("contrasts.tsv")
    require(len(df) == 128 and not df.duplicated(["group", "marker", "unit"]).any(), "Radial table")
    units = {"density": 1e6, "fraction": 100, "pct": 100, "RNA": 1e4}
    den = []
    for i, (name, prefix) in enumerate(zip(SAMPLES, ["s_", "r_"], strict=True)):
        band = (
            table(name + "/bands.tsv")
            .query("case=='base'")
            .set_index(["group", "marker", "unit", "band"], verify_integrity=True)
        )
        for row in df.itertuples(index=False):
            for k in BANDS:
                ref = band.loc[row.group, row.marker, row.unit, k]
                require(
                    getattr(row, prefix + k + "_num") == ref.y
                    and getattr(row, prefix + k + "_den") == ref.z
                    and np.isclose(getattr(row, prefix + k), ref.value, atol=1e-10),
                    "Table mismatch",
                )
        y = df[[prefix + k + "_num" for k in BANDS]].to_numpy()
        z = df[[prefix + k + "_den" for k in BANDS]].to_numpy()
        den.append(z / z.sum(1)[:, None])
        require(
            np.allclose(
                units_multiplier := df.unit.map(units) * y.sum(1) / z.sum(1), df[prefix + "total"]
            )
            and np.isfinite(units_multiplier).all(),
            "Total",
        )
        require(
            np.allclose(df[prefix + "near"] - df[prefix + "outer"], df[prefix + "gradient"]),
            "Near minus outer",
        )
        counts = readj(RESULTS / name / "recount.json")
        geom = readj(RESULTS / name / "geometry.json")
        require(
            counts["cells"] == geom["cells"]
            and sum(counts["area"]) == geom["tumor"]
            and counts["gene_counts"] == 30036,
            "Replay output",
        )
        tiles = table(name + "/tiles.tsv")
        require(
            tiles.segment.sum() == counts["included"] and len(tiles) == tiles.field.nunique(), "Map keys"
        )
        exposure = table(name + "/profile_summary.tsv").query("size=='multi' and marker=='all'").iloc[0]
        require(
            exposure.profiles == tiles.multi.sum() and exposure.mural_present == tiles.mural.sum(),
            "Profile check",
        )
        ec = readj(RESULTS / SOURCES["ec"])["native"][name]
        require(
            ec["cells.zarr.zip"] == readj(RESULTS / name / "contacts.json")["native"]["segmentation"]
            and ec["transcripts.parquet"] == readj(RESULTS / SOURCES["raw"])["raw"][name],
            "Native data changed",
        )
        thin = table(name + "/thin.tsv")
        thinrec = readj(RESULTS / name / "thin.json")
        require(
            len(thin) == 102 and (thin.loc[thin.rep >= 0, "profiles"] == sum(thinrec["target"])).all(),
            "Profile counts",
        )
    gradients = df.r_gradient - df.s_gradient
    levels = sum(den) * 0.5
    diff = df[["r_" + k for k in BANDS]].to_numpy() - df[["s_" + k for k in BANDS]].to_numpy()
    require(
        np.allclose(df.gradient_change, gradients)
        and np.allclose(df.standard, (levels * diff).sum(1))
        and np.allclose(df.standard + df.distance_mix, df.r_total - df.s_total),
        "Decomposition",
    )
    local = table("local.tsv")
    require(
        np.allclose(local.r_delta - local.s_delta, local.change)
        and len(local.query("group=='tumor' and unit=='pct' and marker=='division'")) == 33,
        "Local table",
    )
    return {"contrasts": len(df), "local": len(local), "genes": 5006}


def main():
    setup()
    inputs, files, cache, jobs = records()
    audit = WORK / "audit.json"
    writej(audit, {"status": "verified", "cache": cache})
    report = integrity()
    path, depth = screen()
    merge(files, sign([path]))
    require(not path.stat().st_mode & 0o077, "Aggregate visibility")
    report["depth"] = depth
    f = RESULTS / "verification.json"
    writej(
        f,
        {
            "study": PLAN["study"],
            "status": "verified",
            "job": os.getenv("SLURM_JOB_ID"),
            "jobs": jobs,
            "files": files,
            "inputs": inputs,
            "restricted_audit_sha256": sha(audit),
            "checks": report,
        },
    )
    print(sha(f), len(files), len(inputs), len(cache), report)


if __name__ == "__main__":
    main()
