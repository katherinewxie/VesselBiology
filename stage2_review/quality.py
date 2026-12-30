"""Check public panel definitions, tissue coverage and background counts."""

import argparse
import os
from collections import Counter
from pathlib import Path

import h5py
import pandas as pd
from scipy import sparse

from arborst.common import digest, now, readj, require, sha, writej

from . import atlas, groups, lock, measure, regions, summary
from . import sources as src

DIR = src.CACHE / "quality"


def external(index):
    os.umask(0o077)
    manifest = readj(src.STORE / "external.json")
    b = src.STORE / "GSE312932" / f"SSc{index + 1}"
    p = regions.checked(b / "cell_feature_matrix.h5", manifest)
    with h5py.File(p, "r") as h:
        f = h["matrix/features"]
        m = h["matrix"]
        names = pd.Index(f["name"].asstr()[:])
        tt = f["feature_type"].asstr()[:]
        pool = sparse.csr_matrix(
            (m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:][::-1])
        )
    keep = tt == "Gene Expression"
    genes = names[keep]
    counts = pool[:, keep].sum(0).A1
    require(genes.is_unique and atlas.genes().isin(genes).all(), "External features")
    out = {
        "cells": pool.shape[0],
        "types": dict(Counter(tt)),
        "feature_count": len(names),
        "genes": digest(sorted(genes)),
        "gene_count": len(genes),
        "counts": int(counts.sum()),
        "detected": int((counts > 0).sum()),
        "events": {g: int(counts[genes.get_loc(g)]) for g in groups.INDIVIDUAL},
        "job": os.getenv("SLURM_ARRAY_JOB_ID"),
    }
    writej(DIR / f"{index}.json", out)
    print(index, out["feature_count"], out["gene_count"], out["events"]["LEPR"])


def check_regions(rows):
    info = []
    hashes = readj(atlas.DATA / "files.json")
    for r in rows:
        d = regions.DATA / str(r["sid"])
        v = readj(d / "stats.json")
        require(
            v["n"] == r["cells"]
            and v["source"] == r["cohort"]
            and v["counts_input"] == hashes[str(r["sid"])][1]
            and v["annotation_input"] == hashes[str(r["sid"])][0]
            and v["cells_digest"] == sha(d / "cells.parquet")
            and v["code"] == sha(Path(regions.__file__)),
            "Cell check failed",
        )
        info.append(v)
    out = {
        k: sum(r[k] for r in info)
        for k in ("n", "n_bec", "n_t", "ties", "missing", "genecount", "extra", "mismatches")
    }
    out["max_error_um"] = max(r["max_error_um"] for r in info)
    require(
        not out["mismatches"]
        and not out["missing"]
        and out["genecount"] == readj(atlas.SUMMARY)["counts"],
        "Unverified matrix",
    )
    return out


def roster(rows):
    out = {}
    for cohort in ["primary", "eligible", "replicate", "validation", "serial", "all"]:
        x = [r for r in rows if r["cohort"] == cohort or r["reason"] == cohort or cohort == "all"]
        out[cohort] = {
            "samples": len(x),
            "cells": sum(r["cells"] for r in x),
            "mislabeled_panel": sum(r["panel_mismatch"] for r in x),
            **{k: len({r[k] for r in x}) for k in ("donor", "slide", "bundle")},
        }
    out["selection"] = dict(Counter(r["reason"] for r in rows))
    require(out["all"]["donor"] == out["primary"]["donor"] == 19, "Donor reuse changed")
    return out


def slides():
    """Drop each physical slide in turn without treating slides as replicates."""
    a = measure.load_outputs("source")
    v = measure.load_outputs("group")
    out = {}
    for k, (target, tag, f) in measure.PRIMARY.items():
        source = target == "allocation"
        x = a if source else v[v.target == target]
        x = x[(x.tag == tag) & (x.feature == f) & (x.reason == "eligible")]
        vals = [summary.effect(x[x.slide != sl], source)[0] for sl in sorted(set(x.slide))]
        out[k] = {
            "slides": len(vals),
            "min": min(r["mean"] for r in vals),
            "max": max(r["mean"] for r in vals),
            "min_remaining": min(r["n"] for r in vals),
        }
    return out


def collect():
    lock.freeze(check=True)
    rows = atlas.rows()
    parts = [readj(DIR / f"{i}.json") for i in range(10)]
    require(
        len({x["genes"] for x in parts}) == 1 and all(x["types"] == parts[0]["types"] for x in parts),
        "Changed panel",
    )
    geo = {k: parts[0][k] for k in ("types", "feature_count", "genes", "gene_count")}
    geo.update({k: sum(r[k] for r in parts) for k in ("cells", "counts")})
    geo["events"] = {g: sum(r["events"][g] for r in parts) for g in groups.INDIVIDUAL}
    geo["detected_samples"] = {g: sum(r["events"][g] > 0 for r in parts) for g in groups.INDIVIDUAL}
    require(
        geo["cells"] == readj(src.OUT / "external.json")["cells"], "Mismatch in external sample size"
    )
    result = {
        "regions": check_regions(rows),
        "cohorts": roster(rows),
        "GEO": geo,
        "slide_omissions": slides(),
        "clinical_estimate": False,
    }
    print(result["regions"], geo, result["slide_omissions"])
    writej(src.OUT / "quality.json", result)
    writej(
        src.LOG / "quality.json",
        {
            "date": now(),
            "collection": os.getenv("SLURM_JOB_ID"),
            "jobs": sorted({r["job"] for r in parts}),
            "data": sha(src.OUT / "quality.json"),
            "external": sha(src.STORE / "external.json"),
            "regional": sha(src.STORE / "regions.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    if p.parse_args().collect:
        collect()
    else:
        external(int(os.environ["SLURM_ARRAY_TASK_ID"]))
