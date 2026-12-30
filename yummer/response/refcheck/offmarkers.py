"""Recover six public-only transcripts from the registered full scRNA count files."""

import gzip

import numpy as np
import pandas as pd
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from arborst.common import readj, require, sha, tsv, writej

from ...core import private, task
from ...tumor.matrices import PUBLIC, REF
from .sources import HERE, WORK, off_panel, public_counts

PLAN = readj(HERE / "myeloid_plan.json")


def extract(s):
    q = public_counts(s)
    out = private(WORK / s)
    require(not set(PLAN["base"]) & set(q["panel"]), "Anchors available on section panel")
    (feat,) = [REF / k for k in q["source"] if "features" in k]
    (file,) = [REF / k for k in q["source"] if "matrix" in k]
    genes = pd.Index(pd.read_csv(feat, sep="\t", header=None)[1])
    keep = ~genes.duplicated(keep=False)
    idx = genes[keep].get_indexer(PLAN["base"])
    require((idx >= 0).all(), "Public anchor missing")
    with threadpool_limits(limits=2), gzip.open(file, "rb") as handle:
        x = mmread(handle, spmatrix=True).tocsr()[np.flatnonzero(keep)[idx]].T.toarray()
    table = pd.DataFrame(x, columns=PLAN["base"])
    previous = off_panel(s)
    for key in ["C1qa", "C1qb", "C1qc"]:
        require(np.array_equal(previous[key], table[key]), "Public cell alignment changed")
    tsv(table, out / "offmarkers.tsv")
    writej(
        out / "offmarkers.json",
        {
            "source": q["source"],
            "code": sha(HERE / "offmarkers.py"),
            "plan": sha(HERE / "myeloid_plan.json"),
            "prior": sha(out / "anchors.json"),
            "data": sha(out / "offmarkers.tsv"),
        },
    )
    print(s, table.sum().to_dict())


def read(s):
    f = WORK / s
    r = readj(f / "offmarkers.json")
    require(
        r["code"] == sha(HERE / "offmarkers.py")
        and r["plan"] == sha(HERE / "myeloid_plan.json")
        and r["prior"] == sha(f / "anchors.json")
        and r["data"] == sha(f / "offmarkers.tsv"),
        "Rerun subtype extraction",
    )
    return pd.read_csv(f / "offmarkers.tsv", sep="\t")


if __name__ == "__main__":
    extract(PUBLIC[task()])
