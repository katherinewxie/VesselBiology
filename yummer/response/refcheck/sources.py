"""Read the signed tumor release and collect unmeasured public-cell lineage transcripts."""

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from arborst.common import readj, require, sha, tsv, writej

from ...core import CACHE, OUT, check, private, task
from ...tumor.matrices import MAIN, PUBLIC, REF, M, O, T, load

HERE = Path(__file__).parent
WORK = CACHE / "response/refcheck"
SAVE = OUT / "response/refcheck"
QC = T / "clusters/reference"
HOST = {
    "T": "Trac Trbc1 Trbc2",
    "myeloid": "Lyz2 Tyrobp C1qa C1qb C1qc Fcer1g Lst1",
    "other": "Nkg7 Klra8 Ncr1 Cd79a Cd79b Pmel Mlana Rgs5 Krt14 Krt5 Acta2",
}


def signed_inputs():
    v = readj(O / "verification.json")
    require(v["status"] == "verified", "Need verified prior YUMMER territory results")
    check(O, {key: v["inputs"][key] for key in ["boundary.json", "reference.json", "localization.tsv"]})
    check(O, {key: v["local"][key] for key in [f"{s}/regions.npz" for s in MAIN]})
    r = readj(O / "reference.json")
    for name in [*PUBLIC, *MAIN]:
        require(r["inputs"][name] == sha(M / name / "receipt.json"), "Matrix receipt changed")
    return r


def public_counts(sample):
    info = signed_inputs()
    q = readj(M / sample / "receipt.json")
    check(REF, q["source"])
    for file, h in q["source"].items():
        require(
            any(h == v for z in info["sources"] for url, v in z.items() if Path(url).name == file),
            "GEO raw data changed",
        )
    return q


def extract(sample):
    out = private(WORK / sample)
    q = public_counts(sample)

    def path(word):
        (filename,) = [file for file in q["source"] if word in file]
        return REF / filename

    genes = pd.Index(pd.read_csv(path("features"), header=None, sep="\t")[1])
    with threadpool_limits(limits=2), gzip.open(path("matrix"), "rb") as handle:
        raw = mmread(handle, spmatrix=True).T.tocsr()
    x, meta, g, _ = load(sample)
    require(
        raw.shape == (x.shape[0], len(genes))
        and np.array_equal(np.asarray(raw.sum(1)).ravel(), meta.counts),
        "GEO cell order or depth changed",
    )
    unique = ~genes.duplicated(keep=False)
    ix = g.get_indexer(genes)
    tested = unique & (ix >= 0)
    require((raw[:, tested] != x[:, ix[tested]]).nnz == 0, "Misaligned shared genes")
    off = [gene for group in HOST.values() for gene in group.split()]
    require(not (set(off[:10]) & set(g)), "Public T or myeloid anchors overlap measured panel")
    ids = pd.Index(genes[unique]).get_indexer(off)
    require(min(ids) >= 0, "Missing public-only anchor")
    anchors = pd.DataFrame(raw[:, np.nonzero(unique)[0][ids]].toarray(), columns=off)
    tsv(anchors, out / "anchors.tsv")
    writej(
        out / "anchors.json",
        {
            "sample": sample,
            "source": q["source"],
            "matrix": sha(M / sample / "receipt.json"),
            "code": sha(Path(__file__)),
            "values": sha(out / "anchors.tsv"),
            "rows": len(anchors),
        },
    )
    print(sample, len(anchors), "public cells", anchors.sum().to_dict())


def off_panel(sample):
    src = WORK / sample
    q = readj(src / "anchors.json")
    require(
        q["sample"] == sample
        and q["matrix"] == sha(M / sample / "receipt.json")
        and q["values"] == sha(src / "anchors.tsv")
        and q["code"] == sha(Path(__file__)),
        "Regenerate public lineage counts",
    )
    return pd.read_csv(src / "anchors.tsv", sep="\t")


if __name__ == "__main__":
    extract(PUBLIC[task()])
