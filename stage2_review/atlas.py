"""Build one private atlas extract per sample × region. No clinical information is needed."""

import os
from collections import Counter

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from arborst import crosswalk
from arborst.common import now, readj, require, sha, writej
from rna_review import fit
from rna_review.sources import ATLAS, SHA256
from visual_review.extract import Frozen

from . import lock
from .sources import CACHE, LOG

DATA = CACHE / "atlas"
SUMMARY = LOG / "atlas.json"
EXTEND = {
    "LC": "LC",
    "Plasma cell": "Plasma",
    "Bcell": "B",
    "NK": "NK",
    "F2/3: Perivascular": "F2/3",
    "Adipocyte": "Adipocyte",
    "Merkel cell": "Other",
    "Neutrophil": "Other",
}


def label(name):
    if name.startswith("ILC"):
        return "ILC"
    if name.startswith("KC") and ("HF" in name or "Seb" in name):
        return "KC_adnexal"
    group = fit.broad(name)
    return EXTEND.get(name, "Other") if group == "excluded" else group


def rows():
    selected = readj(lock.ROSTER)
    from arborst.common import digest

    require(readj(lock.RECORD)["selection"] == digest(selected), "Selection changed")
    return selected


def folder(sid):
    return DATA / f"{int(sid):03d}"


def load(sid):
    p = folder(sid)
    c = pd.read_parquet(p / "annotations.parquet")
    x = sparse.load_npz(p / "counts.npz")
    require(len(c) == x.shape[0] and (c.total.to_numpy() == x.sum(1).A1).all(), "Incorrect row depth")
    return c, x


def genes():
    return pd.Index(readj(DATA / "genes.json"))


def main():
    os.umask(0o077)
    sel = rows()
    lock.verify()
    print("Reading atlas and verifying row metadata", flush=True)
    require(sha(ATLAS) == SHA256, "Wrong atlas checksum")
    fz = Frozen()
    prior = pd.read_parquet(
        fz.source(str(crosswalk.OBS)), columns=["cell_id", "x_um", "y_um", "sample", "annotation"]
    )
    with h5py.File(ATLAS, "r") as h:
        obs = h["obs"]
        index = obs["_index"].asstr()[:]
        for a, b in (
            ("cell_id", "cell_id"),
            ("x_um", "x_centroid"),
            ("y_um", "y_centroid"),
            ("sample", "sample_id"),
            ("annotation", "lvl5_annotation"),
        ):
            orig = pd.Series(crosswalk.obs_col(obs[b]))
            require(
                len(orig) == len(prior)
                and np.array_equal(
                    prior[a].astype(object).fillna("NA").to_numpy()
                    if prior[a].isna().any()
                    else prior[a].to_numpy(),
                    orig.astype(object).fillna("NA").to_numpy()
                    if orig.isna().any()
                    else orig.to_numpy(),
                ),
                "Changed atlas key " + a,
            )
        prior["bundle"] = [key.split("_", 1)[-1] for key in index]
        require(
            all(k.startswith(str(b) + "_") for k, b in zip(index, prior.cell_id, strict=True)),
            "Invalid barcode in atlas",
        )
        del index
        prior["bundle"] = prior.bundle.astype("category")
        lookup = {(r["sample"], r["bundle"]): r["sid"] for r in sel}
        prior["sid"] = np.array(
            [lookup.get(x, -1) for x in zip(prior["sample"], prior.bundle, strict=True)], np.int16
        )
        source = prior[prior.sid >= 0].copy()
        require(
            Counter(source.sid) == {r["sid"]: r["cells"] for r in sel}
            and not source.duplicated(["bundle", "cell_id"]).any(),
            "Selection has nonunique or missing cells",
        )
        source["broad"] = source.annotation.astype(str).map(label).astype("category")
        source["row"] = source.index
        del prior
        source.rename(columns={"annotation": "fine", "x_um": "x", "y_um": "y"}, inplace=True)
        g = h["var/_index"].asstr()[:].tolist()
        require(len(g) == len(set(g)) == 4993, "Changed feature roster")
        writej(DATA / "genes.json", g)
        print("Checking raw matrix", len(source), "assigned cells", flush=True)
        X = fit.read_counts(h, source.row.to_numpy())
    require(X.shape == (1583006, 4993), "Wrong count matrix")
    source["total"] = X.sum(axis=1).A1
    require((source.total > 0).all(), "No RNA in an atlas cell")
    evidence = {}
    for sid, ix in source.groupby("sid").indices.items():
        q = source.iloc[ix][["row", "cell_id", "x", "y", "fine", "broad", "total"]].reset_index(
            drop=True
        )
        p = folder(sid)
        p.mkdir(parents=True, exist_ok=True)
        q.to_parquet(p / "annotations.parquet", index=False, compression="zstd")
        sparse.save_npz(p / "counts.npz", X[ix], compressed=False)
        evidence[int(sid)] = [sha(p / "annotations.parquet"), sha(p / "counts.npz")]
    writej(DATA / "files.json", evidence)
    rec = {
        "sha256": SHA256,
        "observations": len(source),
        "matrix_entries": int(X.nnz),
        "counts": int(X.sum()),
        "features": len(g),
        "atlas_rows": 1654719,
        "samples": len(evidence),
        "job": os.getenv("SLURM_JOB_ID"),
        "date": now(),
        "selection": sha(lock.RECORD),
        "metadata": sha(crosswalk.OBS),
        "files": sha(DATA / "files.json"),
        "genes": sha(DATA / "genes.json"),
    }
    writej(SUMMARY, rec)
    print(rec)


if __name__ == "__main__":
    main()
