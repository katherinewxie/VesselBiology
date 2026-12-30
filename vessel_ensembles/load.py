"""One region at a time: cells with their nearest outline, and their counts. Same rows and rules as vessel_biology.analyze.load."""
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import sparse

from vessel_biology.inputs import ROOT, folds
from vessel_biology import data as D

SCLE = ROOT / "runs/cache/vessel_ensembles/scle"  # the fresh cohort, laid out as in vessel_biology

# GSE347614. The paper gives three lupus samples from two patients; which is which is in the authors' notebook SCLE_Cell_Type_Annotation (cell 3).
PEOPLE = {"irAE-SCLE1": "P1", "irAE-SCLE2": "P1", "SCLE1": "P2", "SCLE2": "P3", "SCLE3": "P3", "NS1": "P4", "NS2": "P5", "NS3": "P6", "NS4": "P7"}


@lru_cache(None)
def meta():
    return D.samples().set_index("sid"), {f["test"]: f["fold"] for f in folds()}


def regions(cohort):
    if cohort == "scle":
        return sorted((p.name.removesuffix(".cells.parquet").rsplit(".", 1)[0], 9) for p in (SCLE / "tables").glob("*.cells.parquet"))
    return [j for j in D.jobs() if j[0].startswith("SSc") == (cohort == "ssc")]


def table(cohort, b, k, name="cells", outlines=None):
    root = SCLE if cohort == "scle" else D.CACHE
    p = (root / "controls" / outlines if outlines else root) / "tables" / f"{b}.{k}.{name}.parquet"
    if not p.exists():
        return None
    c = pd.read_parquet(p)
    if cohort == "atlas":
        s, test = meta()
        for col in ("donor", "state", "disease", "cohort"):
            c[col] = c.sid.map(s[col])
        c = c[c.donor.map(lambda d: test.get(d, 9)) == k]
    elif cohort == "ssc":
        c = c.assign(donor=b, state="SSc", disease="SSc", cohort="primary")
    else:
        c = c.assign(donor=PEOPLE[b], state="normal" if b.startswith("NS") else "lesion", disease="normal" if b.startswith("NS") else "lupus", cohort="fresh")
    c["region"] = f"{b}.{k}"
    c["unit"] = np.where(c.vessel.fillna(0) > 0, f"{b}.{k}:" + c.vessel.fillna(0).astype(int).astype(str), "")
    return c


@lru_cache(None)
def offsets():
    c = pd.read_parquet(D.ATLAS / "cells.parquet", columns=["sid"]).sid.to_numpy()
    return c, D.samples()


def matrix(b, rows):
    """Counts of the given rows of a region."""
    if b.startswith("SSc") or (SCLE / "counts" / f"{b}.npz").exists():
        x = sparse.load_npz(SCLE / "counts" / f"{b}.npz") if not b.startswith("SSc") else D.counts(b)[2]
        return x[rows].astype(np.float32)
    sid, s = offsets()
    at = np.flatnonzero(np.isin(sid, s.sid[s.bundle == b]))
    lo, hi = at[0], at[-1] + 1
    ip = np.load(D.ATLAS / "indptr.npy", mmap_mode="r")[lo:hi + 1].astype(np.int64)
    v, i = (np.load(D.ATLAS / f"{n}.npy", mmap_mode="r")[ip[0]:ip[-1]] for n in ("data", "indices"))
    genes = len(np.load(D.ATLAS / "genes.npy", mmap_mode="r"))
    return sparse.csr_matrix((np.asarray(v, np.float32), np.asarray(i, np.int32), ip - ip[0]), shape=(hi - lo, genes))[at[rows] - lo]


def genes():
    return pd.Index(np.load(D.ATLAS / "genes.npy").astype(str))


def table_size(cohort, b, k):
    return ((SCLE if cohort == "scle" else D.CACHE) / "tables" / f"{b}.{k}.cells.parquet").stat().st_size
