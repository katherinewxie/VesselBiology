"""Build a tumor-enriched RNA panel before intersecting with any internal vessel data."""

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from arborst.common import readj, require, sha, tsv, writej

from ..core import private
from .matrices import MAIN, PUBLIC, REF, M, T, load
from .pilot_clusters import AVOID, QC
from .skin import SKIN

LAB = T / "reference"
HOST = ["Ptprc", "Cd53", "Csf1r", "Cd3e", "Cd79a", "Adgre1", "Cd68"]
# Avoid weighting the score with missing eye/immune/vascular targets through the library total.
DROP = set(AVOID) | {
    "Mcam",
    "Serpine2",
    "Igfbp3",
    "Notch3",
    "Col15a1",
    "Ramp3",
    "Podxl",
    "Lipg",
    "Ednra",
    "Il33",
    "Cxcl12",
    "Cxcr4",
    "Ero1l",
    "Egr1",
    "Klf2",
    "Pgf",
    "Rbp7",
    "Col18a1",
    "Rspo3",
    "Gja5",
    "Adamts1",
    "Vcan",
    "Ctgf",
    "Aqp1",
    "Thbs1",
    "Thbs2",
    "Nrp1",
    "Cxcl1",
    "Ccl2",
    "Dpep1",
    "Lox",
    "Flt1",
    "Anpep",
    "Mmp2",
    "Hbegf",
    "Egfr",
}
EXCLUDE_PREFIXES = (
    "Rpl",
    "Rps",
    "mt-",
    "Hsp",
    "Gm",
    "Hist",
    "H2-",
    "Ifi",
    "Col",
    "Cxcl",
    "Ccl",
    "Cenp",
    "Ccn",
    "Anln",
    "Kif",
    "Tuba",
    "Tubb",
    "Dnmt",
    "Nduf",
    "Mcm",
    "Smc",
    "E2f",
    "Ube",
    "Cdc",
    "Fam83",
    "Uhrf",
    "Tpx2",
    "Mki",
)
EXTRA = {
    "Cdk2",
    "Ranbp1",
    "Gins2",
    "Topbp1",
    "Ckap2",
    "Ckap2l",
    "Stmn1",
    "Hmgb2",
    "Pclaf",
    "Hells",
    "Clspn",
    "Cenpe",
    "Rrm2",
    "Gmnn",
    "Lig1",
    "Nusap1",
    "Tk1",
    "Aurka",
    "Aurkb",
    "Brca1",
    "Ttk",
    "Dtl",
    "Dusp1",
    "Dusp2",
    "Cdca8",
    "Knstrn",
    "Pttg1",
    "Cdca3",
    "Rrm1",
    "Brca2",
    "Tacc3",
    "Tubb5",
    "Prc1",
    "Neurod1",
    "Ccna2",
    "Hmmr",
    "Dlgap5",
    "Plk1",
    "Tmsb10",
    "B2m",
    "Isg15",
    "Il1b",
    "S100a8",
    "S100a9",
    "Spp1",
    "S100b",
    "Cd44",
    "Tnc",
    "Fn1",
    "Actb",
    "Vcl",
    "Cst3",
    "Timp1",
    "Hmga1",
    "Eno1",
    "Npm1",
    "Fos",
    "Jun",
    "Atf4",
    "Eif2s2",
    "Eef1a1",
    "Hspa5",
    "Fosl1",
    "Neat1",
    "Tpt1",
    "Cd81",
    "Ubb",
    "Tubb3",
    "Slc16a3",
}


def normal(age, genes):
    meta = readj(REF / "skin.json")
    names = [Path(k).name for k in meta if "_" + age + "." in k]
    for k, h in meta.items():
        require(sha(REF / Path(k).name) == h, "Unverified normal reference")

    def get(k):
        (x,) = [f for f in names if k in f]
        return REF / x

    sym = pd.Index(pd.read_csv(get("genes"), sep="\t", header=None)[1])
    bc = pd.Index(pd.read_csv(get("barcodes"), header=None)[0])
    with threadpool_limits(limits=2), gzip.open(get("matrix"), "rb") as f:
        x = mmread(f, spmatrix=True).T.tocsr()
    require(
        x.shape == (len(bc), len(sym)) and bc.is_unique and x.data.min() >= 0, "Normal reference shape"
    )
    ix = genes.get_indexer(sym)
    good = (ix >= 0) & ~sym.duplicated(keep=False)
    r = x[:, good] @ sparse.csr_matrix(
        (np.ones(good.sum(), np.int32), (np.arange(good.sum()), ix[good])),
        shape=(good.sum(), len(genes)),
    )
    return r.tocsr(), set(genes[ix[good]])


def grouped(name):
    dat = QC / name
    labels = pd.read_parquet(dat / "assign.parquet")
    q = pd.read_csv(dat / "clusters.tsv", sep="\t").set_index("cluster")
    # Use only reference cluster Bmp2 / Ptprc rates. Neither is eligible for the transferred program.
    is_pos = (q.Bmp2 >= 10) & (q.Ptprc < 2)
    is_neg = (q.Ptprc >= 25) & (q.Bmp2 < 5)
    labels["ref"] = np.select([labels.cluster.map(is_pos), labels.cluster.map(is_neg)], [1, -1], 0)
    return labels


def usable(g):
    return ~g.isin(DROP)


def lib(x, g):
    return np.asarray(x[:, usable(g)].sum(axis=1)).ravel()


def profile(x, g):
    return np.asarray(x.sum(axis=0)).ravel() / lib(x, g).sum() * 1e4


def top(x, g, keys):
    idx = g.get_indexer(keys)
    require(min(idx) >= 0, "Unmatched symbols")
    return x[:, idx].toarray()


def screen():
    folder = private(LAB)
    q = grouped("reference")
    pos = []
    immune = []
    overlap = None
    provenance = {}
    for name in PUBLIC:
        r, _obs, g, keys = load(name)
        overlap = keys if overlap is None else overlap & keys
        df = q[q["sample"] == name]
        p = r[df.loc[df.ref == 1, "row"].to_numpy()]
        h = r[df.loc[df.ref == -1, "row"].to_numpy()]
        pos.append(profile(p, g))
        immune.append(profile(h, g))
        provenance[name] = {
            "positive": p.shape[0],
            "immune": h.shape[0],
            "n": len(df),
            "input": sha(M / name / "receipt.json"),
        }
    z = np.array(pos)
    mu = np.array(immune)
    skin, skin_genes = normal(SKIN[0], g)
    overlap &= skin_genes
    fib = top(skin, g, ["Col1a1", "Col1a2", "Lum", "Col6a3", "Pdgfra"])
    keep = (fib.sum(axis=1) >= 5) & ((fib > 0).sum(axis=1) >= 2)
    skinlib = lib(skin, g)
    skin_profiles = np.stack([profile(skin[keep], g), profile(skin[~keep], g)])
    # Downweight anything common in a minority skin cell type including follicular cells.
    skin_hits = np.asarray((skin > 0).sum(axis=0)).ravel()
    # Retain genes enriched across all six tumors vs immune, plus normal skin and connective tissue.
    bkg = np.maximum(mu.max(axis=0), skin_profiles.max(axis=0))
    lo = z.min(axis=0)
    ratio = (lo + 0.3) / (bkg + 0.3)
    select = (
        g.isin(overlap)
        & ~g.isin(DROP | EXTRA)
        & ~g.str.startswith(EXCLUDE_PREFIXES)
        & (lo >= 0.8)
        & (ratio >= 3)
    )
    score = np.log2(ratio) * np.sqrt(lo)
    df = pd.DataFrame(
        {
            "gene": g,
            "pos_min": lo,
            "ratio": ratio,
            "score": score,
            "immune_hi": mu.max(axis=0),
            "fibro": skin_profiles[0],
            "other": skin_profiles[1],
            "detected_skin": skin_hits / len(keep),
            "eligible": select,
        }
    )
    for name in MAIN:
        x, o, g, _ = load(name)
        df[name] = profile(x[o.main.to_numpy()], g)
    d = df.loc[select].sort_values("score", ascending=False, kind="stable")
    tsv(d, folder / "candidates.tsv")
    tsv(df, folder / "full.tsv")
    receipt = {
        "input": provenance,
        "skin": len(keep),
        "fibro": int(keep.sum()),
        "cells": len(q),
        "overlap": len(overlap),
        "eligible": len(d),
        "hash": sha(folder / "candidates.tsv"),
        "min_library": float(skinlib.min()),
    }
    writej(folder / "public.json", receipt)
    print(
        "Eligible",
        len(d),
        "normal",
        len(keep),
        keep.sum(),
        "populations",
        q.ref.value_counts().to_dict(),
    )
    print(d.head(40).round(2).to_string(index=False))


if __name__ == "__main__":
    screen()
