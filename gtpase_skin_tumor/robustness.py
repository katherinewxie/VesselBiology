"""Sensitivity checks and a recount of both targets and total RNA from the vendor MTX files."""

import gzip
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

if __package__:
    from .common import GENES, OUT, SAMPLES, folder
    from .stats import nuclear_rate, typed
else:
    from common import GENES, OUT, SAMPLES, folder
    from stats import nuclear_rate, typed


def observation(check, region, gene, s, note=""):
    """Raw target and nuclear RNA denominators for one subset of tumor calls."""
    n, e = int(s[gene].sum()), int(s.total.sum())
    nn, ne = int(s["nuc_" + gene].sum()), int(s.nuc_total.sum())
    if not e:
        raise ValueError(f"No RNA in {region} {check}")
    return {
        "check": check,
        "region": region,
        "gene": gene,
        "cells": len(s),
        "n": n,
        "exposure": e,
        "cpm": n / e * 1e6,
        "nuc_cpm": nuclear_rate(nn, ne),
        "note": note,
        "nuc_n": nn,
        "nuc_exposure": ne,
    }


def tumor_checks(T, region):
    """Checks use this section's cell centroids, not reconstructed vessel walls."""
    rows = []
    s = T[(T.region == region) & (T.type == "Tumor")]
    en = T[(T.region == region) & T.type.isin(["Endothelial", "Mural", "Fibroblast"])]
    endo = en[en.type == "Endothelial"]
    if endo.empty or s.empty:
        raise ValueError(f"Need tumor and endothelial calls for {region}")
    far = cKDTree(en[["x", "y"]]).query(s[["x", "y"]])[0] > 30
    d = cKDTree(endo[["x", "y"]]).query(s[["x", "y"]])[0]
    # Quantile tiles are within-section ranges, not leave-one-out estimates or replicates.
    x_bin = pd.qcut(s.x, 3, labels=False)
    tiles = x_bin * 3 + s.groupby(x_bin).y.transform(lambda v: pd.qcut(v, 3, labels=False))
    if tiles.nunique() != 9 or tiles.isna().any():
        raise ValueError(f"Expected nine populated quantile tiles in {region}")
    for g in GENES:
        rows.append(observation("tumor cells", region, g, s))
        rows.append(observation("tumor cells, posterior >= 0.999", region, g, s[s.post >= 0.999]))
        rows.append(
            observation("tumor cells > 30 um from stromal/endothelial centroids", region, g, s[far])
        )
        if region == "yummer_tumor":
            rows.append(
                observation(
                    "tumor cells without vendor clusters 7 and 9",
                    region,
                    g,
                    s[~s.cluster.isin([7, 9])],
                    "Rhoj-high Pdgfrb+/Dmp1+ states removed",
                )
            )
        v = s.groupby(tiles)[[g, "total"]].sum()
        c = v[g] / v.total * 1e6
        rows.append(
            {
                "check": "tumor cells, range over 9 equal-count tiles",
                "region": region,
                "gene": g,
                "cells": len(s),
                "cpm": c.median(),
                "note": f"{c.min():.0f}-{c.max():.0f}",
            }
        )
    for lo, hi in ((0, 50), (100, np.inf)):
        z = s[(d >= lo) & (d < hi) & (s.total >= 200) & (s.total < 800)]
        if len(z) > 200:
            for g in GENES:
                rows.append(
                    observation(f"tumor cells 200-800 tx, {lo}-{hi} um from endothelium", region, g, z)
                )
    return rows


def recount(r):
    d = folder(r) / "cell_feature_matrix"
    with gzip.open(d / "features.tsv.gz", "rt") as f:
        features = [line.rstrip("\n").split("\t") for line in f]
    want = {i + 1: x[1] for i, x in enumerate(features) if x[1] in GENES}
    ge = np.array([False] + [x[2] == "Gene Expression" for x in features])
    m = pd.read_csv(d / "matrix.mtx.gz", sep=" ", comment="%", header=None, names=["i", "j", "v"])
    if (
        len(want) != len(GENES)
        or set(want.values()) != set(GENES)
        or m.i.iloc[0] != len(features)
        or m.v.iloc[0] != len(m) - 1
    ):
        raise ValueError(f"Inconsistent MTX feature list or entry count in {r}")
    m = m.iloc[1:]
    return dict(
        region=r,
        total=int(m.v[ge[m.i.values]].sum()),
        **{want[i]: int(m.v[m.i == i].sum()) for i in want},
    )


def main():
    rows = []
    for group in ("YUMMER", "YUMM", "B16"):
        T = typed(group)
        for region, (_, model, _) in SAMPLES.items():
            if model == group:
                rows.extend(tumor_checks(T, region))
    A = pd.DataFrame(rows)
    for col in ("n", "exposure", "nuc_n", "nuc_exposure"):
        A[col] = A[col].astype("Int64")
    with ProcessPoolExecutor(5) as ex:
        V = pd.DataFrame(ex.map(recount, SAMPLES)).set_index("region")
    E = pd.read_csv(OUT / "extraction.tsv", sep="\t").set_index("region").loc[V.index]
    for key in ("total", *GENES):
        if not (V[key] == E["cell_" + key]).all():
            raise ValueError(f"MTX recount disagrees with H5 for {key}")
    print("MTX recount matches H5 for all", len(V), "sections")
    V.to_csv(OUT / "recount.tsv", sep="\t")
    A.to_csv(OUT / "robustness.tsv", sep="\t", index=False, float_format="%.6g")
    print(A.drop(columns=["exposure"]).round(0).to_string())


if __name__ == "__main__":
    main()
