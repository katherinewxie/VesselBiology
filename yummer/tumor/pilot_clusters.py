"""Examine RNA-only clusters and candidate labels before looking at any local outcome.

Cluster identities and plot numbers are not used to choose vascular endpoints.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.vq import kmeans2

from arborst.common import require, sha, tsv, writej

from ..core import GENES, private, task
from .matrices import MAIN, PUBLIC, SECOND, M, T, load

# Do not let measured endothelial, supporting, mural or tissue-comparison genes fit the clusters.
AVOID = set(GENES) | {
    "Bmp2",
    "Pten",
    "Cdkn2a",
    "Cdkn2b",
    "Angpt1",
    "Angpt2",
    "Vegfa",
    "Vegfb",
    "Vegfc",
    "Dll1",
    "Ephb4",
    "Efnb2",
    "Hey1",
    "Hey2",
    "Hif1a",
    "Epas1",
    "Nrp1",
    "Nrp2",
    "Emcn",
    "Ly6a",
    "Selp",
    "Vcam1",
    "Icam1",
    "Pdgfb",
    "Pdgfd",
    "Plaur",
    "Pecam1",
    "Rgcc",
    "Sox7",
    "Sox18",
    "Ackr1",
    "Apln",
    "Cd34",
    "Cdh13",
    "Edn1",
    "Eng",
    "Esm1",
    "Gja4",
    "Cav1",
    "Adgrf5",
    "Hmox1",
    "Mki67",
    "Birc5",
    "Cdk1",
    "Pcna",
    "Ccnb1",
    "Ccnb2",
    "Hist1h4c",
    "Car4",
    "Nr2f2",
    "Reln",
    "Gapdh",
    "Pdk1",
    "Slc2a1",
    "Ldha",
    "Adm",
    "Gadd45a",
}
QC = T / "clusters"
FEATURES = [
    "Bmp2",
    "Ptprc",
    "Pten",
    "Cdkn2a",
    "Axl",
    "Pdgfra",
    "Sox9",
    "Tubb3",
    "Ngf",
    "Col1a1",
    "Lum",
    "Nes",
    "Fap",
    "Cd68",
    "Mki67",
    "Top2a",
    "Pdgfrb",
    "Cdh5",
    "Sox10",
    "Cdh1",
    "Gpnmb",
    "Adipoq",
]


def activate(name):
    r, meta, g, measured = load(name)
    lib = np.asarray(r.sum(axis=1)).ravel()
    if name in MAIN:
        keep = meta.main.to_numpy() & (lib >= 50)
    elif name == SECOND:
        keep = lib >= 100
    else:
        keep = (
            (meta.n.to_numpy() >= 500)
            & (meta.n.to_numpy() <= 7500)
            & (meta.mt.to_numpy() <= 0.15 * meta.counts.to_numpy())
            & (lib >= 200)
        )
    return r[keep], meta.loc[keep].copy(), g, measured


def feature_pc(r, genes, seed):
    """Randomized PCA on standardized variable log RNA, excluding vascular features."""
    freq = np.diff(r.tocsc().indptr) / r.shape[0]
    mask = (
        ~genes.isin(AVOID)
        & (freq > 0.012)
        & (freq < 0.9)
        & ~genes.str.startswith(("Rpl", "Rps", "mt-", "Hsp", "Hist"))
    )
    u = r[:, mask].astype("f4")
    sums = np.asarray(u.sum(axis=1)).ravel()
    z = u.multiply(1000 / np.maximum(1, sums[:, None])).tocsr()
    z.data = np.log1p(z.data)
    mu = np.asarray(z.mean(axis=0)).ravel()
    v = np.asarray(z.power(2).mean(axis=0)).ravel() - mu**2
    take = np.argsort(-v / np.maximum(mu, 0.01), kind="stable")[:1000]
    a = z[:, take].toarray()
    a -= mu[take]
    a /= np.maximum(np.sqrt(v[take]), 0.15)
    np.clip(a, -5, 5, out=a)
    a -= a.mean(axis=0)
    rng = np.random.default_rng(seed)
    test = rng.standard_normal((a.shape[1], 36), dtype="f4")
    for _ in range(3):
        basis = np.linalg.qr(a @ test, mode="reduced")[0]
        test = a.T @ basis
    vec, s, _ = np.linalg.svd(test.T, full_matrices=False)
    pc = (basis @ vec[:, :22]) * s[:22]
    return pc, genes[mask][take].tolist()


def group(name):
    names = [*PUBLIC] if name == "reference" else [name]
    matrices = []
    genes = None
    ids = []
    for k in names:
        r, meta, g, _ = activate(k)
        if matrices:
            require(g.equals(genes), "Symbol order")
        genes = g
        matrices.append(r)
        ids.append(pd.DataFrame({"sample": k, "row": meta.index}))
    x = sparse.vstack(matrices, format="csr")
    seed = 91713
    pc, var = feature_pc(x, genes, seed)
    n = 8 if name == SECOND else 20
    best = np.inf
    for j in range(4):
        c, v = kmeans2(pc, n, iter=32, minit="++", seed=seed + j, missing="raise")
        loss = np.sum((c[v] - pc) ** 2, dtype=float)
        if loss < best:
            best = loss
            z = v
    obs = pd.concat(ids, ignore_index=True)
    obs["cluster"] = z
    folder = private(QC / name)
    obs.to_parquet(folder / "assign.parquet", index=False)
    agg = sparse.csr_matrix((np.ones(len(z)), (z, np.arange(len(z)))), shape=(n, len(z)))
    pseudo = (agg @ x).toarray()
    totals = pseudo.sum(axis=1)
    mat = pseudo / totals[:, None] * 1e4
    freq = (agg @ (x > 0)).toarray() / np.bincount(z)[:, None]
    q = pd.DataFrame(mat, columns=genes)
    allmean = pseudo.sum(axis=0) / totals.sum() * 1e4
    rows = []
    for i in range(n):
        score = (mat[i] - allmean) / (allmean + 0.3) ** 0.75
        tags = [
            genes[k]
            for k in np.argsort(-score)
            if freq[i, k] > 0.06 and not genes[k].startswith(("Rps", "Rpl"))
        ][:12]
        de = {k: q.loc[i, k] for k in FEATURES}
        rows.append(
            dict(
                cluster=i,
                cells=(z == i).sum(),
                depth=totals[i] / (z == i).sum(),
                **de,
                top=" ".join(tags),
            )
        )
    tsv(pd.DataFrame(rows), folder / "clusters.tsv")
    tsv(q, folder / "pools.tsv")
    src = {k: sha(M / k / "receipt.json") for k in names}
    writej(folder / "stats.json", {"input": src, "features": var, "loss": best, "fit_count": len(z)})
    print(name, len(z))


if __name__ == "__main__":
    group(["reference", SECOND, *MAIN][task()])
