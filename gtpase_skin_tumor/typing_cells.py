"""Reference-based multinomial cell typing per model group. Cdc42 and Rhoj are excluded from model features.

References: marker-anchored cells for stromal/immune classes, vendor-cluster seeds for malignant and epithelial
sub-profiles. No iterative re-estimation (it let rare classes absorb malignant states). A held-out check trains on half
of the reference cells and classifies the other half without the anchor marker genes.
Vendor clusters may use all genes. Held-out cells and training cells share sections.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.sparse as sp

if __package__:
    from .common import (
        ARTIFACT,
        CACHE,
        GENES,
        GROUP_TYPES,
        MARKERS,
        MIN_ANCHOR,
        MIN_TX,
        OUT,
        SAMPLES,
        SEED,
        SEEDS,
    )
else:
    from common import (
        ARTIFACT,
        CACHE,
        GENES,
        GROUP_TYPES,
        MARKERS,
        MIN_ANCHOR,
        MIN_TX,
        OUT,
        SAMPLES,
        SEED,
        SEEDS,
    )


def profiles(X, lab, k, base):
    W = sp.csr_matrix(
        (np.ones((lab >= 0).sum()), (lab[lab >= 0], np.flatnonzero(lab >= 0))), shape=(k, X.shape[0])
    )
    P = np.asarray((W @ X).todense(), float)
    return (P + 2000 * base) / (P.sum(1, keepdims=True) + 2000 * base.sum())


def classify(X, P, owner, ntype):
    L = np.asarray(X @ np.log(P).T)
    L -= L.max(1, keepdims=True)
    Q = np.exp(L)
    Q /= Q.sum(1, keepdims=True)
    T = np.zeros((len(L), ntype))
    for j, o in enumerate(owner):
        T[:, o] += Q[:, j]
    return T.argmax(1), T.max(1)


def group(name):
    genes = np.load(CACHE / "genes.npy")
    regs = [r for r, v in SAMPLES.items() if v[1] == name]
    cells, mats = [], []
    for r in regs:
        t = pd.read_parquet(CACHE / f"{r}.cells.parquet")
        ok = np.flatnonzero(t.total.values >= MIN_TX)
        cells.append(t.iloc[ok].assign(region=r, row=ok))
        mats.append(sp.load_npz(CACHE / f"{r}.npz")[ok])
    C, X = pd.concat(cells, ignore_index=True), sp.vstack(mats).tocsr()
    keep = ~np.isin(genes, GENES) & (np.asarray(X.sum(0)).ravel() > 0)
    X, gn = X[:, keep], genes[keep]
    if set(GENES).intersection(gn) or np.any(C.total.to_numpy() < MIN_TX):
        raise ValueError("Typing features or cell support changed")
    base = np.asarray(X.sum(0)).ravel().astype(float)
    base /= base.sum()
    tot = np.asarray(X.sum(1)).ravel()
    out = [f"\n### {name}"]
    cls = GROUP_TYPES[name]
    mk = {k: np.isin(gn, ARTIFACT if k == "Artifact" else MARKERS[k]) for k in cls}
    S = np.column_stack([np.asarray(X[:, m].sum(1)).ravel() for m in mk.values()])
    D = np.column_stack([np.asarray((X[:, m] > 0).sum(1)).ravel() for m in mk.values()])
    Eo = np.outer(tot, [base[m].sum() for m in mk.values()])
    Z = (S - Eo) / np.sqrt(Eo + 0.5)
    srt, arg = np.sort(Z, 1), Z.argmax(1)
    anc = np.where(
        (srt[:, -1] > 4) & (srt[:, -1] > srt[:, -2] + 2) & (D[np.arange(len(D)), arg] >= 2), arg, -1
    )
    n = np.bincount(anc[anc >= 0], minlength=len(cls))
    out.append(
        "anchors "
        + ", ".join(f"{k}={v}{'' if v >= MIN_ANCHOR else ' (dropped)'}" for k, v in zip(cls, n))
    )
    # reference label = (type, subprofile)
    subs, lab = [], np.full(len(C), -1)
    for i, k in enumerate(cls):
        if n[i] >= MIN_ANCHOR:
            lab[anc == i] = len(subs)
            subs.append(k)
    clean = srt[:, -1] < 2.5
    for r in regs:
        for k, cl in SEEDS.get(r, {}).items():
            for c in cl:
                m = ((C.region == r) & (C.cluster == c)).values & clean & (lab < 0)
                if m.sum() >= 30:
                    lab[m] = len(subs)
                    subs.append(k)
    types = list(dict.fromkeys(subs))
    owner = np.array([types.index(s) for s in subs])
    best, pm = classify(X, profiles(X, lab, len(subs), base), owner, len(types))
    # held-out: no marker genes, train on half
    nm = ~np.isin(gn, [g for panel in MARKERS.values() for g in panel] + ARTIFACT)
    half = np.random.default_rng(SEED).random(len(C)) < 0.5
    b2, p2 = classify(
        X[:, nm],
        profiles(X[:, nm], np.where(half, lab, -1), len(subs), base[nm] / base[nm].sum()),
        owner,
        len(types),
    )
    te = (lab >= 0) & ~half
    H = pd.DataFrame(
        {
            "group": name,
            "ref": np.array(types)[owner[lab[te]]],
            "pred": np.array(types)[b2[te]],
            "conf": p2[te] >= 0.9,
        }
    )
    val = H.groupby("ref").apply(
        lambda g: pd.Series(
            {
                "n": len(g),
                "recall": (g.pred == g.name).mean(),
                "recall_confident": (g.pred == g.name)[g.conf].mean(),
                "confident": g.conf.mean(),
            }
        ),
        include_groups=False,
    )
    val["precision"] = [(H.ref[H.pred == k] == k).mean() for k in val.index]
    val.insert(0, "group", name)
    out.append(val.round(3).to_string())
    C["type"] = np.where(pm >= 0.9, np.array(types)[best], "Ambiguous")
    C["post"] = pm
    if C.duplicated(["region", "row"]).any() or not np.all(np.isfinite(pm)):
        raise ValueError("Ambiguous cell keys or invalid posteriors")
    C.to_parquet(CACHE / f"typed_{name}.parquet")
    g = C.groupby(["region", "type"]).agg(
        n=("total", "size"),
        med=("total", "median"),
        tot=("total", "sum"),
        Cdc42=("Cdc42", "sum"),
        Rhoj=("Rhoj", "sum"),
        gen=("genomic", "sum"),
    )
    for k in GENES:
        g[k + "_cpm"] = g[k] / g.tot * 1e6
    g["gen_ppm"] = g.gen / g.tot * 1e6
    out.append(g.drop(columns=["gen"]).round(0).astype(int).to_string())
    P = profiles(X, best, len(types), base)
    for i, k in enumerate(types):
        out.append(
            f"{k:13s} " + " ".join(gn[np.argsort(-np.log2((P[i] * 1e6 + 30) / (base * 1e6 + 30)))[:12]])
        )
    return "\n".join(out), val.reset_index()


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(group, GROUP_TYPES))
    for o, _ in R:
        print(o)
    pd.concat([v for _, v in R]).to_csv(OUT / "typing_validation.tsv", sep="\t", index=False)
