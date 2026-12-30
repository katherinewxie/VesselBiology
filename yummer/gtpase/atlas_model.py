"""Check a target-blind atlas label transfer across the two early studies before external use."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg

from arborst.common import require

from .base import HERE, TARGETS, WORK, before, div, finish, tab
from .common_matrix import load_counts
from .papilla import DP, ORDER, evidence, panels

MODELPATH = WORK / "transfer.npz"
OUT = "unassigned"
HIDDEN = (
    "mt-",
    "Mt-",
    "Rp",
    "Gm",
    "Hist",
    "Hsp",
    "Ifi",
    "H2-",
    "Rho",
    "Rac",
    "Cdc42",
    "Pak",
    "Arhgap",
    "Arhgef",
    "Xist",
    "Ddx3y",
    "Kdm5d",
    "Eif2s3y",
    "Uty",
)
AMBIG = ["Flt3l", "Gm16499", "Hist1h2bh", "Hist1h2bm", "Hspa14", "Klkb1", "Lilr4b", "Rasgef1b", "Srp54b"]


def normalized(x, g):
    hidden = set(AMBIG).union(*panels().values())
    good = ~g.str.startswith(HIDDEN) & ~g.isin(hidden)
    require(not set(TARGETS) & set(g[good]), "Target used in mapping")
    z = x[:, good].astype("f4")
    lib = np.asarray(z.sum(1)).ravel()
    scale = 1e4 / np.maximum(lib, 1.0)
    z.data = np.log1p(z.data * np.repeat(scale, z.getnnz(1)))
    return z, g[good]


def fit(x, g, c, train):
    # Rank genes within each lineage by mean log-expression contrast to
    # other cells, scaled by joint variance. No external outcomes used.
    label = c.lineage.to_numpy()[train]
    names, count = np.unique(label, return_counts=True)
    classes = names[count >= 20]
    z = x[train]
    features = []
    for key in classes:
        m = label == key
        n = m.sum()
        mean = np.asarray(z[m].mean(axis=0, dtype=np.float64)).ravel()
        rest = np.asarray(z[~m].mean(axis=0, dtype=np.float64)).ravel()
        var = (
            np.asarray(z[m].power(2).mean(axis=0, dtype=np.float64)).ravel()
            - mean**2
            + np.asarray(z[~m].power(2).mean(axis=0, dtype=np.float64)).ravel()
            - rest**2
        )
        score = (mean - rest) / np.sqrt(np.maximum(var, 0) + 0.025)
        order = np.argsort(-score, kind="stable")
        features.extend(order[score[order] > 0.08][:60])
    idx = np.unique(features)
    a = z[:, idx].toarray().astype(float)
    require(len(idx) > 100, "Insufficient markers")
    lib = c.sub_sample.to_numpy()[train]
    _, i, n = np.unique(lib, return_inverse=True, return_counts=True)
    _, j, m = np.unique(label, return_inverse=True, return_counts=True)
    # Temper imbalance between libraries and between labels without duplicating cells.
    w = 1 / np.sqrt(n[i] * np.maximum(100, m[j]))
    w /= w.mean()
    target = (label[:, None] == classes[None, :]).astype(float)
    mu = np.average(a, axis=0, weights=w)
    center = np.average(target, axis=0, weights=w)
    a -= mu
    b = a.T * w
    ridge = len(a) * 0.005
    coef = linalg.solve(b @ a + np.eye(len(idx)) * ridge, b @ (target - center), assume_a="pos")
    return {
        "genes": g[idx].to_numpy(dtype="U"),
        "classes": classes.astype("U"),
        "coef": coef,
        "intercept": center - mu @ coef,
        "ridge": ridge,
    }


def predict(z, g, model):
    loc = g.get_indexer(model["genes"])
    present = loc >= 0
    require(present.mean() > 0.90, "Poor marker coverage")
    score = z[:, loc[present]] @ model["coef"][present] + model["intercept"]
    call = np.argmax(score, axis=1)
    top = np.partition(score, -2, axis=1)[:, -2:]
    return model["classes"][call], top[:, 1], top[:, 1] - top[:, 0]


def subsets(label, top, gap, ev):
    supported = (top >= 0.3) & (gap >= 0.1)
    no_mix = ev[["vascular", "mural", "immune"]].max(axis=1).to_numpy() < 2
    return {
        "any": label,
        "main": np.where(supported, label, OUT),
        "strict": np.where((top >= 0.5) & (gap >= 0.2), label, OUT),
        "sorted": np.where(supported & no_mix & ((ev.DP >= 2) | (ev.DS >= 2)).to_numpy(), label, OUT),
        "papilla": np.where(supported & no_mix & (ev.DP >= 2).to_numpy(), label, OUT),
        "sheath": np.where(supported & no_mix & (ev.DS >= 2).to_numpy(), label, OUT),
    }


def assess():
    paths = [before(k) for k in ("references", "common_matrix", "papilla")]
    x, c, g = load_counts()
    early = c["sample"].isin(ORDER).to_numpy()
    x = x[early]
    c = c[early].reset_index(drop=True)
    ev = evidence(x, g, panels())
    r = x[:, g.get_loc("Rhoj")].toarray().ravel()
    z, genes = normalized(x, g)
    del x
    print(z.shape)
    records = []
    samplewise = []
    for study in ["H20", "P20"]:
        test = c.study.eq(study).to_numpy()
        fit1 = fit(z, genes, c, ~test)
        pred = predict(z[test], genes, fit1)
        choices = subsets(*pred, ev[test].reset_index(drop=True))
        for k in [*ORDER, "all"]:
            if k != "all" and (c["sample"].eq(k) & test).sum() == 0:
                continue
            use = c["sample"][test].eq(k).to_numpy() if k != "all" else np.ones(test.sum(), bool)
            for case, result in choices.items():
                for label in fit1["classes"]:
                    truth = c.lineage[test].eq(label).to_numpy() & use
                    got = (result == label) & use
                    yes = (truth & got).sum()
                    records.append(
                        {
                            "holdout": study,
                            "sample": k,
                            "group": label,
                            "case": case,
                            "n": use.sum(),
                            "expected": truth.sum(),
                            "called": got.sum(),
                            "correct": yes,
                            "concordance": div(yes, got.sum()).item(),
                            "recovery": div(yes, truth.sum()).item(),
                            "cpm": div(
                                r[test][got].sum(), c.common[test].to_numpy()[got].sum(), 1e6
                            ).item(),
                        }
                    )
        for lib in sorted(c.sub_sample[test].unique()):
            use = c.sub_sample[test].eq(lib).to_numpy()
            for case, prediction in choices.items():
                got = use & (prediction == DP)
                samplewise.append(
                    {
                        "study": study,
                        "library": lib,
                        "case": case,
                        "assigned": got.sum(),
                        "correct": (got & c.lineage[test].eq(DP).to_numpy()).sum(),
                        "count": r[test][got].sum(),
                        "total": c.common[test].to_numpy()[got].sum(),
                    }
                )
    model = fit(z, genes, c, np.ones(len(c), bool))
    np.savez_compressed(MODELPATH, **model)
    summary = pd.DataFrame(records)
    print(summary.query('group=="Dermal papilla"').round(3).to_string(index=False))
    print(summary.query('case=="main" & sample=="all"').round(3).to_string(index=False))
    files = [
        tab("transfer_check", summary),
        tab("transfer_libraries", samplewise),
        tab(
            "transfer_features",
            pd.DataFrame(model["coef"], columns=model["classes"], index=model["genes"])
            .rename_axis("gene")
            .reset_index(),
        ),
    ]
    finish(
        "atlas_model",
        files,
        [Path(__file__), HERE / "followup.json", HERE / "papilla.py", *paths],
        [MODELPATH],
        cells=len(c),
        retained=len(genes),
        features=len(model["genes"]),
        classes=model["classes"],
    )


if __name__ == "__main__":
    assess()
