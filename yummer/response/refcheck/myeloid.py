"""Challenge a monocyte-like versus C1q-rich RNA explanation after the initial comparison."""

from itertools import chain

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from arborst.common import readj, require, tsv, writej

from ...core import ROOT, check, private
from ...tumor.discover import normal, top
from ...tumor.matrices import MAIN, PUBLIC, load
from .fit import P, matrix_rich, proxy_labels, rates
from .offmarkers import PLAN, read
from .sources import HERE, SAVE, WORK, off_panel
from .transfer import get_fit, holdout_calls
from .verify import digest_files

KEYS = PLAN["classes"]
DIAGNOSTICS = [
    "Ccr2",
    "Mmp12",
    "Arg1",
    "Mrc1",
    "Ccl2",
    "Ccl7",
    "Mmp13",
    "Cxcl9",
    "Cxcl10",
    "Ifit1",
    "Isg15",
]


def anchors(tags):
    l = tags.Ly6c2.to_numpy()
    p = tags.Plac8.to_numpy()
    q = tags[["C1qa", "C1qb", "C1qc"]].to_numpy()
    use = tags.Retnlg.to_numpy() < 2
    polar = use & (l + p >= 3) & (l > 0) & (q.sum(1) <= 1)
    comp = use & (q.sum(1) >= 5) & ((q > 0).sum(1) >= 2) & (l + p == 0)
    require(not (polar & comp).any(), "Reference overlap")
    return np.select([polar, comp], KEYS, "other")


def gene_sets(source, g, accept, pool, skin, broad):
    signatures, ledger = {}, []
    reject = set(chain.from_iterable(broad.values())) | set(P["guard_genes"]["stroma"].split())
    use = accept & ~g.isin(reject)
    profiles = np.stack([pool[name] for name in source])
    lo, hi = np.quantile(profiles, [0.2, 0.8], axis=0)
    prior = PLAN["prior"]
    for j, k in enumerate(KEYS):
        target = lo[j]
        rival = hi[1 - j]
        unrelated = np.vstack([hi[2:], skin]).max(0)
        fold = (target + prior) / (np.maximum(rival, unrelated) + prior)
        score = np.log2(fold) * np.sqrt(target)
        valid = use & (target >= PLAN["floor"]) & (fold >= PLAN["ratio"])
        rank = np.argsort(-score, kind="stable")
        pos = rank[valid[rank]][: PLAN["k"]]
        signatures[k] = g[pos].tolist()
        for i in pos:
            ledger.append(
                {
                    "signature": k,
                    "gene": g[i],
                    "min_rate": target[i],
                    "other_max": rival[i],
                    "background_max": unrelated[i],
                    "ratio": fold[i],
                    "score": score[i],
                }
            )
    require(not (set(signatures["L"]) & set(signatures["Q"])), "Repeated discriminator")
    return signatures, ledger


def auc(a, b):
    require(len(a) > 0 and len(b) > 0, "Missing proxy for AUROC")
    ranks = rankdata(np.r_[a, b])
    u = ranks[: len(a)].sum() - len(a) * (len(a) + 1) / 2
    return u / (len(a) * len(b))


def estimate(x, g, groups):
    return np.column_stack([top(x, g, v).sum(1) if v else np.zeros(x.shape[0]) for v in groups.values()])


def train(fit):
    data, pools = {}, {}
    genes = None
    for name in PUBLIC:
        x, obs, g, _ = load(name)
        if pools:
            require(g.equals(genes), "Mismatched public matrix")
        genes = g
        accept = g.isin(fit["allowed"])
        labels, good = proxy_labels(x, obs, g, off_panel(name))
        x = x[good]
        choose = labels == "myeloid"
        states = anchors(read(name).loc[good].loc[choose])
        my = x[choose]
        print(name, len(states), {k: int((states == k).sum()) for k in KEYS}, flush=True)
        require(all((states == k).sum() >= 10 for k in KEYS), "Insufficient subtype support")
        pools[name] = np.stack(
            [rates(my[states == k], accept) for k in KEYS]
            + [rates(x[labels == k], accept) for k in ["T", "NK", "tumor"]]
        )
        data[name] = (my, states)
    skin, _ = normal("5w", genes)
    fib = matrix_rich(skin, genes)
    bk = np.stack([rates(skin[ids], accept) for ids in [fib, ~fib]])
    annotations, maps, tests = [], {}, []
    for omit in [*PUBLIC, "all"]:
        follow = [k for k in PUBLIC if k != omit]
        sig, report = gene_sets(follow, genes, accept, pools, bk, fit["models"][omit])
        maps[omit] = sig
        annotations.extend({"omit": omit, **r} for r in report)
        print(omit, sig, flush=True)
        if omit == "all":
            continue
        x, states = data[omit]
        n = estimate(x, genes, sig)
        score = (n[:, 0] - n[:, 1]) / np.maximum(n.sum(1), 1)
        area = auc(score[states == "L"], score[states == "Q"])
        for k in KEYS:
            mask = states == k
            z = x[mask]
            depth = int(z.sum())
            sums = np.asarray(z.sum(0)).ravel()
            row = {
                "library": omit,
                "anchor": k,
                "n": int(mask.sum()),
                "observed": int((n[mask].sum(1) > 0).sum()),
                "auc": area,
                "genic": depth,
                "score_L": int(n[mask, 0].sum()),
                "score_Q": int(n[mask, 1].sum()),
            }
            row.update({v: int(sums[genes.get_loc(v)]) for v in DIAGNOSTICS})
            tests.append(row)
    passing = (
        min(len(v) for m in maps.values() for v in m.values()) >= 3
        and min(row["auc"] for row in tests) >= 0.70
    )
    return maps, pd.DataFrame(annotations), pd.DataFrame(tests), passing


def balance(obs, depth, z, positive):
    """Condition on 200 µm squares and broad capture bins, using exposed and comparison cells once."""
    square = np.floor(obs[["x_um", "y_um"]].to_numpy(dtype=float) / 200).astype("i8")
    bins = np.searchsorted([300, 600, 900], depth, side="right")
    key = np.column_stack((square, bins))
    _, strata = np.unique(key, axis=0, return_inverse=True)
    width = strata.max() + 1

    def summed(values):
        return np.bincount(
            2 * strata + positive.astype(int), weights=values, minlength=2 * width
        ).reshape(-1, 2)

    cells = summed(np.ones(len(z)))
    both = cells.min(1) > 0
    if not both.any():
        return {"strata": 0}
    w = np.prod(cells[both], axis=1) / cells[both].sum(1)
    w /= w.sum()
    den = summed(depth)[both]
    require((den > 0).all(), "Empty anchor cell")
    result = {
        "strata": int(both.sum()),
        "eff_strata": 1 / (w @ w),
        "used_pos": int(cells[both, 1].sum()),
        "used_neg": int(cells[both, 0].sum()),
    }
    for j, k in enumerate(KEYS):
        a, b = w @ (summed(z[:, j])[both] * 1e4 / den)
        result[k + "_pos"] = b
        result[k + "_neg"] = a
    return result


def section(sample, maps):
    x, obs, g, _ = load(sample)
    depth = obs.transcript_counts.to_numpy(dtype="i8")
    gate, evidence = holdout_calls(x, g, depth)
    with np.load(WORK / sample / "calls.npz", allow_pickle=False) as file:
        main = file["primary"] != "outside"
        ref = file["guard"] == "myeloid"
    single = main & (gate == "myeloid")
    subsets = {
        "single": single,
        "all_myeloid": main & evidence["myeloid"],
        "guard": ref,
        "both": ref & single,
    }
    require(not (ref & ~main).any() and all(v.any() for v in subsets.values()), "Empty subgroup")
    rates_out, genes_out, local = [], [], []
    for drop, markers in maps.items():
        voting = estimate(x, g, markers)
        for k, use in subsets.items():
            totals = np.asarray(x[use].sum(0)).ravel()
            row = {
                "sample": sample,
                "omit": drop,
                "group": k,
                "n": int(use.sum()),
                "genic": int(totals.sum()),
            }
            for j, class_name in enumerate(KEYS):
                val = voting[use, j]
                row[class_name] = int(val.sum())
                row[class_name + "_cells"] = int((val > 0).sum())
                if drop == "all":
                    for gene in markers[class_name]:
                        genes_out.append(
                            {
                                **{key: row[key] for key in ["sample", "group", "n", "genic"]},
                                "signature": class_name,
                                "gene": gene,
                                "count": int(totals[g.get_loc(gene)]),
                            }
                        )
            rates_out.append(row)
            if drop != "all":
                continue
            for marker in ["Ccr2", "Mmp12"]:
                pos = top(x[use], g, [marker]).ravel() > 0
                row = {
                    "sample": sample,
                    "group": k,
                    "marker": marker,
                    "detected": int(pos.sum()),
                    "negative": int((~pos).sum()),
                }
                row.update(balance(obs.loc[use], depth[use], voting[use], pos))
                local.append(row)
    return rates_out, genes_out, local


def run():
    prior = readj(SAVE / "verification.json")
    check(ROOT, prior["inputs"])
    check(ROOT, prior["files"])
    f = private(SAVE / "myeloid")
    models, panels, scores, passed = train(get_fit())
    tsv(panels, f / "panels.tsv")
    tsv(scores, f / "holdout.tsv")
    outputs = [f / "panels.tsv", f / "holdout.tsv"]
    info = {
        "id": PLAN["id"],
        "transfer": bool(passed),
        "panels": models["all"],
        "auc_min": float(scores.auc.min()),
        "auc_max": float(scores.auc.max()),
    }
    if passed:
        sections = [section(sample, models) for sample in MAIN]
        for name, rows in zip(
            ["pools.tsv", "genes.tsv", "local.tsv"], zip(*sections, strict=True), strict=True
        ):
            tsv(pd.DataFrame(chain.from_iterable(rows)), f / name)
            outputs.append(f / name)
    sources = [HERE / k for k in ["myeloid_plan.json", "offmarkers.py", "myeloid.py"]]
    sources.extend(WORK / s / k for s in PUBLIC for k in ["offmarkers.json", "offmarkers.tsv"])
    sources.append(SAVE / "verification.json")
    writej(
        f / "verification.json",
        {"status": "verified", "inputs": digest_files(sources), "files": digest_files(outputs), **info},
    )
    print(info, flush=True)


if __name__ == "__main__":
    run()
