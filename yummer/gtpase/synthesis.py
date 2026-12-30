"""Secondary, deliberately post hoc synthesis. Preserve the two primary decisions."""

from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from arborst.common import require

from .base import HERE, TARGETS, WORK, before, bh, finish, loadtab, tab
from .paired_test import IDS, SETS

PAIRS = ["Rhoj/Cdc42", "Rhoq/Cdc42", "Rhoq/Rhoj"]
DISCOVERY = ["H20", "P20", "GSE280067"]
ADDITIONAL = ["GSE278333", "GSE134789", "GSE267091"]


def logratios(d, offset=0):
    require((d[TARGETS].min().min() + offset) > 0, "Missing paired gene")
    x = (d[TARGETS].astype(float) + offset).apply(np.log2)
    result = np.column_stack([x[a] - x[b] for a, b in (k.split("/") for k in PAIRS)])
    require(np.allclose(result[:, 2], result[:, 1] - result[:, 0]), "Relative abundance identity")
    return result


def unpaired(values, treat):
    t = np.asarray(treat, bool)
    n = len(t)
    require(min(t.sum(), (~t).sum()) >= 2, "Unpaired support")

    def diff(ok):
        return values[ok].mean(0) - values[~ok].mean(0)

    null = np.array([diff(np.isin(np.arange(n), ix)) for ix in combinations(range(n), int(t.sum()))])
    leave = np.array(
        [
            np.delete(values[t] if k else values[~t], i, axis=0).mean(0) - values[~t if k else t].mean(0)
            for k in [True, False]
            for i in range(int((t == k).sum()))
        ]
    )
    leave[int(t.sum()) :] *= -1
    return diff(t), null, leave


def balanced(a, b):
    v = (a[0] + b[0]) / 2
    n = (a[1][:, None, :] + b[1][None, :, :]) / 2
    leave = np.vstack([a[2] + b[0], b[2] + a[0]]) / 2
    return v, n.reshape(-1, len(v)), leave


def paired(d):
    w = np.array(list(product([1, -1], repeat=len(d))))
    return d.mean(0), w @ d / len(d), (d.sum(0) - d) / (len(d) - 1)


def joint_tail(a, b):
    """Exact count without materializing billions of label assignments."""
    m = a[0] + b[0]
    results = []
    n = len(a[1]) * len(b[1])
    for i, s in enumerate(abs(m)):
        if s <= 1e-10:
            results.append(n)
            continue
        x = a[1][:, i]
        ref = np.sort(b[1][:, i])
        count = np.searchsorted(ref, -s - x + 1e-10, side="right").sum()
        count += np.sum(len(ref) - np.searchsorted(ref, s - x - 1e-10, side="left"))
        require(0 < count <= n, "Joint enumeration")
        results.append(count)
    return np.array(results), n


def study_sets():
    pieces = []
    v = loadtab("balance_libraries")
    use = v[v.group.eq("Fibroblast") & v.method.eq("atlas")]
    for k in DISCOVERY:
        d = use[use.study == k]
        trials = [unpaired(logratios(t, 0.5), t.day > 0) for _, t in d.groupby("sex")]
        pieces.append(trials[0] if len(trials) == 1 else balanced(*trials))
    source = loadtab("sorted_profiles")
    for k in ADDITIONAL[:2]:
        d = source[source.study.eq(k) & source.primary]
        pieces.append(unpaired(logratios(d), d.day > 0))
    p = loadtab("paired_summary")
    x = p[(p.rule == "main") & p.mouse.isin(IDS)]
    y, z = [x[x.condition == c].set_index("mouse").loc[IDS] for c in ["wound", "intact"]]
    ok = (y.n >= 20) & (z.n >= 20) & (y[TARGETS].min(1) > 0) & (z[TARGETS].min(1) > 0)
    require(ok.sum() == 5, "Supported paired units")
    pieces.append(paired(logratios(y[ok]) - logratios(z[ok])))
    return pieces


def summarize(pieces):
    records = []
    observed = np.stack([v[0] for v in pieces])
    for k, (obs, null, leave) in zip([*DISCOVERY, *ADDITIONAL], pieces, strict=True):
        p = (abs(null) >= abs(obs) - 1e-10).mean(0)
        for i, g in enumerate(PAIRS):
            records.append(
                {
                    "study": k,
                    "gene": g,
                    "delta": obs[i],
                    "fold": 2 ** obs[i],
                    "p": p[i],
                    "permutations": len(null),
                    "omit_low": leave[:, i].min(),
                    "omit_high": leave[:, i].max(),
                }
            )
    arms = []
    for j in (0, 3):
        t = pieces[j : j + 3]
        a, b, c = t
        v = a[0] + b[0] + c[0]
        perm = (a[1][:, None, None, :] + b[1][None, :, None, :] + c[1][None, None, :, :]).reshape(-1, 3)
        arms.append((v, perm))
    aggregated = []
    for name, a, values in [
        ("discovery", arms[0], observed[:3]),
        ("additional", arms[1], observed[3:]),
        ("all", None, observed),
    ]:
        if name == "all":
            count, n = joint_tail(*arms)
        else:
            count = (abs(a[1]) >= abs(a[0]) - 1e-10).sum(0)
            n = len(a[1])
        p = count / n
        q = bh(p)
        avg = values.mean(0)
        leave = (values.sum(0) - values) / (len(values) - 1)
        sign = [binomtest(int((v > 0).sum()), len(v)).pvalue for v in values.T]
        adjusted = bh(sign)
        for i, g in enumerate(PAIRS):
            v = values[:, i]
            aggregated.append(
                {
                    "family": name,
                    "gene": g,
                    "sources": len(values),
                    "positive": sum(v > 0),
                    "mean": avg[i],
                    "fold": 2 ** avg[i],
                    "min": v.min(),
                    "max": v.max(),
                    "omit_min": leave[:, i].min(),
                    "omit_max": leave[:, i].max(),
                    "tail": count[i],
                    "assignments": n,
                    "p": p[i],
                    "q": q[i],
                    "sign_p": sign[i],
                    "sign_q": adjusted[i],
                }
            )
    return pd.DataFrame(records), pd.DataFrame(aggregated)


def sensitivity():
    rows = []
    ext = loadtab("balance_libraries")
    for kind, d in ext[ext.group == "Fibroblast"].groupby("method"):
        for study, f in d.groupby("study"):
            for day in sorted(f.day.unique()):
                if day == 0:
                    continue
                z = f[f.day.isin([0, day])]
                values = []
                for sex, a in z.groupby("sex"):
                    if a.day.nunique() != 2:
                        continue
                    v = logratios(a, 0.5)
                    diff = v[a.day.eq(day)].mean(0) - v[a.day.eq(0)].mean(0)
                    values.append(diff)
                    if study == "GSE297449":
                        rows.append(
                            dict(
                                study=study,
                                day=day,
                                rule=kind,
                                sex=sex,
                                n=len(a),
                                **dict(zip(PAIRS, diff, strict=True)),
                            )
                        )
                if values:
                    rows.append(
                        dict(
                            study=study,
                            day=day,
                            rule=kind,
                            sex="all",
                            n=len(z),
                            **dict(zip(PAIRS, np.mean(values, axis=0), strict=True)),
                        )
                    )
    return pd.DataFrame(rows)


def matched_pair(d, design):
    """Estimate a descriptive rate ratio at matched cell composition in a single pair."""
    genes = d[TARGETS].to_numpy()
    other = d.total.to_numpy() - genes.sum(1)
    require((other > 0).all(), "Depth")
    terms = [np.zeros(len(d))]
    for key in design.split():
        if key == "raw":
            continue
        if key == "depth":
            terms.append(np.floor(np.log2(other) * 2))
        elif key == "complexity":
            terms.append(d.features.to_numpy() // 500)
        else:
            expressed = sorted(set(SETS[key]) - set(SETS["fib"]))
            s = np.log1p(1e4 * d[expressed].sum(1) / other)
            terms.append(pd.qcut(s, 3, labels=False, duplicates="drop").fillna(0))
    k = np.unique(np.column_stack(terms), axis=0, return_inverse=True)[1].ravel()
    wound = d.condition.eq("wound").to_numpy()
    pn = np.bincount(k, weights=wound) / np.bincount(k)
    w = np.abs(pn[k] - wound)
    z = []
    for part in [~wound, wound]:
        weights = w[part]
        if weights.sum() <= 0:
            return None
        total = weights @ genes[part]
        if min(total) <= 0:
            return None
        z.append(
            (np.log2(total), weights.sum() ** 2 / sum(weights**2), weights.sum(), np.mean(weights > 0))
        )
    diff = z[1][0] - z[0][0]
    res = {
        name: diff[TARGETS.index(a)] - diff[TARGETS.index(b)]
        for name, (a, b) in zip(PAIRS, (k.split("/") for k in PAIRS), strict=True)
    }
    return dict(ess=min(v[1] for v in z), mass=z[0][2], coverage=min(v[3] for v in z), **res)


def author_control():
    data = pd.read_parquet(WORK / "paired_cells.parquet")
    rows = []
    for (mouse, label), z in data[data.mouse.isin(IDS)].groupby(["mouse", "label"], observed=True):
        if z.condition.nunique() != 2 or z.condition.value_counts().min() < 20:
            continue
        for lane in ["all", "shared"] if label == "Fibroblast" else ["all"]:
            t = z if lane == "all" else z[z.condition.eq("intact") | z.library.str.endswith("rep2")]
            if t.condition.nunique() < 2 or t.condition.value_counts().min() < 20:
                continue
            for kind in (
                [
                    "raw",
                    "depth",
                    "depth complexity",
                    "depth matrix",
                    "depth interstitial",
                    "depth chemokine",
                ]
                if label == "Fibroblast"
                else ["raw"]
            ):
                result = matched_pair(t, kind)
                if result is not None:
                    rows.append(
                        dict(
                            study="GSE267091", mouse=mouse, group=label, lane=lane, design=kind, **result
                        )
                    )
    return pd.DataFrame(rows)


def main():
    deps = [before(k) for k in ["balance", "sorted_test", "paired_test"]] + [
        before("paired_source", True)
    ]
    records, agg = summarize(study_sets())
    old = (
        loadtab("balance_tests")
        .query("lineage=='Fibroblast' and method=='atlas' and offset==0.5")
        .set_index("gene")
        .loc[PAIRS]
    )
    trial = agg[agg.family.eq("discovery")].set_index("gene").loc[PAIRS]
    require(np.allclose(old.joint, trial["mean"]) and np.allclose(old.p, trial.p), "Discovery replay")
    extra = sensitivity()
    matched = author_control()
    print(agg.to_string(index=False))
    print(
        matched[matched.group.eq("Fibroblast")]
        .groupby(["lane", "design"])[[*PAIRS, "ess", "coverage"]]
        .agg(["min", "mean"])
        .round(3)
    )
    files = [
        tab("synthesis_studies", records),
        tab("synthesis_joint", agg),
        tab("synthesis_alternate", extra),
        tab("synthesis_matched", matched),
    ]
    finish(
        "synthesis",
        files,
        [Path(__file__), HERE / "synthesis_plan.json", HERE / "paired_test.py", *deps],
        interpretation="All ratio contrasts are exploratory. Primary decisions remain locked. Equal study weights do not imply comparable cell populations or timing.",
    )


if __name__ == "__main__":
    main()
