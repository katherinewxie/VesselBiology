"""Post hoc RNA ratios and parallel single-gene contrasts. No cells as independent replicates."""

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require

from .base import HERE, TARGETS, WORK, before, bh, finish, loadtab, tab
from .external_repair import profiles
from .papilla import ORDER
from .replicate import CORE, allocations
from .skin import designs, loo
from .wound_source import MOUSE, POOLED

PAIRS = [("Rhoj", "Cdc42"), ("Rhoq", "Cdc42"), ("Rhoq", "Rhoj")]
NAMES = [*TARGETS, *[k + "/" + v for k, v in PAIRS]]
REFS = ["Hprt", "Ppia", "Tbp", "Ubc", "Hmbs", "Ywhaz", "Sdha", "Gusb"]


def values(t, offset):
    counts = t[TARGETS].to_numpy(dtype=float)
    log = np.log2(1 + counts * 1e6 / t.common.to_numpy()[:, None])
    ratio = np.column_stack([np.log2((t[k] + offset) / (t[v] + offset)) for k, v in PAIRS])
    return np.column_stack([log, ratio])


def randomized(d, m, va, vb):
    w = allocations(m.sex.to_numpy(), m.day.to_numpy())
    if w is None or min(m.day.value_counts()) < 3 or len(d) != 11:
        return None
    require(
        (d["sample"].tolist() == [ORDER[0]] * 2 + [ORDER[1]] * 3 + [ORDER[2]] * 3 + [ORDER[3]] * 3),
        "Unit order",
    )
    u, v = designs(2, 3) @ va[:5], designs(3, 3) @ va[5:]
    fixed = (u[:, None, :] + v[None, :, :]).reshape(200, va.shape[1])
    ext = w @ vb
    test = (fixed[:, None] + ext[None, :, :]).reshape(-1, va.shape[1]) / 3
    observed = test[0]
    omitted = [(loo(va[:5], 2) + v[0] + ext[0]) / 3, (loo(va[5:], 3) + u[0] + ext[0]) / 3]
    for i in range(len(m)):
        parts = [
            (m.day.to_numpy() == day) & (m.sex.to_numpy() == sex) & (np.arange(len(m)) != i)
            for sex in ["Female", "Male"]
            for day in [0, 4]
        ]
        if all(q.any() for q in parts):
            delta = np.array([-0.5, 0.5, -0.5, 0.5]) @ np.stack([vb[q].mean(0) for q in parts])
            omitted.append((fixed[0] + delta) / 3)
    omit = np.vstack(omitted)
    return pd.DataFrame(
        {
            "gene": NAMES,
            "h20": u[0],
            "p20": v[0],
            "held": ext[0],
            "joint": observed,
            "concordant": np.all(np.sign([u[0], v[0], ext[0]]) == np.sign(observed), axis=0),
            "permutations": len(test),
            "p": (np.abs(test) >= np.abs(observed) - 1e-10).mean(0),
            "omit_min": omit.min(0),
            "omit_max": omit.max(0),
            "n_external": len(m),
        }
    )


def table(values):
    inp = values.pivot(
        index=["library", "sample", "study", "group", "sex", "day", "cells", "common"],
        columns="gene",
        values="count",
    ).reset_index()
    return inp[inp.cells >= 10].copy()


def select(units, label):
    f = units[units.group.eq(label)].copy()
    d = pd.concat([f[f["sample"] == q].sort_values("library") for q in ORDER], ignore_index=True)
    m = f[f.study == MOUSE].copy()
    return d, m


def estimates():
    all_units = loadtab("context_rates")
    order = loadtab("skin_units").query("lineage=='all'")
    libs = [s for k in ORDER for s in sorted(order.library[order["sample"] == k])]
    atlas = pd.DataFrame(readj(before("provenance"))["layer_counts"])
    ext = loadtab("validation_rates").rename(columns={"gsm": "library"})
    ext["sample"] = "unwounded"
    ext.loc[ext.day > 0, "sample"] = "wound"
    units = table(ext[ext.gene.isin(TARGETS)])
    rows = []
    record = []
    for method in ["atlas", "total", "independent", "both"]:
        for group in CORE:
            if method in ["atlas", "total"]:
                f = atlas[atlas.source.ne("matrix" if method == "atlas" else "layers/spliced")]
                a = (
                    f[f.lineage.eq(group)]
                    .set_index("sub_sample")
                    .loc[libs]
                    .reset_index()
                    .rename(columns={"sub_sample": "library"})
                )
                a["sample"] = a.library.map(dict(zip(order.library, order["sample"], strict=True)))
                a["study"] = a.library.str.rsplit("_", n=1).str[-1]
                a["group"] = group
                a["day"] = a["sample"].map(dict(zip(ORDER, [0, 4, 0, 7], strict=True)))
                a["sex"] = "unmodeled"
                b = units[(units.study == MOUSE) & (units.group == group)]
                c = units[(units.study == POOLED) & (units.group == group)]
            else:
                if group not in ["Fibroblast", "Myeloid"]:
                    continue
                q = table(all_units[all_units.rule == method])
                a, b = select(q, group)
                c = q[(q.study == POOLED) & (q.group == group)]
            for offset in [0.5, 0.1, 1] if method == "atlas" else [0.5]:
                if len(a) != 11:
                    continue
                r = randomized(a, b, values(a, offset), values(b, offset))
                if r is not None:
                    rows.append(r.assign(lineage=group, method=method, offset=offset))
            t = pd.concat([a, b, c], ignore_index=True)
            t = t[
                ["library", "sample", "study", "sex", "day", "group", "cells", "common", *TARGETS]
            ].copy()
            for k, v in PAIRS:
                t[k + "/" + v] = (t[k] + 0.5) / (t[v] + 0.5)
            record.append(t.assign(method=method))
    combined = pd.concat(rows, ignore_index=True)
    for k in ["atlas", "total"]:
        use = (combined.method == k) & (combined.offset == 0.5)
        require(use.sum() == 24, "Family has changed")
        combined.loc[use, "q"] = bh(combined.p[use])
    return combined, pd.concat(record, ignore_index=True)


def subtype():
    p = loadtab("skin_groups").rename(
        columns={"leiden_sub": "subtype", "sub_sample": "library", "n": "cells"}
    )
    with np.load(WORK / "skin_bulk.npz") as z:
        ix = pd.Index(z["genes"]).get_indexer(TARGETS)
        require((ix >= 0).all(), "Missing targets")
        p[TARGETS] = z["counts"][:, ix]
    t = p[p.lineage.eq("Fibroblast")]
    rows = []
    for left, right in [(ORDER[0], ORDER[1]), (ORDER[2], ORDER[3]), ("LW FIB PWD18", "LW REG PWD18")]:
        use = t[t["sample"].isin([left, right])]
        for s, a in use.groupby("subtype"):
            ok = a.library.nunique() == use.library.nunique() and a.cells.min() >= 10
            if not ok:
                continue
            for n, d in PAIRS:
                result = {
                    "gene": n + "/" + d,
                    "control": left,
                    "case": right,
                    "subtype": s,
                    "n": a.cells.sum(),
                }
                for k, label in [(left, "a"), (right, "b")]:
                    z = a[a["sample"].eq(k)]
                    result[label + "_cells"] = z.cells.sum()
                    result[label + "_mean"] = np.log2((z[n] + 0.5) / (z[d] + 0.5)).mean()
                    result[label + "_numerator"] = z[n].sum()
                    result[label + "_denominator"] = z[d].sum()
                rows.append(result | {"delta": result["b_mean"] - result["a_mean"]})
    return pd.DataFrame(rows)


def reference_genes():
    meta = loadtab("skin_units")
    names = [*TARGETS, *REFS]
    with np.load(WORK / "skin_units.npz") as z:
        ix = pd.Index(z["genes"]).get_indexer(names)
        require(z["common"][ix].all(), "Controls unsupported")
        x = np.log2(1 + z["counts"][:, ix] * 1e6 / meta.common.to_numpy()[:, None])
    m, g, y = profiles()
    ext = g.get_indexer(names)
    require((ext >= 0).all(), "Absent control")
    rows = []
    for group in CORE:
        a = meta[meta.lineage.eq(group)]
        b = m[m.group.eq(group) & m.study.eq(MOUSE) & m.cells.ge(10)]
        w = allocations(b.sex.to_numpy(), b.day.to_numpy())
        contrasts = {}
        for i, k in enumerate(["H20", "P20"]):
            v = [x[a.index[a["sample"] == s]].mean(0) for s in ORDER[2 * i : 2 * i + 2]]
            contrasts[k] = v[1] - v[0]
        contrasts[MOUSE] = w[0] @ y[b.index][:, ext]
        for key, v in contrasts.items():
            for j, name in enumerate(names):
                rows.append(
                    {
                        "lineage": group,
                        "study": key,
                        "gene": name,
                        "delta": v[j],
                        "relative": v[j] - np.median(v[3:]),
                        "reference_median": np.median(v[3:]),
                        "reference_min": v[3:].min(),
                        "reference_max": v[3:].max(),
                    }
                )
    return pd.DataFrame(rows)


def main():
    deps = [before(k) for k in ["skin", "papilla", "context", "external_repair", "replicate"]]
    test, libs = estimates()
    sub = subtype()
    refs = reference_genes()
    print(test.query("method=='atlas' & offset==0.5").sort_values("p").round(4).to_string(index=False))
    print(sub.query('gene=="Rhoq/Cdc42"')[["case", "subtype", "n", "delta"]].round(3))
    print(refs.query('lineage=="Fibroblast" and gene in @TARGETS').round(3))
    finish(
        "balance",
        [
            tab("balance_tests", test),
            tab("balance_libraries", libs),
            tab("balance_subtypes", sub),
            tab("balance_controls", refs),
        ],
        [
            Path(__file__),
            HERE / "balance_plan.json",
            HERE / "external_repair.py",
            HERE / "skin.py",
            HERE / "replicate.py",
            *deps,
        ],
        references=REFS,
        family=24,
    )


if __name__ == "__main__":
    main()
