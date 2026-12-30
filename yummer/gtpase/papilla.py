"""Check what the supplied DP label contains using fixed, independent sorted-cell markers."""

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require

from .base import COMPARISONS, HERE, TARGETS, before, bh, div, finish, loadtab, tab
from .common_matrix import load_counts
from .skin import randomization

DP = "Dermal papilla"
ORDER = [s for pair in COMPARISONS[:2] for s in pair]
VALIDATE = {
    "papilla": "Igfbp3 Bmp4 Lef1 Sox2 Corin Alpl Rspo3 Hhip",
    "sheath": "Acta2 Tagln Lrrc15 Tnmd Col11a1 Dpep1 Ccdc80 Col12a1",
    "vascular": "Cdh5 Pecam1 Tek Egfl7 Kdr Plvap Ecscr Esam",
    "mural": "Rgs5 Kcnj8 Abcc9 Mcam Notch3 Cspg4",
    "immune": "Ptprc Lyz2 Cd3e Cd68 Cd79a Nkg7",
    "matrix": "Dcn Col1a1 Col1a2 Lum Pdgfra",
}
STATES = ["DP only", "DS only", "both", "neither"]


def panels():
    refs = loadtab("sorted_signatures")
    sets = {k: b.gene.tolist() for k, b in refs.groupby("class_name")}
    require(
        all(len(v) == 24 for v in sets.values()) and not set(TARGETS) & set(refs.gene),
        "Signature changed",
    )
    return sets | {k: v.split() for k, v in VALIDATE.items()}


def evidence(x, g, ref):
    out = {}
    for k, genes in ref.items():
        sel = g.get_indexer(genes)
        require((sel >= 0).sum() >= min(len(genes), 4), "Too few genes")
        m = x[:, sel[sel >= 0]]
        out[k] = m.getnnz(axis=1)
        out[k + "_RNA"] = np.asarray(m.sum(1)).ravel().astype("i8")
    return pd.DataFrame(out)


def split_states(score, k, dp="DP", ds="DS"):
    a = (score[dp] >= k).to_numpy()
    b = (score[ds] >= k).to_numpy()
    return np.select([a & ~b, b & ~a, b], STATES[:3], STATES[3])


def marker_summary(c, g, x):
    keep = c.lineage.isin([DP, "Fibroblast", "Pericyte", "Endothelial"]) & c["sample"].isin(ORDER)
    c = c.loc[keep].reset_index(drop=True)
    x = x[keep.to_numpy()]
    ref = panels()
    ev = evidence(x, g, ref)
    var = pd.Index(
        list(
            dict.fromkeys(
                [
                    *TARGETS,
                    *[k for k in (VALIDATE["papilla"] + " " + VALIDATE["sheath"]).split() if k in g],
                ]
            )
        )
    )
    values = x[:, g.get_indexer(var)].toarray()
    total = c.common.to_numpy()
    out = []
    controls = []
    states = []
    for group, ii in c.groupby(["sample", "sub_sample", "lineage"], observed=True).indices.items():
        sample, sub, lineage = group
        row = {
            "sample": sample,
            "library": sub,
            "lineage": lineage,
            "n": len(ii),
            "total": total[ii].sum(),
        }
        for k in ref:
            row[k + "_pct"] = 100 * (ev[k].to_numpy()[ii] >= 2).mean()
            row[k + "_cpm"] = 1e6 * ev[k + "_RNA"].to_numpy()[ii].sum() / row["total"]
        out.append(row)
    dp = c.lineage.eq(DP).to_numpy()
    clean = (ev[["vascular", "immune", "mural"]].max(axis=1) < 2).to_numpy()
    for k in [1, 2, 3, 4, 5]:
        for source in ["sorted", "prior"]:
            dsref = ("DP", "DS") if source == "sorted" else ("papilla", "sheath")
            state = split_states(ev, k, *dsref)
            for sample in ORDER:
                chosen = dp & (c["sample"] == sample).to_numpy()
                for name in STATES:
                    take = chosen & (state == name)
                    y = values[take, :3].sum(0)
                    for j, gene in enumerate(TARGETS):
                        states.append(
                            {
                                "source": source,
                                "threshold": k,
                                "sample": sample,
                                "state": name,
                                "gene": gene,
                                "cells": take.sum(),
                                "total": total[take].sum(),
                                "count": y[j],
                                "pct": 100 * take.sum() / chosen.sum(),
                                "cpm": div(y[j], total[take].sum(), 1e6).item(),
                            }
                        )
    for lib, ii in c.groupby("sub_sample", observed=True).indices.items():
        sample = c["sample"].iloc[ii[0]]
        tests = {
            "all": dp,
            "no_other": dp & clean,
            "strict_qc": dp & clean & c.qc.to_numpy(),
            "papilla2": dp & clean & (ev.DP >= 2).to_numpy(),
            "sheath2": dp & clean & (ev.DS >= 2).to_numpy(),
            "sheath_low": dp & clean & (ev.DS < 2).to_numpy(),
            "papilla_only": dp & clean & (split_states(ev, 2) == "DP only"),
            "fibroblast": c.lineage.eq("Fibroblast").to_numpy(),
            "fibroblast_or_DP": c.lineage.isin([DP, "Fibroblast"]).to_numpy(),
        }
        for test, m in tests.items():
            ix = ii[m[ii]]
            counts = values[ix].sum(0)
            for j, gene in enumerate(var):
                controls.append(
                    {
                        "library": lib,
                        "sample": sample,
                        "test": test,
                        "gene": gene,
                        "cells": len(ix),
                        "total": total[ix].sum(),
                        "count": counts[j],
                        "positive": (values[ix, j] > 0).sum(),
                        "cpm": div(counts[j], total[ix].sum(), 1e6).item(),
                    }
                )
    return pd.DataFrame(out), pd.DataFrame(controls), pd.DataFrame(states)


def match_states(frame):
    rows = []
    for (source, k, gene), data in frame.groupby(["source", "threshold", "gene"]):
        for a, b in COMPARISONS[:2]:
            s, t = [data[data["sample"].eq(q)].set_index("state") for q in (a, b)]
            good = (s.cells >= 10) & (t.cells >= 10)
            if not good.any():
                continue
            w = (s.total * t.total / (s.total + t.total)).where(good, 0).fillna(0)
            w = w / w.sum()
            row = {
                "source": source,
                "k": k,
                "gene": gene,
                "control": a,
                "case": b,
                "support": int(good.sum()),
            }
            for key, p in zip(["s", "t"], [s, t], strict=True):
                row[key + "_cells"] = p.cells[good].sum()
                row[key + "_coverage"] = p.total[good].sum() / p.total.sum()
                row[key + "_cpm"] = 1e6 * p["count"].sum() / p.total.sum()
                row[key + "_overlap"] = 1e6 * p["count"][good].sum() / p.total[good].sum()
                row[key + "_matched"] = (w[good] * p.cpm[good]).sum()
            rows.append(row)
    return pd.DataFrame(rows)


def variants(provenance):
    layers = pd.DataFrame(readj(provenance)["layer_counts"])
    order = loadtab("skin_units").query('lineage=="all"')
    libs = [s for k in ORDER for s in sorted(order.library[order["sample"] == k])]
    early = loadtab("skin_early")
    rows = []
    for total in [False, True]:
        for scale in ["common", "raw"]:
            f = layers[layers.source != "layers/spliced" if total else layers.source != "matrix"]
            out = []
            for label, t in early.groupby("lineage", sort=False):
                a = f[f.lineage.eq(label)].set_index("sub_sample").loc[libs]
                require(
                    len(a) == 11 and min(a.cells) >= 20 and list(t.gene) == TARGETS, "Replicate error"
                )
                vals = a[TARGETS].to_numpy() * 1e6 / a[scale].to_numpy()[:, None]
                r = randomization(np.log2(vals + 1))
                for j, gene in enumerate(TARGETS):
                    out.append(
                        dict(
                            lineage=label,
                            gene=gene,
                            source="matrix" if total else "spliced",
                            denominator=scale,
                            **{k: v[j] for k, v in r.items()},
                        )
                    )
            df = pd.DataFrame(out)
            df["q"] = bh(df.p)
            if scale == "common" and not total:
                for k in ["d4", "d7", "combined", "p", "q", "omit_low", "omit_high"]:
                    require(np.allclose(early[k], df[k]), "Public replay mismatch")
            rows.append(df)
    return pd.concat(rows, ignore_index=True)


def main():
    paths = [before(k) for k in ["references", "skin", "provenance", "common_matrix"]]
    require(readj(paths[2])["n_differences"] == 0, "Public counts")
    sensitivity = variants(paths[2])
    x, c, g = load_counts()
    keys, checks, states = marker_summary(c, g, x)
    matched = match_states(states)
    print(sensitivity.query("lineage=='Dermal papilla' & gene=='Rhoj'").round(3).to_string(index=False))
    print(
        keys[keys.lineage.eq(DP)][
            [
                "library",
                "n",
                "DP_pct",
                "DS_pct",
                "papilla_pct",
                "sheath_pct",
                "vascular_pct",
                "mural_pct",
            ]
        ]
        .round(1)
        .to_string(index=False)
    )
    print(states.query("source=='sorted' & gene=='Rhoj' & threshold==2").round(2).to_string(index=False))
    print(matched.query("gene=='Rhoj'").round(2).to_string(index=False))
    files = [
        tab("skin_replay", sensitivity),
        tab("papilla_markers", keys),
        tab("papilla_checks", checks),
        tab("papilla_states", states),
        tab("papilla_matched", matched),
    ]
    finish(
        "papilla",
        files,
        [Path(__file__), HERE / "followup.json", HERE / "skin.py", HERE / "common_matrix.py", *paths],
        selected={k: [s for s in v if s in g] for k, v in panels().items()},
    )


if __name__ == "__main__":
    main()
