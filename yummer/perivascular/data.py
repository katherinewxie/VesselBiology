"""Assemble RNA counts and states. Keep inclusive T markers as in the earlier comparison."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from arborst.common import readj, require

from ..response.base import MODULES, columns, matrix, readouts, sign
from ..tumor.matrices import M
from .base import HERE, PLAN, RESPONSE, RWORK, cells, load_dist

TARGETS = {k: t.split() for k, t in PLAN["targets"].items()}
PANELS = {k: MODULES.get(k, [k]) for k in sorted(set().union(*TARGETS.values()))}
INCIDENCE = {
    "tumor": ["division", "IFN", "joint", "Igf2bp1", "Ccl2", "Cd274", "glycolysis_hypoxia"],
    "myeloid": ["Ccr2", "Arg1", "Mrc1", "chemo_T", "IFN", "Cd274", "Ccl2"],
    "has_T": ["CD8", "Ifng", "Gzmb", "Pdcd1", "Cxcr3"],
}
for names in INCIDENCE.values():
    for k in names:
        if k != "joint":
            PANELS.setdefault(k, MODULES.get(k, [k]))
LABELS = [
    "tumor",
    "has_T",
    "CD8_T",
    "T",
    "myeloid",
    "CCR2_M",
    "has_myeloid",
    "stromal",
    "endothelial",
    "mixed",
    "NK",
    "B",
    "T_noM",
    "T_M",
    "T_all_CD8",
    "T_guard",
    "myeloid_guard",
    "tumor_guard",
    "IFN_cycle",
    "Igf2bp1_tumor",
]
FACTORS = {"pct": 100, "fraction": 100, "density": 1e6, "RNA": 1e4}


@dataclass
class Data:
    c: pd.DataFrame
    d: dict
    reads: dict
    pos: dict
    genes: pd.Index
    x: object
    sources: list
    cache: list

    def groups(self, method="main"):
        c, p = self.c, self.pos
        label = c.group if method == "main" else c[method]
        g = {
            k: label.eq(k).to_numpy()
            for k in ["tumor", "T", "myeloid", "stromal", "endothelial", "mixed", "B", "NK"]
        }
        g["has_T"] = c.has_T.to_numpy() if method == "main" else g["T"]
        g["has_myeloid"] = c.has_myeloid.to_numpy() if method == "main" else g["myeloid"]
        g.update(
            all=np.ones(len(c), bool),
            CD8_T=g["has_T"] & p["CD8"],
            CCR2_M=g["myeloid"] & p["Ccr2"],
            T_noM=g["has_T"] & ~g["has_myeloid"],
            T_M=g["has_T"] & g["has_myeloid"],
            T_all_CD8=p["CD8"],
            T_guard=c.guard.eq("T").to_numpy(),
            myeloid_guard=c.guard.eq("myeloid").to_numpy(),
            tumor_guard=c.guard.eq("tumor").to_numpy(),
            IFN_cycle=g["tumor"] & p["joint"],
            Igf2bp1_tumor=g["tumor"] & p["Igf2bp1"],
        )
        return g

    def counts(self, method="main"):
        g = self.groups(method)
        counts = {
            "segment": g["all"],
            "genic": self.c.depth.to_numpy(),
            **{label: g[label] for label in LABELS},
        }
        definitions = {}
        for label in ["segment", *LABELS]:
            definitions[("all", label, "density")] = (label, "area", "segment")
            if label != "segment":
                definitions[("all", label, "fraction")] = (label, "segment", "segment")
        for label, names in TARGETS.items():
            den = label + "_depth"
            counts[den] = self.c.depth.to_numpy() * g[label]
            for mark in names:
                key = f"{label}_{mark}_molecules"
                counts[key] = self.reads[mark] * g[label]
                definitions[(label, mark, "RNA")] = (key, den, "segment" if label == "all" else label)
            for mark in INCIDENCE.get(label, []):
                key = f"{label}_{mark}_positive"
                counts[key] = self.pos[mark] & g[label]
                definitions[(label, mark, "pct")] = (key, label, label)
        return pd.DataFrame(counts, dtype="i8"), definitions


def load(name):
    c = cells(name)
    d, f = load_dist(name, c)
    x, obs, genes = matrix(name)
    require(c.cell_id.equals(obs.cell_id), "Changed RNA order")
    files = [M / name / k for k in ("rna.npz", "obs.parquet", "receipt.json")]
    audit = readj(RESPONSE / "audit.json")["inputs"]
    require(all(audit.get(k) == v for k, v in sign(files).items()), "RNA cache differs")
    counts, hit = readouts(x, genes, PANELS)
    m = {k: counts[:, j].astype("i8") for j, k in enumerate(PANELS)}
    p = {
        k: (
            (m[k] >= 3) & (hit[:, j] >= 2)
            if k in ("IFN", "division", "glycolysis_hypoxia")
            else m[k] > 0
        )
        for j, k in enumerate(PANELS)
    }
    p["joint"] = p["IFN"] & p["division"]
    exclude = sorted(set().union(*PANELS.values()))
    c["background"] = c.depth.to_numpy() - np.asarray(x[:, columns(genes, exclude)].sum(1)).ravel()
    require(np.all(c.background >= 0), "Negative background")
    sources = [
        HERE / "data.py",
        f,
        HERE.parent / "response/plan.json",
        HERE.parent / "response/base.py",
        HERE.parent / "tumor/matrices.py",
        RESPONSE / "audit.json",
    ]
    return Data(
        c,
        d,
        m,
        p,
        genes,
        x,
        sources,
        files + [RWORK / name / "cells.parquet", RWORK / "refcheck" / name / "calls.npz"],
    )


def sensitivities(data):
    c = data.c
    region = c.region.to_numpy()
    for v in data.d:
        if v != "id":
            yield v, v, "main", "main", region
    for name, mask, area in (
        ("interior", c.inner, "inner100"),
        ("mask35", c.alternate, "panel_b"),
        ("no_blood", c.region & ~c.source & ~c.has_endothelial, "main"),
        ("nonvascular", c.region & ~c.source & ~c.has_endothelial & ~c.ambiguous, "main"),
        ("no_strip", c.no_strip, "main"),
    ):
        yield name, "base", area, "main", mask.to_numpy()
    for rule in ("guard", "tight", "loose", "panel_b"):
        yield "cell_" + rule, "base", "main", rule, region
