"""Contrast IFN-marker states while keeping test genes out of the depth covariate."""

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, readtsv, require, tsv

from ..core import ROOT
from .base import (
    BASE,
    HERE,
    MODULES,
    WORK,
    M,
    columns,
    finish,
    load_cells,
    matrix,
    previous,
    sample,
    sign,
)
from .location import guarded, paired

CONFIG = HERE / "within.json"
P = readj(CONFIG)


def standardized(flag, keys, y, block):
    """Use common strata and aggregate their contributions to larger spatial blocks."""
    _, ids = np.unique(keys, axis=0, return_inverse=True)
    ids = ids.ravel()
    total = np.bincount(ids)
    n1 = np.bincount(ids[flag], minlength=len(total))
    n0 = total - n1
    use = ((n1 > 0) & (n0 > 0))[ids]
    m, h = flag[use], ids[use]
    require(np.any(use), "No matched cells")
    w = np.where(m, n0[h], n1[h]) / total[h]
    a = w[m].sum()
    require(np.isclose(a, w[~m].sum()), "Weights differ")
    z = y[use]
    first, second = (w[m] @ z[m]) / a, (w[~m] @ z[~m]) / a
    _, b = np.unique(block[use], axis=0, return_inverse=True)
    b = b.ravel()
    weight = np.bincount(b[m], weights=w[m], minlength=b.max() + 1)
    require(
        np.allclose(weight, np.bincount(b[~m], weights=w[~m], minlength=len(weight)))
        and len(weight) > 1,
        "Stratum crosses a block",
    )
    diff = np.zeros((len(weight), y.shape[1]))
    np.add.at(diff, b, z * np.where(m, w, -w)[:, None])
    skip = (diff.sum(axis=0) - diff) / (a - weight[:, None])
    # Reconcile the signed weights and all readouts with the original matching helper.
    q = paired(flag, ids, y, np.arange(len(y)))
    require(
        np.allclose(q["first"], first)
        and np.allclose(q["second"], second)
        and np.allclose(diff.sum(axis=0) / a, first - second)
        and len(weight) > 1,
        "Calculation mismatch",
    )
    return {
        "n1": int(m.sum()),
        "n0": int((~m).sum()),
        "strata": int(((n1 > 0) & (n0 > 0)).sum()),
        "blocks": len(weight),
        "first": first,
        "second": second,
        "delta": first - second,
        "min_omit": skip.min(0),
        "max_omit": skip.max(0),
    }


def analyze(name):
    record = BASE / "verification.json"
    stamp = previous(record)
    require(stamp["study"] == "yummer-response-1", "Changed comparison")
    c = load_cells(name)
    ref, ref_paths = guarded(name, c)
    x, obs, g = matrix(name)
    require(c.cell_id.equals(obs.cell_id), "Changed order")
    sources = [
        *ref_paths,
        WORK / name / "cells.parquet",
        HERE / "location.py",
        HERE / "base.py",
        ROOT / "yummer/tumor/matrices.py",
        *[M / name / k for k in ("obs.parquet", "rna.npz", "receipt.json")],
    ]
    primary = readj(BASE / "audit.json")["inputs"]
    require(all(primary.get(k) == v for k, v in sign(sources).items()), "Changed primary inputs")
    use = c.region.to_numpy() & (c.group.to_numpy() == "tumor")
    c = c.loc[use]
    ref = ref[use]
    x = x[use]
    gamma = readtsv(BASE / "stim_members.tsv").query("cutoff==2 and list=='gamma'").gene.tolist()
    features = {
        **{k: MODULES[k] for k in ("IFN", "division", "synthesis")},
        **{k: [k] for k in ["Ccl2", "Ccl7", "Cd274", "Igf2bp1"]},
        "gamma": gamma,
    }
    omitted = [k for names in features.values() for k in names]
    require(len(gamma) == 57 and len(set(omitted)) == len(omitted), "Overlapping programs")
    values = {}
    for k, genes in features.items():
        data = x[:, columns(g, genes)].toarray()
        values[k] = data.sum(axis=1)
        if k in ("IFN", "division"):
            values[k + "_genes"] = np.count_nonzero(data, axis=1)
    base = c.depth.to_numpy() - sum(values[k] for k in features)
    require(
        np.array_equal(base, np.asarray(x[:, ~g.isin(omitted)].sum(axis=1)).ravel()), "Background counts"
    )
    flag = (values["IFN"] >= 3) & (values["IFN_genes"] >= 2)
    cycle = (values["division"] >= 3) & (values["division_genes"] >= 2)
    check = readtsv(BASE / "overlap.tsv").query("sample==@name and group=='tumor' and depth==0").iloc[0]
    require(
        (len(c), flag.sum(), cycle.sum(), (flag & cycle).sum())
        == (check.n, check.interferon, check.division, check.both),
        "Joint markers changed",
    )
    xy = c[["x_um", "y_um"]].to_numpy()
    area = np.digitize(c.area_um2, P["area_bins_um2"])
    block = (xy // P["macro_um"]).astype(int)
    readouts = {
        "background": base,
        "area_um2": c.area_um2.to_numpy(),
        "division_pct": cycle.astype(float) * 100,
        **{k: values[k] for k in features},
    }
    y = np.column_stack(list(readouts.values()))
    rows = []
    for rule, (size, depth) in P["settings"].items():
        valid = base >= P["background_min"]
        label = flag
        if rule == "strict":
            label = (values["IFN"] >= 5) & (values["IFN_genes"] >= 3)
            valid &= label | (values["IFN"] == 0)
        if rule == "concordant":
            valid &= ref == "tumor"
        indices = np.column_stack([xy // size, area, base // depth]).astype(int)
        z = standardized(label[valid], indices[valid], y[valid], block[valid])
        for i, key in enumerate(readouts):
            rows.append(
                {
                    "sample": name,
                    "rule": rule,
                    "marker": key,
                    "eligible": int(valid.sum()),
                    **{k: v[i] if isinstance(v, np.ndarray) else v for k, v in z.items()},
                }
            )
    frame = pd.DataFrame(rows)
    table = BASE / name / "within.tsv"
    tsv(frame, table)
    finish(
        BASE / name / "within.json",
        [table],
        [
            record,
            CONFIG,
            Path(__file__),
            ROOT / "yummer/tumor/matrices.py",
            HERE / "base.py",
            HERE / "location.py",
        ],
        study=P["study"],
        sample=name,
        inputs_in_primary_audit=sign(sources),
        excluded=len(omitted),
    )
    print(frame[frame.rule == "primary"].round(5).to_string(index=False))


if __name__ == "__main__":
    analyze(sample())
