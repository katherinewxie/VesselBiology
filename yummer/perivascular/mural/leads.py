"""Post hoc source check of Igfbp3, Serpine2 and Robo1 nominated by the raw RNA gradient analysis.

Predefine a disjoint partition for source accounting. First identify any blood call
or other endothelial gate. Split the rest into mural, mural and stromal jointly,
stromal alone, pure tumor-like, pure myeloid and the remaining cells. Secondary
overlapping clean and inclusive groups must never be summed with this partition.
"""

import numpy as np
import pandas as pd

from arborst.common import require, tsv

from ...response.base import finish, matrix, sample
from .base import HERE, SAVE, WORK, groups, ratio, stage

GENES = [
    "Igfbp3",
    "Serpine2",
    "Robo1",
    "Aplnr",
    "Apln",
    "Slit1",
    "Slit2",
    "Slit3",
    "Robo2",
    "Cxcl9",
    "Cxcl10",
    "Ccl2",
    "Ccl7",
    "Cxcl12",
    "Angpt1",
    "Pdgfb",
    "Vegfa",
    "Kcnj8",
    "Abcc9",
    "Pdgfrb",
]
EXCLUSIVE = [
    "blood",
    "endothelial_other",
    "mural_without_fibro",
    "both",
    "fibro_without_mural",
    "tumor_rest",
    "myeloid_rest",
    "remaining",
]


def source(c):
    exclusive = np.select(
        [c.blood, c.has_endothelial, c.mural & ~c.fibro, c.mural & c.fibro, c.fibro, c.tumor, c.myeloid],
        EXCLUSIVE[:-1],
        EXCLUSIVE[-1],
    )
    output = {group: exclusive == group for group in EXCLUSIVE}
    require(np.all(np.column_stack(list(output.values())).sum(1) == 1), "Overlapping source bins")
    output.update(
        {
            k: c[k].to_numpy()
            for k in [
                "all",
                "eligible",
                "mural",
                "channel",
                "fibro",
                "clean_mural",
                "clean_fibro",
                "mural_only",
                "fibro_only",
                "contractile",
                "tumor",
                "myeloid",
            ]
            if k not in EXCLUSIVE
        }
    )
    output["neither"] = (c.eligible & ~c.mural & ~c.fibro).to_numpy()
    output["eligible_nonmural"] = (c.eligible & ~c.mural).to_numpy()
    output["all_nonmural"] = (~c.mural).to_numpy()
    output["all_nonblood"] = (~c.blood).to_numpy()
    output["eligible_nonfibro"] = (c.eligible & ~c.fibro).to_numpy()
    return output


def run(name):
    c, _ = stage(name)
    x, obs, g = matrix(name)
    require(np.array_equal(c.cell_id, obs.cell_id) and set(GENES) <= set(g), "Lead source ordering")
    y = x[:, g.get_indexer(GENES)].toarray()
    outside = c.region.to_numpy()
    den = c.depth.to_numpy()
    rows = []
    labels = source(c)
    for band, active in groups(c.wall_um.to_numpy()).items():
        pool = active & outside
        totals = y[pool].sum(0)
        genic = den[pool].sum()
        require(
            np.array_equal(sum(y[pool & labels[k]].sum(0) for k in EXCLUSIVE), totals),
            "Missing source counts",
        )
        for group, keep in labels.items():
            sel = pool & keep
            counts = y[sel]
            n = int(sel.sum())
            lib = int(den[sel].sum())
            num = counts.sum(0)
            detected = (counts > 0).sum(0)
            for j, k in enumerate(GENES):
                rows.append(
                    {
                        "sample": name,
                        "group": group,
                        "partition": group in EXCLUSIVE,
                        "band": band,
                        "gene": k,
                        "n": n,
                        "library": lib,
                        "count": int(num[j]),
                        "detected": int(detected[j]),
                        "rate": ratio(num[j], lib, 1e4),
                        "per_cell": ratio(num[j], n),
                        "total": int(totals[j]),
                        "total_library": int(genic),
                        "share_pct": ratio(num[j], totals[j], 100),
                        "contribution": ratio(num[j], genic, 1e4),
                    }
                )
    frame = pd.DataFrame(rows)
    tsv(frame, SAVE / name / "leads.tsv")
    finish(
        WORK / name / "leads.json",
        [SAVE / name / "leads.tsv"],
        [HERE / "leads.py", HERE / "base.py", HERE / "plan.json", WORK / name / "measured.json"],
    )
    print(
        name,
        frame.query(
            "band=='near' and gene in ['Igfbp3','Serpine2','Robo1'] and group in ('all','blood','mural','clean_mural','fibro','tumor','myeloid')"
        )[["gene", "group", "n", "count", "rate", "share_pct"]]
        .round(3)
        .to_string(index=False),
    )


if __name__ == "__main__":
    run(sample())
