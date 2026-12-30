"""Additional post hoc controls following the chromosome screen.

External lineage controls are other RNA assignments in the same sections.
A difference of two relative changes cannot establish DNA copy number.
"""

import numpy as np
import pandas as pd

from arborst.common import require

from .common import DEST
from .context import read
from .references import F
from .screen import contrast


def parent(sample):
    d = pd.read_csv(DEST.parent / sample / "genes.tsv", sep="\t", float_precision="round_trip")
    require(not d.duplicated(["group", "gene"]).any(), "Duplicate expression key")
    return d.set_index(["group", "gene"])


def panel_controls(parents):
    """Use genes supported in tumor and the selected control. All gates and both masks are excluded."""
    loc = read("loci").set_index("gene")
    c = read("tumor_catalog").set_index("id")
    cycle = c.loc["R-MMU-1640170", "panel_genes"].split()
    tumor = read("tumor_genes").set_index("gene")
    balanced = read("tumor_rates").set_index("gene")
    t = tumor[tumor.supported & tumor.index.isin(loc.index)].copy()
    t["chr"] = loc.loc[t.index, "chrom"]
    t["strict"] = ~(t.targeted | t.index.isin(cycle + F["triggers"]))
    t["matched"] = contrast(balanced.separate_s, balanced.separate_r)
    rows = []
    for lineage in ["myeloid", "endothelial", "stromal"]:
        a, b = [d.loc[lineage].loc[t.index] for d in parents]
        working = t[(a["count"] + b["count"]) >= 50].copy()
        working["diff"] = t.main_log2 - contrast(a.rate, b.rate)
        working["equal_diff"] = t.equal_log2 - contrast(a.equal_cell, b.equal_cell)
        for chrom, frame in working.groupby("chr"):
            if len(frame) < 25:
                continue
            strict = frame[frame.strict]
            rows.append(
                {
                    "chromosome": chrom,
                    "control": lineage,
                    "n": len(frame),
                    "median": frame["diff"].median(),
                    "up": int((frame["diff"] > 0).sum()),
                    "equal": frame["equal_diff"].median(),
                    "strict_n": len(strict),
                    "strict_median": strict["diff"].median(),
                    "tumor_matched": frame["matched"].median(),
                }
            )
    ans = pd.DataFrame(rows)
    ref = read("difference_chrom")
    for item in ans.loc[ans.control == "myeloid"].itertuples():
        row = ref[ref.region == item.chromosome].iloc[0]
        require(
            row.n == item.n
            and np.allclose(
                [row["median"], row.strict_median, row.equal],
                [item.median, item.strict_median, item.equal],
            ),
            "Host contrast",
        )
    return ans


def origin_diagnostic(genes, markers):
    """Chromosome-centering diagnostic, leaving the specified genes out of their comparison pool."""
    loc = read("loci").set_index("gene").chrom.to_dict()
    g = genes.set_index("gene")
    by_chrom = g[g.supported].copy()
    by_chrom["chr"] = by_chrom.index.map(loc)
    rows = []
    for key, members in markers.items():
        z = by_chrom[~by_chrom.index.isin(members)].groupby("chr").main_log2.agg(["size", "median"])
        z = z[z["size"] >= 30]["median"]
        kept = sorted(k for k in members if loc.get(k) in z.index)
        if not kept:
            continue
        a = np.array([g.loc[k, "main_log2"] for k in kept])
        b = np.array([z.loc[loc[k]] for k in kept])
        rows.append(
            {
                "set": key,
                "n": len(kept),
                "raw": np.median(a),
                "centered": np.median(a - b),
                "centered_up": int((a > b).sum()),
            }
        )
    return pd.DataFrame(rows)
