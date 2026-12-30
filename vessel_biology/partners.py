"""Which neighbors share stretches of wall with T cells? Q1's measure for every cell type, with its controls. Added after the first results, see AMENDMENT3.md.

python -m vessel_biology.partners atlas|ssc     writes outputs/vessel_biology/<cohort>/partners.{json,tsv}
"""
import json
import sys

import pandas as pd

from . import analyze as AN
from .controls import REPEATS, by_donor, few, read
from .data import OUT
from .zones import epithelium

KINDS = ["DC", "Mac", "Mast", "F1", "F2", "F3", "Pericyte", "SMC", "LEC"]


def main(cohort):
    col = "type"
    walls = read(cohort)
    epi = epithelium(walls[0], col)
    sets = {"walls": walls, "centers": read(cohort, "centers")} | {f"moved{n}": read(cohort, f"moved{n}") for n in range(REPEATS)}
    q = {}
    for k in KINDS:
        arcs = {n: AN.on_arcs(C, V, A, k) for n, (C, V, A) in sets.items()}
        q[k, "walls"] = by_donor(arcs["walls"])
        q[k, "one to three T cells"] = by_donor(few(arcs["walls"]))
        C, V, A = walls
        q[k, "cells over 30 um from epithelium"] = by_donor(AN.on_arcs(C[epi > 30], V, A, k))
        q[k, "RNA labels"] = by_donor(AN.on_arcs(C, V, A, k, types="rna_type"))
        q[k, "centers"] = by_donor(arcs["centers"])
        q[k, "moved"] = by_donor(pd.concat([arcs[f"moved{n}"].assign(unit=lambda a: f"{n}:" + a.unit) for n in range(REPEATS)]))
        q[k, "moved, one to three T cells"] = by_donor(few(pd.concat([arcs[f"moved{n}"].assign(unit=lambda a: f"{n}:" + a.unit) for n in range(REPEATS)])))
    s = {f"{k}: {n}": AN.summarize(x.log2_cells) for (k, n), x in q.items()}
    for k in KINDS:
        s[f"{k}: walls - moved"] = AN.summarize(q[k, "walls"].log2_cells - q[k, "moved"].log2_cells)
        s[f"{k}: walls - moved, one to three T cells"] = AN.summarize(q[k, "one to three T cells"].log2_cells - q[k, "moved, one to three T cells"].log2_cells)
    pd.concat(q, names=["partner", "variant", "donor"]).reset_index().to_csv(OUT / cohort / "partners.tsv", sep="\t", index=False, float_format="%.5g")
    (OUT / cohort / "partners.json").write_text(json.dumps(s, indent=1))
    for k, v in sorted(s.items()):
        print(k.ljust(52), v.get("donors"), *(f"{v[z]:+.3f}" for z in ("mean", "lo", "hi") if z in v), f"{v.get('positive')} up  p {v.get('p', 1):.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "ssc" and not (OUT / "frozen_discovery.json").exists():
        raise SystemExit("The replication cohort opens only after the discovery results are frozen")
    main(sys.argv[1])
