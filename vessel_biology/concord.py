"""Do gene gradients with distance from the wall agree between the two cohorts? Descriptive, both cohorts seen.

python -m vessel_biology.concord     writes outputs/vessel_biology/concord.json and concord.tsv

For each cell type, genes with a donor mean in both cohorts (at least 6 atlas and 4 systemic sclerosis donors) and no stronger source in another lineage.
Null: the same correlation after the sign of whole cohort-2 donors is flipped at random, which keeps the correlation between genes.
"""
import json

import numpy as np
import pandas as pd

from . import analyze as AN
from . import zones as Z
from .controls import read
from .data import OUT

if __name__ == "__main__":
    C = read("ssc")[0]
    C["epi"] = Z.epithelium(C, "type")
    rate, out, rows = Z.rates(C, "type"), {}, []
    for k in Z.TYPES:
        m, cells = Z.slopes(C, k, "type")
        a = pd.read_csv(OUT / f"atlas/zones_{k}_rna_donors.tsv.gz", sep="\t", index_col=0)
        z = pd.read_csv(OUT / f"atlas/zones_{k}_rna.tsv", sep="\t", index_col=0)
        g = z.index[z.clean & (a.reindex(z.index).notna().sum(axis=1) >= 6)].intersection(m.index[m.notna().sum(axis=1) >= 4])
        if len(g) < 30:
            out[k] = dict(genes=len(g), donors=m.shape[1], cells=int(sum(cells.values())))
            continue
        x, y = a.loc[g].mean(axis=1), m.loc[g]
        r = lambda v: float(x.corr(v, method="spearman"))
        rng = np.random.default_rng(AN.PLAN["seed"])
        null = np.array([r((y * rng.choice([-1, 1], y.shape[1])).mean(axis=1)) for _ in range(2000)])
        real = r(y.mean(axis=1))
        h = z.loc[g][(z.loc[g].q < .05) & (z.loc[g].over_moved_p < .05)]
        same = np.sign(y.loc[h.index].mean(axis=1)) == np.sign(h["mean"])
        out[k] = dict(genes=len(g), donors=m.shape[1], cells=int(sum(cells.values())), spearman=real, p=float((1 + (null >= real).sum()) / 2001), atlas_hits=len(h), same_direction=int(same.sum()))
        rows.append(pd.DataFrame(dict(type=k, gene=g, atlas=x, ssc=y.mean(axis=1), hit=g.isin(h.index))))
        print(k, out[k], flush=True)
    pd.concat(rows).to_csv(OUT / "concord.tsv", sep="\t", index=False, float_format="%.4g")
    (OUT / "concord.json").write_text(json.dumps(out, indent=1))
