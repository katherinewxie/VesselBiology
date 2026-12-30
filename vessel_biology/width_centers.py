"""The width analysis with vessels drawn from endothelial cell centers only, so that no Method H boundary sets the width or picks the cells.

python -m vessel_biology.width_centers     writes outputs/vessel_biology/width_centers.json. Run after Amendment 4 was frozen.
"""
import json

from . import analyze as AN
from .controls import read
from .data import OUT

if __name__ == "__main__":
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        from . import width as W  # its main part recomputes width.json from the same tables
    out = {}
    for cohort in ("atlas", "ssc"):
        C, V, A = read(cohort)
        c, v, a = read(cohort, "centers")
        near = V.set_index("unit").depth
        from scipy.spatial import cKDTree  # depth of a center outline: that of the nearest wall outline in its region
        for r, g in v.groupby("region"):
            w = V[V.region == r]
            v.loc[g.index, "depth"] = w.depth.to_numpy()[cKDTree(w[["x", "y"]]).query(g[["x", "y"]])[1]]
        q = {"walls, all vessels": W.slopes(C, V, cohort, venular=False), "centers, all vessels": W.slopes(c, v, cohort, venular=False), "centers, two or more cells": W.slopes(c, v[v.area > 100], cohort, venular=False)}
        q["centers - walls"] = {n: q["centers, all vessels"][n] - x for n, x in q["walls, all vessels"].items()}
        out[cohort] = {k: {n: AN.summarize(x) for n, x in s.items()} for k, s in q.items()}
        for k, s in out[cohort].items():
            for n, y in s.items():
                print(cohort.ljust(6), k.ljust(28), n.ljust(32), y.get("donors"), *(f"{y[z]:+.3f}" for z in ("mean", "lo", "hi") if z in y), f"{y.get('positive')} up  p {y.get('p', 1):.4f}")
    (OUT / "width_centers.json").write_text(json.dumps(out, indent=1))
