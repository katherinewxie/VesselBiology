"""Numbers and pictures for the Stage II page.   python -m vessel_biology.figures

figures.json: T cells among nearby cells that are not vessel cells, by outline width, one value per donor (not adjusted for region or depth).
per_mm2: cells per mm2 of the skin within 15 um that is closest to the outline (density.py), mean over donors. other: neither T, macrophage, dendritic nor vessel cell.
windows.webp and windows.json: four 250 um windows of one atlas region. The region has the median number of outlines among regions with at least 200 T cells near walls.
Each window is centered on an outline drawn at random from one quarter of the widths of that region's outlines of at least 100 um2.
"""
import json

import cv2
import numpy as np
import pandas as pd

from .controls import PLAN, outlines, read
from .data import CACHE, OUT
from .measure import UM

BINS, NAMES = [0, 10, 15, 20, 30, 1e9], ["under 10", "10 to 15", "15 to 20", "20 to 30", "over 30"]
MURAL = ["Pericyte", "SMC"]
COLOR = {"T": (0, 215, 255), "Mac": (255, 120, 60), "fibroblast": (150, 150, 150)}  # BGR
FIB = ["F1", "F2", "F2/3", "F3", "Fib_other"]

if __name__ == "__main__":
    dst = OUT / "figures"
    dst.mkdir(exist_ok=True)
    out = {}
    for cohort in ("atlas", "ssc"):
        C, V, A = read(cohort)
        o = C[(C.unit != "") & (C.dist > 0) & (C.dist <= PLAN["near_um"]) & (C.n >= PLAN["min_n"]) & ~C.type.isin(["BEC", "low", *MURAL])]
        o = o.assign(bin=pd.cut(o.unit.map(V.set_index("unit").width), BINS, labels=NAMES).astype(str), t=o.type == "T")
        g = o.groupby(["donor", "bin"]).t.agg(["mean", "size"]).reset_index()
        ring = {r: np.load(CACHE / "ring" / f"{r}.npz")["walls"] for r in V.region.unique()}
        W = V.assign(bin=pd.cut(V.width, BINS, labels=NAMES).astype(str), ring=[ring[r][int(i)] for r, i in zip(V.region, V.vessel)])
        area, long = (W.groupby(["donor", "bin"])[k].sum() for k in ("ring", "contour"))
        per = lambda i, by, z: (z * o[i].groupby(["donor", "bin"]).size().reindex(by.index, fill_value=0) / by).groupby("bin").mean().reindex(NAMES).round(4).tolist()
        kinds = {"T": o.t, "Mac": o.type == "Mac", "DC": o.type == "DC", "other": ~o.type.isin(["T", "Mac", "DC"])}
        g = g[g["size"] >= 20]
        out[cohort] = dict(donors=sorted(g.donor.unique()), bins=NAMES, share={d: dict(zip(q.bin, q["mean"].round(5))) for d, q in g.groupby("donor")},
                           per_mm2={k: per(i, area, 1e6) for k, i in kinds.items()}, t_per_mm=per(o.t, long, 1e3), vessels=V.assign(bin=pd.cut(V.width, BINS, labels=NAMES).astype(str)).groupby("bin").size().reindex(NAMES).tolist())
        if cohort == "atlas":
            near = o[o.t].groupby("region").size()
            n = V.groupby("region").size()[near[near >= 200].index].sort_values()
            region = n.index[len(n) // 2]
            b, f = region.rsplit(".", 1)
            inst, v, c = outlines(b, f), V[(V.region == region) & (V.area >= 100)], C[C.region == region]
            rng, tiles, info = np.random.default_rng(PLAN["seed"]), [], []
            for q in range(4):
                lo, hi = v.width.quantile([q / 4, (q + 1) / 4])
                s = v[(v.width >= lo) & (v.width <= hi)]
                s = s[(s.x > 125) & (s.y > 125) & (s.x < inst.shape[1] * UM - 125) & (s.y < inst.shape[0] * UM - 125)]
                w = s.iloc[rng.integers(len(s))]
                x0, y0, z = int((w.x - 125) / UM), int((w.y - 125) / UM), 3
                m = cv2.resize((inst[y0:y0 + 500, x0:x0 + 500] > 0).astype(np.uint8), None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
                im = np.zeros((*m.shape, 3), np.uint8) + 18
                im[m > 0] = (60, 50, 175)
                p = c[(c.x > w.x - 125) & (c.x < w.x + 125) & (c.y > w.y - 125) & (c.y < w.y + 125)]
                for name, types in (("fibroblast", FIB), ("Mac", ["Mac"]), ("T", ["T"])):
                    for x, y in p.loc[p.type.isin(types), ["x", "y"]].to_numpy():
                        cv2.circle(im, (int((x / UM - x0) * z), int((y / UM - y0) * z)), 11, COLOR[name], -1, cv2.LINE_AA)
                cv2.line(im, (60, 1440), (60 + int(50 / UM) * z, 1440), (255, 255, 255), 10)
                tiles.append(cv2.resize(im, (560, 560), interpolation=cv2.INTER_AREA))
                info.append(dict(width=round(float(w.width), 1)))
            cv2.imwrite(str(dst / "windows.webp"), np.hstack([np.pad(t, ((0, 0), (0, 12), (0, 0)), constant_values=255) for t in tiles])[:, :-12], [cv2.IMWRITE_WEBP_QUALITY, 88])
            r = V[V.region == region].iloc[0]
            (dst / "windows.json").write_text(json.dumps(dict(donor=r.donor, state=r.state, disease=r.disease, windows=info)))
    (OUT / "figures.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {x: v[x] for x in ("per_mm2", "t_per_mm", "vessels")} for k, v in out.items()}, indent=1), (dst / "windows.json").read_text())
