"""Three candidates from the gene screen, with the controls each must pass before replication. See AMENDMENT3.md.

python -m vessel_biology.programs atlas|ssc [workers]     writes outputs/vessel_biology/<cohort>/programs.{json,tsv} and programs_bands.tsv

A program is a share: transcripts of its genes among these plus reference genes of the same cell type. RNA from a neighboring vessel cell changes neither.
Slope: change in log odds of the share per 10 um from the wall, 0 to 60 um, one value per donor, within region and band of distance to epithelium.
far0..2: outlines moved to dermis at least 60 um from any drawn vessel. Cells within 30 um of a real wall are left out there.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import analyze as AN
from . import controls as K
from .data import CACHE, OUT, jobs
from .followup import EPITHELIUM

PLAN = AN.PLAN
PROGRAMS = {
    "T regulatory": dict(kind="T", up=["FOXP3", "IL2RA", "CTLA4", "TNFRSF18"], ref=["CD3E", "CD3G", "CD2", "CD5"], sign=1),
    "Mac scavenger": dict(kind="Mac", up=["CD163", "SIGLEC1", "MARCO", "LGMN"], ref=["CD14", "CSF1R"], sign=1),
    "Mac antigen presentation": dict(kind="Mac", up=["CLEC10A", "CIITA"], ref=["CD14", "CSF1R"], sign=-1),
}
GENES = sorted({g for p in PROGRAMS.values() for g in p["up"] + p["ref"]})
ELIGIBLE = ["Mac scavenger", "Mac antigen presentation"]  # AMENDMENT3.md: Holm over these two
BANDS = [0, 30, 60, 100, 200, 400, 1e9]
CLEAR = 60.0


def place(j):
    """Outlines moved at least 60 um away from every drawn vessel."""
    b, k = j
    cv2.setNumThreads(1)
    stem = CACHE / "controls" / f"far{K.REPEATS - 1}" / "tables" / f"{b}.{k}.cells.parquet"
    if stem.exists():
        return
    K.CLEAR = CLEAR
    inst = K.outlines(b, k)
    d, v = (pd.read_parquet(CACHE / "tables" / f"{b}.{k}.{n}.parquet") for n in ("cells", "vessels"))
    ids = v.vessel[v.arcs >= PLAN["min_arcs"]].to_numpy(int)
    spots = d.loc[~d.type.isin(K.DERMIS) & ~(d.epidermis < CLEAR) & ~(d.dist < CLEAR), ["x", "y"]].to_numpy()
    for n in range(K.REPEATS):
        K.table(b, k, f"far{n}", K.move(inst, ids, spots, np.random.default_rng([PLAN["seed"], 100 + n, *b.encode()]))[0])


def crowding(C, col, kind):
    """Cells of the kind within 30 um, and distance to the nearest epithelial, lymphatic and dendritic cell."""
    out = {k: np.full(len(C), 1e6) for k in ("epi", "lec", "dc")} | {"crowd": np.zeros(len(C))}
    for _, g in C.groupby("region"):
        t = g[g[col] == kind]
        if not len(t):
            continue
        xy = t[["x", "y"]].to_numpy()
        for n, k in (("epi", EPITHELIUM), ("lec", ["LEC"]), ("dc", ["DC"])):
            q = g[g[col].isin(k)]
            if len(q):
                out[n][t.index] = cKDTree(q[["x", "y"]]).query(xy)[0]
        out["crowd"][t.index] = [len(v) - 1 for v in cKDTree(xy).query_ball_point(xy, 30)]
    return pd.DataFrame(out, index=C.index)


def slope(c, up, ref, strata=("region", "epi_band"), cell=False):
    """cell: share of cells with at least two program transcripts, instead of the share of transcripts."""
    k = c[up].sum(axis=1).to_numpy(float)
    n = k + c[ref].sum(axis=1).to_numpy(float)
    if cell:
        k, n = (k >= 2).astype(float), np.ones(len(c))
    s = c[list(strata)].astype(str).agg("|".join, axis=1).to_numpy()
    return pd.Series({d: AN.logit_slope(c.dist.to_numpy()[i] / 10, k[i], n[i], s[i])[0] for d, i in c.groupby("donor").indices.items()}, dtype=float)


def ready(C, keep, near):
    c = C[keep & (C.dist > 0) & (C.dist <= PLAN["far_um"])].join(near)
    c["epi_band"] = pd.cut(c.epi, BANDS, labels=False)
    c["crowd_band"] = pd.cut(c.crowd, [-1, 0, 2, 5, 10, 20, 1e9], labels=False)
    c["yield_band"] = pd.cut(c.n, [0, 60, 100, 200, 400, 1e9], labels=False)
    return c[c.epi > 30]


def one_sided(x, sign):
    from itertools import product
    x = np.asarray(pd.Series(x).dropna(), float) * sign
    return float(((np.array(list(product((1, -1), repeat=len(x)))) @ x) >= x.sum() - 1e-9).mean())


def main(cohort):
    C, V, A = K.read(cohort)
    kinds = ["T", "Mac"]
    pick = (C.type.isin(kinds) | C.rna_type.isin(kinds)) & (C.n >= PLAN["min_n"])
    _, x = AN.expression(C, pick, GENES)
    g = pd.DataFrame(np.asarray(x.todense()), columns=GENES, index=C.index[pick])
    wall = C.dist.where(C.dist.notna(), 1e6)
    far = [K.read(cohort, f"far{n}")[0] for n in range(K.REPEATS)]
    centers = K.read(cohort, "centers")[0]
    for q in (*far, centers):
        assert (q.cell_id.to_numpy() == C.cell_id.to_numpy()).all()
    s, table, bands, vessels = {}, {}, [], V.set_index("unit")
    for name, p in PROGRAMS.items():
        q = {}
        for label, col in (("", "rna_type"), (", atlas labels", "type")):
            keep = pick & (C[col] == p["kind"])
            near = crowding(C, col, p["kind"])
            c = ready(C, keep, near).join(g)
            f = pd.concat([ready(y[wall > 30], keep[wall > 30], near).join(g).assign(region=lambda d: f"{n}:" + d.region) for n, y in enumerate(far)], ignore_index=True)
            S = lambda d, **k: slope(d, p["up"], p["ref"], **k)
            q["walls" + label] = S(c)
            q["moved outlines" + label] = S(f)
            q["walls - moved" + label] = q["walls" + label] - q["moved outlines" + label]
            if label:
                continue
            full = ("region", "epi_band", "crowd_band")
            q["first 10 um left out"] = S(c[c.dist > 10])
            q["within one vessel"] = S(c, strata=("unit", "epi_band"))
            q["within crowding"] = S(c, strata=full)
            q["within yield"] = S(c, strata=("region", "epi_band", "yield_band"))
            q["within crowding, walls - moved"] = q["within crowding"] - S(f, strata=full)
            q["no neighbor of its kind within 30 um"] = S(c[c.crowd <= 2])
            q["over 100 um from epithelium"] = S(c[c.epi > 100])
            q["over 30 um from lymphatic cells"] = S(c[c.lec > 30])
            q["over 15 um from dendritic cells"] = S(c[c.dc > 15])
            q["at least 100 transcripts"] = S(c[c.n >= 100])
            q["cells with two program transcripts, within yield"] = S(c, strata=("region", "epi_band", "yield_band"), cell=True)
            if p["kind"] == "Mac":  # dendritic cells taken for macrophages have little CD14
                q["cells with two CD14 transcripts"] = S(c[c.CD14 >= 2])
                q["cells with two CD14 transcripts, walls - moved"] = q["cells with two CD14 transcripts"] - S(f[f.CD14 >= 2])
            q["vessels over 20 um wide"] = S(c[c.unit.map(vessels.width) > 20])
            q["vessels up to 20 um wide"] = S(c[c.unit.map(vessels.width) <= 20])
            e = ready(centers, keep, near).join(g)
            q["centers, not walls"] = S(e)
            for u in p["up"]:
                q[f"only {u}"] = slope(c, [u], p["ref"])
                if len(p["up"]) > 2:
                    q[f"without {u}"] = slope(c, [z for z in p["up"] if z != u], p["ref"])
            for u in p["ref"]:
                q[f"reference {u} only"] = slope(c, p["up"], [u])
            if cohort == "atlas":
                for k, st in PLAN["states"].items():
                    q[f"state {k}"] = S(c[c.state.isin(st)])
                for k in ("AD", "PSO"):
                    q[f"disease {k}"] = S(c[c.disease == k])
            for w, d in (("walls", c), ("moved", f)):
                b = pd.cut(d.dist, [0, 5, 10, 15, 20, 30, 40, 50, 60]).astype(str)
                t = pd.DataFrame(dict(donor=d.donor, band=b, k=d[p["up"]].sum(axis=1), n=d[p["up"] + p["ref"]].sum(axis=1), cells=1)).groupby(["donor", "band"]).sum().reset_index()
                bands.append(t.assign(program=name, outlines=w))
        a, b = one_sided(q["walls"], p["sign"]), one_sided(q["walls - moved"], p["sign"])
        v = q["walls"].dropna()
        s[name] = dict(sign=p["sign"], p_walls=a, p_over_moved=b, p=max(a, b), donors=len(v), paired=int(q["walls - moved"].notna().sum()), concordant=float((v * p["sign"] > 0).mean()), cells=len(c), rows={k: AN.summarize(y) for k, y in q.items()})
        table |= {(name, k): y for k, y in q.items()}
        print(f"\n== {name}  p walls {a:.5f}  p over moved {b:.5f}  concordant {s[name]['concordant']:.2f}")
        for k, y in s[name]["rows"].items():
            print(k.ljust(52), y.get("donors"), *(f"{y[z]:+.3f}" for z in ("mean", "lo", "hi") if z in y), f"{y.get('positive')} up  p {y.get('p', 1):.4f}", flush=True)
    for k, h in zip(ELIGIBLE, AN.holm([s[k]["p"] for k in ELIGIBLE])):
        s[k]["holm"] = float(h)
        s[k]["replicated"] = bool(h < .05 and s[k]["paired"] >= 8 and s[k]["concordant"] >= .8) if cohort == "ssc" else None
    pd.DataFrame(table).T.rename_axis(["program", "check"]).to_csv(OUT / cohort / "programs.tsv", sep="\t", float_format="%.5g")
    pd.concat(bands).to_csv(OUT / cohort / "programs_bands.tsv", sep="\t", index=False)
    (OUT / cohort / "programs.json").write_text(json.dumps(s, indent=1))
    print({k: (round(s[k]["holm"], 5), s[k]["replicated"]) for k in ELIGIBLE})


if __name__ == "__main__":
    cohort = sys.argv[1]
    if cohort == "ssc" and not (OUT / "frozen_discovery.json").exists():
        raise SystemExit("The replication cohort opens only after the discovery results are frozen")
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 6) as ex:
        list(ex.map(place, [j for j in jobs() if j[0].startswith("SSc") == (cohort == "ssc")]))
    main(cohort)
