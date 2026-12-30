"""Controls named in PLAN.md, specified in AMENDMENT1.md.   python -m vessel_biology.controls atlas|ssc [workers]

moved0..2  every outline of four or more arcs, turned, flipped and put down on dermis at least 30 um from any drawn vessel
centers    the same measurements when a vessel is only its blood endothelial cell centers, joined where closer than 20 um
method_a   Method A outlines in the study sections; h_same: Method H in the same areas
Writes outputs/vessel_biology/<cohort>/controls.json and controls_q1.tsv (one row per donor and variant).
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from . import analyze as AN
from .data import CACHE, OUT, calls, jobs
from .donor_stats import co_position
from .measure import MIN_AREA, UM, geometry

PLAN = AN.PLAN
CLEAR, REPEATS, TRIES, COARSE = 30.0, 3, 200, 4  # um, placements, tries per outline, pixels
DERMIS = ["KC", "KC_adnexal", "Sweat", "BEC", "low"]


def outlines(b, k):
    with np.load(CACHE / "maps" / f"{b}.{k}.npz") as z:
        inst = z["instance"]
    size = np.bincount(inst.ravel()) * UM**2
    size[0] = 0
    return np.where(size >= MIN_AREA, np.arange(len(size)), 0)[inst].astype(np.int32)


def move(inst, ids, spots, rng):
    """Outlines `ids` put down at random spots (um), at least CLEAR um from every outline of inst and from each other."""
    H, W = (n // COARSE * COARSE for n in inst.shape)
    small = (inst[:H, :W].reshape(H // COARSE, COARSE, W // COARSE, COARSE).max((1, 3)) == 0).astype(np.uint8)
    clear = cv2.distanceTransform(small, cv2.DIST_L2, 5) * COARSE * UM
    out, boxes, placed = np.zeros_like(inst), ndi.find_objects(inst), []
    pad = int(CLEAR / UM / COARSE) + 1
    for i in rng.permutation(ids) if len(spots) else []:
        m = inst[boxes[i - 1]] == i
        for _ in range(TRIES):
            q = np.rot90(m, rng.integers(4))
            q = q[:, ::-1] if rng.integers(2) else q
            r, c = np.nonzero(q)
            x, y = spots[rng.integers(len(spots))] / UM
            r, c = r + int(y) - q.shape[0] // 2, c + int(x) - q.shape[1] // 2
            if r.min() < 0 or c.min() < 0 or r.max() >= H or c.max() >= W or clear[r // COARSE, c // COARSE].min() < CLEAR:
                continue
            out[r, c] = i
            clear[max(r.min() // COARSE - pad, 0):r.max() // COARSE + pad, max(c.min() // COARSE - pad, 0):c.max() // COARSE + pad] = 0
            placed.append(i)
            break
    return out, placed


def centers(shape, xy):
    """Discs of 5 um around cell centers, joined by bars where two centers are closer than 20 um."""
    m = np.zeros(shape, np.uint8)
    p = np.rint(xy / UM).astype(int)
    for q in p:
        cv2.circle(m, tuple(int(v) for v in q), int(5 / UM), 1, -1)
    for a, b in cKDTree(xy).query_pairs(20) if len(xy) else []:
        cv2.line(m, tuple(int(v) for v in p[a]), tuple(int(v) for v in p[b]), 1, int(10 / UM))
    return ndi.label(m, np.ones((3, 3)))[0].astype(np.int32)


def study():
    """Study sections of each atlas region: {region: [(section, donor, x um, y um, height um, width um)]}."""
    from method_h_morphology.common import donor, info, sections
    out = {}
    for s in sections():
        q = info(s)
        out.setdefault(q["xenium_bundle"], []).append((s, donor(s), q["x_origin_um"], q["y_origin_um"], q["height_um"], q["width_um"]))
    return out


def table(b, k, name, inst):
    """The three tables of measure.py for another set of outlines."""
    stem = CACHE / "controls" / name / "tables" / f"{b}.{k}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(CACHE / "tables" / f"{b}.{k}.cells.parquet").drop(columns=["vessel", "dist", "arc", "inside"])
    xy = d[["x", "y"]].to_numpy()
    if inst.max():
        g, v, a = geometry(inst, np.zeros(inst.shape, bool), xy, np.ones(len(d), bool))
        t = cKDTree(xy)
        v["depth"], v["sid"] = np.nan, d.sid.to_numpy()[t.query(v[["x", "y"]])[1]]
        a["tissue"] = t.query(a[["x", "y"]])[0] < 25
    else:
        g, v, a = (pd.read_parquet(CACHE / "tables" / f"{b}.{k}.{n}.parquet").iloc[:0] for n in ("cells", "vessels", "arcs"))
        g = g[["vessel", "dist", "arc", "inside"]]
    for n, q in (("vessels", v), ("arcs", a), ("cells", d.join(g))):
        q.to_parquet(stem.with_name(f"{stem.name}.{n}.parquet"))


def one(j):
    b, k = j
    cv2.setNumThreads(1)
    done = CACHE / "controls" / "done" / f"{b}.{k}.json"
    if done.exists():
        return json.loads(done.read_text())
    inst = outlines(b, k)
    d = pd.read_parquet(CACHE / "tables" / f"{b}.{k}.cells.parquet")
    v = pd.read_parquet(CACHE / "tables" / f"{b}.{k}.vessels.parquet")
    ids = v.vessel[v.arcs >= PLAN["min_arcs"]].to_numpy(int)
    spots = d.loc[~d.type.isin(DERMIS) & ~(d.epidermis < CLEAR), ["x", "y"]].to_numpy()
    r = dict(region=b, fold=int(k), long_outlines=len(ids), placed=[])
    for n in range(REPEATS):
        out, placed = move(inst, ids, spots, np.random.default_rng([PLAN["seed"], n, *b.encode()]))
        table(b, k, f"moved{n}", out)
        r["placed"].append(len(placed))
    c = pd.read_csv(calls(b), index_col=0)
    blood = d.cell_id.map(c.blood).eq(True)
    table(b, k, "centers", centers(inst.shape, d.loc[blood, ["x", "y"]].to_numpy()))
    if b in study():
        from .inputs import archived
        from method_h_morphology.common import ROOT as methods
        gap = json.loads((OUT.parents[1] / "vessel_biology/method_a_gaps.json").read_text())
        area, A = np.zeros(inst.shape, bool), np.zeros(inst.shape, bool)
        for s, donor, x, y, h, w in study()[b]:
            y0, x0 = int(round(y / UM)), int(round(x / UM))
            shape = (min(int(h / UM), inst.shape[0] - y0), min(int(w / UM), inst.shape[1] - x0))
            wall, lumen = archived(methods / f"data/derived/geometry_cache/{s}/ArborST-A_g{int(gap[donor])}/{s}/masks.npz", shape)
            A[y0:y0 + shape[0], x0:x0 + shape[1]] |= wall | lumen
            area[y0:y0 + shape[0], x0:x0 + shape[1]] = True
        table(b, k, "method_a", ndi.label(A, np.ones((3, 3)))[0].astype(np.int32))
        table(b, k, "h_same", np.where(area, inst, 0).astype(np.int32))
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(r))
    return r


def read(cohort, name=None):
    """Tables of a variant. Regions without the variant are left out."""
    root, every = AN.CACHE, AN.jobs
    if name:
        AN.CACHE = CACHE / "controls" / name
        AN.jobs = lambda: [j for j in every() if (AN.CACHE / "tables" / f"{j[0]}.{j[1]}.cells.parquet").exists()]
    try:
        C, V, A = AN.load(cohort)
    finally:
        AN.CACHE, AN.jobs = root, every
    C["dist"] = C.dist.astype(float)
    return C, V, A


def by_donor(a):
    r = pd.DataFrame([dict(donor=d, **co_position(g)) for d, g in a.groupby("donor")])
    if not len(r):
        return pd.DataFrame(dict(t_cells=[], log2_cells=[]), dtype=float)
    r = r.set_index("donor")
    r.loc[r.t_cells < PLAN["min_t_cells"], "log2_cells"] = np.nan
    return r


def few(a, most=3):
    return a[a.groupby("unit")["T"].transform("sum") <= most]


def main(cohort):
    s, q = {}, {}
    C, V, A = read(cohort)
    arcs = AN.on_arcs(C, V, A, "Mac")
    q["walls"] = by_donor(arcs)
    q["few_t"] = by_donor(few(arcs))
    for name, st in PLAN["states"].items() if cohort == "atlas" else ():
        q[f"state_{name}"] = by_donor(arcs[arcs.state.isin(st)])
    old = PLAN["min_n"]
    PLAN["min_n"] = 100
    q["yield_100"] = by_donor(AN.on_arcs(C, V, A, "Mac"))
    PLAN["min_n"] = old
    q["rna_types"] = by_donor(AN.on_arcs(C, V, A, "Mac", types="rna_type"))
    touch = np.zeros(len(C), bool)  # T cells whose center is under 10 um from a macrophage center
    for _, g in C[C.type.isin(["T", "Mac"])].groupby("region"):
        m, t = g[g.type == "Mac"], g[g.type == "T"]
        if len(m) and len(t):
            touch[t.index[cKDTree(m[["x", "y"]]).query(t[["x", "y"]])[0] < 10]] = True
    q["apart_10um"] = by_donor(AN.on_arcs(C[~touch], V, A, "Mac"))
    for m in PLAN["partners"][1:]:
        q[f"partner_{m}"] = by_donor(AN.on_arcs(C, V, A, m))
    # width: does the same slope appear in cells that are not T cells, in T cells farther out, or only in branched outlines?
    v = AN.with_t(C, V)
    if cohort == "atlas":
        e = C[(C.type == "BEC") & (C.dist <= 0) & (C.unit != "")]
        v = v[v.unit.map(e.ann.isin(PLAN["venular"]).groupby(e.unit).mean()) > .5]
    out = C[(C.unit != "") & (C.dist > 0)]
    other = out[(out.dist <= PLAN["near_um"]) & ~out.type.isin(["T", "BEC", "low"])]
    far = out[(out.type == "T") & (out.n >= PLAN["min_n"]) & (out.dist > 30)]
    tall = lambda c: v.assign(T=v.unit.map(c.groupby("unit").size()).fillna(0))
    slope = lambda x: pd.Series({d: AN.rate_slope(g) if g["T"].sum() >= PLAN["min_t_cells"] else np.nan for d, g in x.groupby("donor")})
    w = dict(t_near=slope(v), other_near=slope(tall(other)), t_30_60um=slope(tall(far)), compact=slope(v[v.length < 3 * v.width]))
    s["Q2"] = {k: AN.summarize(x) for k, x in w.items()} | {"t_near - other_near": AN.summarize(w["t_near"] - w["other_near"]), "t_near - t_30_60um": AN.summarize(w["t_near"] - w["t_30_60um"])}
    # Q1 with other outlines
    moved = []
    for n in range(REPEATS):
        a = AN.on_arcs(*read(cohort, f"moved{n}"), "Mac")
        moved.append(a.assign(unit=f"{n}:" + a.unit))
    q["moved"] = by_donor(pd.concat(moved))
    names = ["centers"] + (["method_a", "h_same"] if cohort == "atlas" else [])
    for n in names:
        q[n] = by_donor(AN.on_arcs(*read(cohort, n), "Mac"))
    s["Q1"] = {k: AN.summarize(x.log2_cells) for k, x in q.items()}
    for a, b in [("walls", "moved"), ("walls", "centers")] + [("walls", f"partner_{m}") for m in PLAN["partners"][1:]] + ([("h_same", "method_a")] if cohort == "atlas" else []):
        s["Q1"][f"{a} - {b}"] = AN.summarize(q[a].log2_cells - q[b].log2_cells)
    done = [json.loads(p.read_text()) for p in sorted((CACHE / "controls/done").glob("*.json")) if p.name.startswith("SSc") == (cohort == "ssc")]
    s["moved_outlines"] = dict(long_outlines=sum(r["long_outlines"] for r in done), placed=[sum(r["placed"][n] for r in done) for n in range(REPEATS)])
    pd.concat({k: x for k, x in q.items() if len(x)}, names=["variant", "donor"]).reset_index().to_csv(OUT / cohort / "controls_q1.tsv", sep="\t", index=False, float_format="%.6g")
    (OUT / cohort / "controls.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    cohort = sys.argv[1]
    if cohort == "ssc" and not (OUT / "frozen_discovery.json").exists():
        raise SystemExit("The replication cohort opens only after the discovery results are frozen")
    todo = [j for j in jobs() if j[0].startswith("SSc") == (cohort == "ssc")]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 6) as ex:
        list(ex.map(one, todo))
    main(cohort)
