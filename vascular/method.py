"""ArborST-A2. Molecule-supported blood wall field with hysteresis continuity.

fit    : logistic wall field and thresholds on development donor BK22 only -> results/vascular/a2_model.json
score  : one pass over held-out donors, same evaluator for union, A (frozen), stored B/C, and A2
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import cv2
import numpy as np
import pandas as pd
import shapely
import yaml
from scipy.ndimage import binary_fill_holes
from scipy.ndimage import gaussian_filter as gf
from scipy.ndimage import label
from sklearn.linear_model import LogisticRegression

from .atlas import CACHE, OUT, ROOT
from .evidence import DER, EV, TYPES, raster, sections

sys.path.insert(0, str(CACHE / "neon"))
MODEL = OUT / "a2_model.json"
NAMES = ["spec1.5", "spec2.5", "spec4", "spec8", "llr1.5", "llr2.5", "llr4", "total2.5", "call", "bec_cell"]
EIGHT = np.ones((3, 3), bool)
GRID = dict(hi=(.25, .35, .45, .55, .65, .75), lo=(.08, .12, .17, .23, .3, .4), area=(20, 60))


def layers(s, meta, drop=None):
    """RNA layers scaled by section-wide molecule yield. `drop` lists layers to remove for ablation."""
    _, _, x0, y0, H, W = meta
    with np.load(EV / f"{s}.npz") as z:
        spec, llr, tot = z["specific"], z["llr"], z["total"]
    c = pd.read_parquet(EV / f"{s}.cells.parquet")
    g = shapely.from_wkb(c.geometry.to_numpy())
    ll = c[[f"ll_{t}" for t in TYPES]].to_numpy()
    margin = ll[:, 0] - ll[:, 1:].max(1)
    U = raster(g[(c.call == "blood").to_numpy()], x0, y0, (H, W))
    B = raster(g[(margin > 0) & (c.n >= 10).to_numpy()], x0, y0, (H, W))
    k = .5 / np.median(gf(tot, 8)[raster(g, x0, y0, (H, W))])
    f = [np.log1p(20 * k * gf(spec, a)) for a in (1.5, 2.5, 4, 8)]
    f += [np.arcsinh(20 * k * gf(llr, a)) for a in (1.5, 2.5, 4)]
    f += [np.log1p(20 * k * gf(tot, 2.5)), gf(U.astype(np.float32), 1), gf(B.astype(np.float32), 1)]
    f = np.stack(f).astype(np.float32)
    if drop:
        f[[NAMES.index(n) for n in drop]] = 0
    return f, U, B


def reference(s):
    with np.load(DER / "references" / s / "reference.npz") as z:
        r = {k: z[k] > 0 for k in ("dermal_mask", "blood_wall", "blood_lumen", "valid_blood_wall")}
    with np.load(DER / "registration" / s / "aligned_channels.npz") as z:
        r["support"] = r["dermal_mask"] & (z["reg_eligible"] > 0)
    r["valid"] = r["valid_blood_wall"] & r["support"]
    return r


def field(f, m):
    z = np.full(f.shape[1:], m["intercept"], np.float32)
    for v, a, b in zip(f, m["coef"], m["mean"]):
        if a:
            z += a * (v - b)
    return 1 / (1 + np.exp(-z))


def trace(p, hi, lo, area):
    """Keep low-evidence pixels only if connected through molecules to a confident seed."""
    lab, n = label(p >= lo, EIGHT)
    if not n:
        return lab > 0
    size = np.bincount(lab.ravel(), minlength=n + 1)
    top = np.bincount(lab[p >= hi], minlength=n + 1)
    keep = (top > 0) & (size >= area)
    keep[0] = False
    return keep[lab]


def score(wall, r, cells=None, origin=(0, 0)):
    import neon_metrics as M

    e = np.zeros_like(wall)
    b = M.compute_boundary_metrics(wall, e, r["blood_wall"], r["blood_lumen"], r["support"])
    i = M.compute_instance_matching(wall, e, r["blood_wall"], r["blood_lumen"], r["support"])
    q = M.compute_pixel_metrics(wall, r["blood_wall"], r["valid"])
    o = {k: b[k] for k in b if k.startswith(("pred_", "ref_"))} | {k: i[k] for k in (
        "tp_50", "fp_50", "fn_50", "tp_25", "fp_25", "fn_25", "splits", "merges")}
    o |= {k: q[k] for k in ("tp_px", "fp_px", "fn_px")}
    if cells is not None:
        o |= M.compute_cell_band_agreement(wall, r["blood_wall"], r["support"], cells, *origin)
    return o


def pool(d):
    """Sum lengths and counts within donor before ratios."""
    rows = []
    for (m, dn), g in d.groupby(["method", "donor"], sort=False):
        t = g.sum(numeric_only=True)
        r = {"method": m, "donor": dn}
        for k in (2, 5, 10):
            p, q = t[f"pred_hit_um_{k}um"] / t.pred_length_um, t[f"ref_hit_um_{k}um"] / t.ref_length_um
            r[f"F1_{k}um"] = 2 * p * q / (p + q)
            if k == 5:
                r["precision_5um"], r["recall_5um"] = p, q
        for k in (50, 25):
            r[f"instance_F1_{k}"] = 2 * t[f"tp_{k}"] / (2 * t[f"tp_{k}"] + t[f"fp_{k}"] + t[f"fn_{k}"])
        r["dice"] = 2 * t.tp_px / (2 * t.tp_px + t.fp_px + t.fn_px)
        r["length_ratio"] = t.pred_length_um / t.ref_length_um
        if "n_agree" in t and t.get("n_denom_cells", 0):
            r["band40_agreement"] = t.n_agree / t.n_denom_cells
            r["band40_recall"] = t.n_tp / t.n_ref_pos
        rows.append(r)
    return pd.DataFrame(rows)


def _sample(a):
    s, meta = a
    f, _, _ = layers(s, meta)
    r = reference(s)
    ix = np.random.default_rng(3788).choice(np.flatnonzero(r["valid"]), 150_000, replace=False)
    return f.reshape(len(f), -1)[:, ix].T, r["blood_wall"].ravel()[ix]


def rim(w, support):
    w = binary_fill_holes(w & support)
    return w & ~cv2.erode(w.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def _grid(a):
    """Tuning only: pixel-rim boundary F1 at 5 um from distance transforms (development donor)."""
    s, meta, m = a
    f, U, _ = layers(s, meta)
    p, r = field(f, m), reference(s)
    del f
    inner = cv2.erode(r["support"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    def dist(b):
        return cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)

    ref = rim(r["blood_wall"], r["support"])
    dr, ref = dist(ref), ref & inner
    out = []

    def add(name, w):
        b = rim(w, r["support"])
        db, b = dist(b), b & inner
        q = w & r["valid"]
        out.append(dict(method=name, ph=int((dr[b] <= 5).sum()), pn=int(b.sum()), rh=int((db[ref] <= 5).sum()),
                        rn=int(ref.sum()), tp=int((q & r["blood_wall"]).sum()), pp=int(q.sum()),
                        rp=int((r["blood_wall"] & r["valid"]).sum()), n=int(label(w, EIGHT)[1])))

    add("union", U)
    for hi, lo, ar in product(*GRID.values()):
        if lo <= hi:
            add(f"{hi}|{lo}|{ar}", trace(p, hi, lo, ar))
    return out


def fit():
    dev = {k: v for k, v in sections().items() if v[0] == "BK22"}
    with ProcessPoolExecutor(8) as ex:
        xy = list(ex.map(_sample, dev.items()))
        X, y = np.concatenate([a for a, _ in xy]), np.concatenate([b for _, b in xy])
        mu, sd = X.mean(0), X.std(0)
        lr = LogisticRegression(max_iter=500).fit((X - mu) / sd, y)
        m = dict(names=NAMES, coef=(lr.coef_[0] / sd).tolist(), mean=mu.tolist(), intercept=float(lr.intercept_[0]))
        d = pd.DataFrame([r for q in ex.map(_grid, [(k, v, m) for k, v in dev.items()]) for r in q])
    t = d.groupby("method").sum()
    a, b = t.ph / t.pn, t.rh / t.rn
    t["F1_5um"], t["precision"], t["recall"] = 2 * a * b / (a + b), a, b
    t["dice"] = 2 * t.tp / (t.pp + t.rp)
    t = t.sort_values("F1_5um", ascending=False)
    # Tie rule: within 0.002 of the best boundary F1 prefer the higher wall Dice.
    c = t.drop(index="union")
    best = c[c.F1_5um >= c.F1_5um.max() - .002].sort_values("dice").index[-1]
    hi, lo, ar = map(float, best.split("|"))
    m |= dict(hi=hi, lo=lo, area=ar, development="BK22", sections=sorted(dev))
    MODEL.write_text(json.dumps(m, indent=1))
    t.reset_index().to_csv(OUT / "a2_development.tsv", sep="\t", index=False, float_format="%.4f")
    print(t.head(8).round(3).to_string())
    print(t.loc[["union"]].round(3).to_string())
    print({k: round(float(v), 2) for k, v in zip(NAMES, lr.coef_[0])}, hi, lo, ar)


def frozen_a(s, meta):
    """Replay the released geometry code at its locked 8 um gap on the same section."""
    from arborst import geometry as G
    from arborst.xenium import Grid

    _, _, x0, y0, H, W = meta
    protocol = yaml.safe_load((ROOT / "configs/protocol.yaml").read_text())
    c = pd.read_parquet(EV / f"{s}.cells.parquet", columns=["cell_id", "x_centroid", "y_centroid", "geometry", "call"])
    n = pd.read_parquet(EV / f"{s}.nuclei.parquet").drop_duplicates("cell_id")
    inside = c.x_centroid.between(x0, x0 + W) & c.y_centroid.between(y0, y0 + H)
    c = c[inside].rename(columns={"x_centroid": "x_um", "y_centroid": "y_um"}).assign(repaired=False)
    with np.load(DER / "registration" / s / "aligned_channels.npz") as z:
        tissue = z["tissue_mask"] > 0
    sec = G.Section(s, Grid(pitch=1.0, x0=x0 - .5, y0=y0 - .5, shape=(H, W)), c, n[n.cell_id.isin(c.cell_id)], tissue, tissue)
    f = G.build_features(sec, protocol)
    w, e = G.select_links(f, 8, protocol)
    return w[0], f.raw[0], e


def _score(a):
    s, meta, m = a
    donor, _, x0, y0, H, W = meta
    f, U, B = layers(s, meta)
    r = reference(s)
    xy = pd.read_parquet(EV / f"{s}.cells.parquet", columns=["x_centroid", "y_centroid"]).to_numpy(float)
    A, _, edges = frozen_a(s, meta)
    walls = {"union": U, "A (frozen)": A, "RNA cell calls": B}
    p = field(f, m)
    walls["A2"] = trace(p, m["hi"], m["lo"], m["area"])
    walls["A2, no hysteresis"] = trace(p, m["hi"], m["hi"], m["area"])
    fold = next((ROOT / "results/predictions").glob(f"fold_*_{donor}"))
    for k in "ABC":
        with np.load(fold / f"ArborST-{k}" / s / "masks.npz") as z:
            walls[f"{k} (neon)"] = z["blood_wall"] > 0
    np.savez_compressed(EV / f"{s}.a2.npz", wall=walls["A2"], A=A, p=(p * 255).astype(np.uint8))
    return [score(w > 0, r, xy, (x0, y0)) | dict(method=k, donor=donor, section=s) for k, w in walls.items()], \
        dict(section=s, donor=donor, links=int((edges.accepted & ~edges.contact).sum()),
             added_um2=float(edges.added_um2.sum()), union_um2=int(U.sum()))


def boot(x, n=10000, seed=5306):
    x = np.asarray(x, float)
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def evaluate():
    m = json.loads(MODEL.read_text())
    S = sections()
    # Sections without a registered protein reference on this host cannot be scored.
    skip = [k for k in S if not (DER / "references" / k / "reference.npz").exists()]
    for k in skip:
        print("no protein reference, not scored:", k)
    S = {k: v for k, v in S.items() if k not in skip}
    order = sorted(S, key=lambda k: -S[k][4] * S[k][5])
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(_score, [(k, S[k], m) for k in order]))
    d = pd.DataFrame([x for r, _ in res for x in r])
    pd.DataFrame([e for _, e in res]).to_csv(OUT / "a_links.tsv", sep="\t", index=False)
    d.to_csv(OUT / "a2_sections.tsv", sep="\t", index=False, float_format="%.6g")
    t = pool(d)
    t["held_out"] = t.donor != "BK22"
    t.to_csv(OUT / "a2_donors.tsv", sep="\t", index=False, float_format="%.5f")
    summarize(t)


def summarize(t):
    h = t[t.held_out]
    mets = [c for c in h if c not in ("method", "donor", "held_out")]
    rows = []
    for k, g in h.groupby("method", sort=False):
        for q in mets:
            rows.append(("mean", k, q, *boot(g[q]), len(g), ""))
    w = h.pivot(index="donor", columns="method")
    for a, b in [("A2", "A (frozen)"), ("A2", "B (neon)"), ("A2", "C (neon)"), ("A2", "union"), ("A2", "A (neon)"), ("A2", "A2, no hysteresis"),
                 ("A (frozen)", "union"), ("RNA cell calls", "union")]:
        for q in mets:
            x = (w[q][a] - w[q][b]).to_numpy()
            rows.append(("difference", f"{a} - {b}", q, *boot(x), len(x), f"{(x > 0).sum()}/{len(x)}"))
    s = pd.DataFrame(rows, columns=["kind", "method", "metric", "estimate", "lo", "hi", "donors", "positive"])
    s.to_csv(OUT / "a2_summary.tsv", sep="\t", index=False, float_format="%.5f")
    print(s[s.kind == "mean"].pivot(index="method", columns="metric", values="estimate").round(3).to_string())
    print(s[(s.kind == "difference") & s.metric.isin(["F1_5um", "F1_2um", "dice", "instance_F1_50", "band40_agreement"])].round(3).to_string())


if __name__ == "__main__":
    {"fit": fit, "score": evaluate}[sys.argv[1]]()
