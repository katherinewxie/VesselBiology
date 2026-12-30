"""Other explanations for claims B and C.   python -m vessel_ensembles.rivals atlas|ssc|scle [workers]

shuffle   sides exchanged among outlines of a stratum: the score must vanish
muscle    rates of the genes in muscle cells and fibroblasts of the same outlines. RNA shared from a neighbor cannot lift the endothelium above the neighbor's own rate
lymphatic lymphatic genes in the same endothelium, and the score without outlines that hold or touch a lymphatic cell
valve     a valve is a short stretch of a vein: share of muscular veins and of their endothelial cells with CDH23, against even spread
artery    muscular arteries against muscular veins of the section: is the program one of veins, or of any muscular vessel?
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse

from .av import CUT, lineage, ratio, reference
from .claims import PROGRAM, one_sided, score, sets_like
from .load import matrix, regions, table, table_size
from .muscular import BANDS
from .private import CACHE, OUT
from .summary import describe

SHOW = ["CDH23", *PROGRAM]
LYMPH = ["PROX1", "LYVE1", "FLT4", "CCL21", "PDPN", "RELN", "MMRN1", "TFF3"]


def one(job):
    cohort, b, k, w, own, d = job
    c, o = table(cohort, b, k), table(cohort, b, k, "vessels")
    if c is None:
        return None
    c = c[(c.unit != "") & (c.n >= 30) & c.donor.notna()].reset_index(drop=True)
    c["type"] = lineage(c.type.astype(str))
    e = c[(c.type == "BEC") & (c.dist <= 3)]
    y = matrix(b, e.row.to_numpy())[:, own]
    llr = pd.Series(y @ w[own] - np.asarray(y.sum(1)).ravel() * np.log((d.art[own].sum() + 1e-9) / (d.ven[own].sum() + 1e-9)), e.index).groupby(e.unit).agg(["sum", "size"])
    u = o.drop_duplicates("unit").set_index("unit").join(llr, how="inner")
    m, l = c[c.type == "SMC"], c[(c.type == "LEC") & (c.dist <= 15)]
    wrap, near = (m[m.dist <= r].groupby("unit").size().reindex(u.index).fillna(0) for r in (10, 30))
    vein = u["sum"] <= -CUT
    u["group"] = np.select([vein & (wrap >= 3), vein & (near == 0), (u["sum"] >= CUT) & (wrap >= 3)], ["mv", "bv", "ma"], "")
    u["lec"] = l.groupby("unit").size().reindex(u.index).fillna(0)
    u = u[(u["size"] >= 3) & (u.group != "")]
    u["s"] = f"{b}.{k}|" + u.sid.astype(str) + "|" + pd.cut(u.depth.fillna(1e6), BANDS, labels=False).astype(str)
    c = c.join(u[["group", "s", "lec"]], on="unit")
    c = c[c.group.notna() & (((c.type == "BEC") & (c.dist <= 3)) | ((c.type == "SMC") & (c.dist <= 10)) | ((c.type == "Fib") & c.dist.between(0, 30)))]
    return c[["unit", "donor", "n", "type", "group", "s", "lec", "state"]].reset_index(drop=True), matrix(b, c.row.to_numpy())


def main(cohort, workers):
    with ProcessPoolExecutor(workers) as ex:
        d, w, own = reference(ex)
        r = [z for z in ex.map(one, [(cohort, *j, w, own, d) for j in sorted(regions(cohort), key=lambda j: -table_size(cohort, *j))]) if z is not None and len(z[0])]
    c, x = pd.concat([z[0] for z in r], ignore_index=True), sparse.vstack([z[1] for z in r]).tocsr()
    lymph = [g for g in LYMPH if g in d.index]  # the panel lacks some
    me, sets = d.index.get_indexer(PROGRAM), [d.index.get_indexer(s) for s in sets_like(d)]
    cd = d.index.get_loc("CDH23")
    f = lambda q: f"{q['mean']:+.2f} ({q['lo']:+.2f},{q['hi']:+.2f}) {q['positive']}/{q['donors']}" if "mean" in q else str(q)

    def test(up, down, keep=None, shuffle=None):
        """Program over random sets, and CDH23, of group `up` against `down`, by donor."""
        B, C = {}, {}
        k = (c.type == "BEC") & c.group.isin([up, down]) & (True if keep is None else keep)
        for o, i in c[k].groupby("donor").indices.items():
            i = np.flatnonzero(k)[i]
            q = c.iloc[i]
            side = np.where(q.group == up, 1, -1)
            if shuffle is not None:
                v = pd.DataFrame(dict(u=q.unit, s=q.s, side=side)).drop_duplicates("u")
                v["side"] = v.groupby("s").side.transform(lambda z: shuffle.permutation(z.to_numpy()))
                side = q.unit.map(v.set_index("u").side).to_numpy()
            v = pd.DataFrame(dict(u=q.unit.to_numpy(), s=q.s.to_numpy(), a=side > 0)).drop_duplicates("u").groupby("s").a.agg(["any", "all"])
            if not (v["any"] & ~v["all"]).any():
                continue
            U, I = ratio(x[i], q.n.to_numpy(float), side, pd.factorize(q.s)[0])
            B[o] = score(U, I, me) - float(np.nanmedian([score(U, I, s) for s in sets]))
            C[o] = U[cd] / I[cd] if I[cd] > 0 else np.nan
        C = {a: b for a, b in C.items() if np.isfinite(b)}
        return dict(program=describe(B), program_p=one_sided(B.values()), cdh23=describe(C), cdh23_p=one_sided(C.values()))

    S = dict(main=test("mv", "bv"), no_lymphatic=test("mv", "bv", c.lec == 0), muscular_vein_over_artery=test("mv", "ma"), lesion=test("mv", "bv", c.state == "L"), other_states=test("mv", "bv", c.state != "L"))
    rng = np.random.default_rng(23917)
    null = [test("mv", "bv", shuffle=rng) for _ in range(20)]
    S["shuffle_means"] = dict(program=[q["program"]["mean"] for q in null], cdh23=[q["cdh23"]["mean"] for q in null])
    for a, q in S.items():
        if a != "shuffle_means":
            print(f"{a:26s} program {f(q['program'])} p {q['program_p']:.2g} | CDH23 {f(q['cdh23'])} p {q['cdh23_p']:.2g}")
    print("shuffled: program", np.round([min(S["shuffle_means"]["program"]), max(S["shuffle_means"]["program"])], 2), "CDH23", np.round([min(S["shuffle_means"]["cdh23"]), max(S["shuffle_means"]["cdh23"])], 2))
    j, T = d.index.get_indexer(SHOW + lymph), {}
    for g, t in (("mv", "BEC"), ("bv", "BEC"), ("ma", "BEC"), ("mv", "SMC"), ("mv", "Fib")):
        k = ((c.group == g) & (c.type == t)).to_numpy()
        T[f"{t}_{g}"] = 1e4 * np.asarray(x[k][:, j].sum(0)).ravel() / c.n[k].sum()
    T = pd.DataFrame(T, SHOW + lymph)
    T["shared_rna_possible"] = T[["SMC_mv", "Fib_mv"]].max(axis=1) > T.BEC_mv  # a richer neighbor could supply the rise
    print(T.round(2).to_string())
    T.to_csv(OUT / cohort / "rivals_rates.tsv", sep="\t", index_label="gene", float_format="%.4g")
    clean = [q for q in PROGRAM if not T.shared_rna_possible[q]]
    e = c[(c.type == "BEC") & (c.group == "mv")]
    y = np.asarray(x[e.index][:, cd].todense()).ravel()
    p = y.sum() / e.n.sum()
    q = pd.DataFrame(dict(u=e.unit.to_numpy(), k=y, n=e.n.to_numpy())).groupby("u").agg(k=("k", "sum"), n=("n", "sum"))
    S["valve"] = dict(outlines=len(q), outlines_with=int((q.k > 0).sum()), outlines_expected=float((1 - np.exp(-p * q.n)).sum()), cells=len(e), cells_with=int((y > 0).sum()), cells_expected=float((1 - np.exp(-p * e.n)).sum()))
    S["genes_not_from_neighbors"] = clean
    me = d.index.get_indexer(clean)
    S["clean_genes"] = test("mv", "bv")
    print("valve", {a: round(b, 1) for a, b in S["valve"].items()}, "\nclean genes", clean, f(S["clean_genes"]["program"]))
    (OUT / cohort / "rivals.json").write_text(json.dumps(S, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
