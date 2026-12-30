"""Test whether the apparent shift in public myeloid signatures depends on IFN or position."""

import numpy as np
import pandas as pd

from arborst.common import readj, require, tsv, writej

from ...core import ROOT, check
from ...tumor.discover import top
from ...tumor.matrices import MAIN, PUBLIC, load
from .fit import RESPONSE
from .myeloid import balance
from .offmarkers import PLAN
from .sources import HERE, SAVE, WORK
from .transfer import holdout_calls
from .verify import digest_files

FOLDER = SAVE / "myeloid"
A = readj(HERE / "myeloid_audit.json")
EXCLUSIVE = "single"
SUBSETS = [EXCLUSIVE, "guard", "all_myeloid", "both"]


def read(file):
    return pd.read_csv(FOLDER / file, sep="\t")


def canonical():
    broad = readj(SAVE / "verification.json")
    specific = readj(FOLDER / "verification.json")
    for prior in [broad, specific]:
        require(prior["status"] == "verified", "Unverified upstream transfer")
        check(ROOT, prior["inputs"])
        check(ROOT, prior["files"])
    require(specific["transfer"] and specific["id"] == PLAN["id"], "No subtype support")
    validation = read("holdout.tsv").set_index(["library", "anchor"])
    require(
        len(validation) == 2 * len(PUBLIC) and validation.auc.min() >= 0.70, "Insufficient held-out AUC"
    )
    panels = read("panels.tsv")
    fit = readj(SAVE / "fit.json")
    for omit, sub in panels.groupby("omit"):
        require(
            set(sub.gene) <= set(fit["allowed"])
            and not set(sub.gene).intersection(set().union(*fit["models"][omit].values()))
            and not sub.gene.duplicated().any(),
            "Overlapping outcomes or broad panel",
        )
    result = {
        "id": A["id"],
        "status": "verified",
        "public": {
            "auc": [float(validation.auc.min()), float(validation.auc.max())],
            "L": int(validation.loc[(slice(None), "L"), "n"].sum()),
            "Q": int(validation.loc[(slice(None), "Q"), "n"].sum()),
        },
    }
    for gene in ["Ccr2", "Mmp12", "Arg1", "Mrc1", "Ccl2", "Ccl7"]:
        rate = (validation[gene] / validation.genic).unstack("anchor")
        result["public"][gene] = [float((rate.L / rate.Q).min()), float((rate.L / rate.Q).max())]
    return specific["panels"], result


def prepare(sample, panels):
    x, obs, g, _ = load(sample)
    depth = obs.transcript_counts.to_numpy(dtype="i8")
    label, ev = holdout_calls(x, g, depth)
    with np.load(WORK / sample / "calls.npz", allow_pickle=False) as cache:
        main = cache["primary"] != "outside"
        guard = cache["guard"] == "myeloid"
    groups = {
        "single": main & (label == "myeloid"),
        "guard": guard,
        "all_myeloid": main & ev["myeloid"],
        "both": guard & (label == "myeloid"),
    }
    groups.update({k: main & (label == k) for k in ("tumor", "stromal", "endothelial", "T")})
    z = obs[["x_um", "y_um", "transcript_counts"]].copy()
    z["IFN"] = top(x, g, RESPONSE["modules"]["IFN"].split()).sum(1)
    for gene in ["Ccr2", "Mmp12", "Samhd1"]:
        z[gene] = top(x, g, [gene]).ravel()
    for k, names in panels.items():
        z[k] = top(x, g, names).sum(1)
    z["reduced"] = z.L - z.Samhd1
    return {k: z.loc[v].copy() for k, v in groups.items()}


def summary(z):
    return {
        "n": len(z),
        "genic": int(z.transcript_counts.sum()),
        **{k: int(z[k].sum()) for k in ["L", "Q", "Samhd1", "IFN", "Ccr2", "Mmp12"]},
    }


def effect(s, r):
    return r["L"] * s["Q"] / (s["L"] * r["Q"])


def shared(pair, condition):
    tables = []
    for z in pair:
        d = z.transcript_counts.to_numpy()
        ifn = z.IFN.to_numpy() / d * 1e4
        state = np.searchsorted([np.nextafter(0.0, 1), 25, 75], ifn, side="right") if condition else 0
        key = np.searchsorted([200, 400, 600, 800, 1000], d, side="right") * 4 + state
        tab = z.assign(n=1, depth=d).groupby(key)[["n", "depth", "L", "Q", "reduced", "IFN"]].sum()
        tables.append(tab[tab.n >= A["minimum"]])
    both = tables[0].index.intersection(tables[1].index)
    require(len(both) > 0, "No common IFN/depth strata")
    w = 1 / (1 / tables[0].loc[both, "n"] + 1 / tables[1].loc[both, "n"])
    w = w / w.sum()
    rec = {"strata": len(w), "effective": float(1 / (w @ w))}
    for side, z in zip(["S", "R"], tables, strict=True):
        rates = z.loc[both, ["L", "Q", "reduced", "IFN"]].div(z.loc[both, "depth"], axis=0) * 1e4
        rec[side] = {"n": int(z.loc[both, "n"].sum()), **(w @ rates).to_dict()}
    rec["ratio"] = effect(rec["S"], rec["R"])
    rec["no_Samhd1"] = rec["R"]["reduced"] * rec["S"]["Q"] / rec["S"]["reduced"] / rec["R"]["Q"]
    return rec


def omissions(pair):
    totals = np.asarray([z[["L", "Q", "reduced"]].sum().to_numpy() for z in pair])
    out = {}
    for width in A["block_um"]:
        allruns = []
        for xo in (0, width / 2):
            for yo in (0, width / 2):
                for side, z in enumerate(pair):
                    a = np.floor((z.x_um + xo) / width).astype(int)
                    b = np.floor((z.y_um + yo) / width).astype(int)
                    leave = totals[side] - z.groupby([a, b])[["L", "Q", "reduced"]].sum().to_numpy()
                    require(np.all(leave > 0), "Unstable spatial support")
                    other = totals[1 - side]
                    fold = np.column_stack(
                        [leave[:, j] * other[1] / leave[:, 1] / other[j] for j in (0, 2)]
                    )
                    allruns.append(fold if side else 1 / fold)
        q = np.vstack(allruns)
        out[str(width)] = {
            "n": len(q),
            "ratio": [float(q[:, 0].min()), float(q[:, 0].max())],
            "no_Samhd1": [float(q[:, 1].min()), float(q[:, 1].max())],
        }
    return out


def gene_controls(rows, genes, key):
    pool = rows[rows.group == key]
    a, b = [pool[pool["sample"] == n].set_index("omit") for n in MAIN]
    folds = (b.L * a.Q) / (b.Q * a.L)
    require(set(folds.index) == set(PUBLIC) | {"all"}, "Missing omission")
    z = genes[genes.group == key]
    ratios = []
    counts = {}
    for panel in ["L", "Q"]:
        profile = z[z.signature == panel].pivot(index="gene", columns="sample", values="count")
        rates = profile.copy()
        for sample, t in zip(MAIN, [a, b], strict=True):
            require(profile[sample].sum() == t.loc["all", panel], "Gene sum mismatch")
            rates[sample] = profile[sample] / t.loc["all", "genic"]
        counts[panel] = {"higher": int((rates[MAIN[1]] > rates[MAIN[0]]).sum()), "n": len(profile)}
        for _, row in profile.iterrows():
            left = a.loc["all"].to_dict()
            right = b.loc["all"].to_dict()
            left[panel] -= int(row[MAIN[0]])
            right[panel] -= int(row[MAIN[1]])
            ratios.append(effect(left, right))
    omit = folds.drop("all")
    return {
        "gene_range": [min(ratios), max(ratios)],
        "by_gene": counts,
        "library_range": [float(omit.min()), float(omit.max())],
    }


def run():
    panels, result = canonical()
    rows, genes, local = [read(p) for p in ["pools.tsv", "genes.tsv", "local.tsv"]]
    sets = [prepare(name, panels) for name in MAIN]
    result["groups"] = {}
    location = []
    for key in sets[0]:
        pair = [p[key] for p in sets]
        s, r = map(summary, pair)
        record = {
            "S": s,
            "R": r,
            "ratio": effect(s, r),
            "no_Samhd1": (r["L"] - r["Samhd1"]) * s["Q"] / (s["L"] - s["Samhd1"]) / r["Q"],
        }
        result["groups"][key] = record
        if key not in SUBSETS:
            continue
        for sample, q, z in zip(MAIN, [s, r], pair, strict=True):
            row = rows[(rows["sample"] == sample) & (rows.group == key) & (rows.omit == "all")].iloc[0]
            require(all(row[k] == q[k] for k in ["L", "Q", "n", "genic"]), "Original counts differ")
            for marker in ["Ccr2", "Mmp12"]:
                previous = local[
                    (local["sample"] == sample) & (local.group == key) & (local.marker == marker)
                ].iloc[0]
                pos = z[marker].to_numpy() > 0
                for variant, focus in [("all", "L"), ("no_Samhd1", "reduced")]:
                    checkrow = balance(
                        z, z.transcript_counts.to_numpy(), z[[focus, "Q"]].to_numpy(), pos
                    )
                    if variant == "all":
                        require(
                            all(np.isclose(v, previous[k]) for k, v in checkrow.items()),
                            "Local balance drifted",
                        )
                    location.append(
                        {
                            "sample": sample,
                            "group": key,
                            "marker": marker,
                            "variant": variant,
                            **checkrow,
                        }
                    )
        record.update(gene_controls(rows, genes, key))
        record["depth"] = shared(pair, False)
        record["matched_IFN"] = shared(pair, True)
        record["spatial"] = omissions(pair)
    tsv(pd.DataFrame(location), FOLDER / "marker_balance.tsv")
    writej(FOLDER / "audit.json", result)
    writej(
        FOLDER / "audit_verification.json",
        {
            "status": "verified",
            "id": A["id"],
            "inputs": digest_files(
                [HERE / "audit.py", HERE / "myeloid_audit.json", FOLDER / "verification.json"]
            ),
            "files": digest_files([FOLDER / "marker_balance.tsv", FOLDER / "audit.json"]),
        },
    )
    print("Myeloid contrast audit", result["groups"]["single"])


if __name__ == "__main__":
    run()
