"""Complete panel-wide search log, including genes below count thresholds."""

import numpy as np
import pandas as pd

from arborst.common import readj, require, tsv

from ...core import OUT, SAMPLES, private
from . import PLAN, SYMBOLS, TMP, WALL_GENES
from .analysis import arms, divide, finish, fold, rate, upstream

P = PLAN["discovery"]


def load(name):
    _, cache = upstream(name, "measure", ["panel.npz"])
    with np.load(TMP / name / "panel.npz") as z:
        variants = {
            k: arms(z[k])
            for k in ("primary", "even", "odd", "multi", "Q30", "four", "nuclear", "inner100")
        }
        variants["ring"] = arms(z["primary"], [2])
        return z["genes"], variants, cache


def screen(genes, a, b, boundary):
    exclude = WALL_GENES | set(boundary["positive"] + boundary["second"])
    require(set(genes) > exclude, "Missing conditioning genes")
    data = {
        "gene": genes,
        "excluded": [g in exclude for g in genes],
        "planned_member": [g in SYMBOLS for g in genes],
    }
    ok = ~np.asarray(data["excluded"])
    for label, tbl in zip(["S", "R"], [a, b], strict=True):
        primary = tbl["primary"]
        data[label + "_near"] = primary[0, 2:]
        data[label + "_far"] = primary[1, 2:]
        data[label + "_fold"] = fold(rate(primary)[0])
        ok &= primary[:, 2:].min(0) >= P["min_per_arm"]
        for half in ["even", "odd"]:
            ok &= tbl[half][:, 2:].min(0) >= P["min_per_half_arm"]
    for design in a:
        sf = fold(rate(a[design])[0])
        rf = fold(rate(b[design])[0])
        data[design] = divide(rf, sf)
    data["eligible"] = ok
    sign = np.sign(data["primary"] - 1)
    valid = ok.copy() & (sign != 0)
    for design in ["even", "odd", "ring", "multi", "Q30"]:
        valid &= np.sign(data[design] - 1) == sign
    data["consistent"] = valid
    frame = pd.DataFrame(data)
    # Do not report contrasts for the genes that define the landmarks or masks.
    frame.loc[frame.excluded, ["S_fold", "R_fold", *a]] = np.nan
    frame["rank"] = np.nan
    frame.loc[valid, "rank"] = (
        np.log2(frame.loc[valid, "primary"]).abs().rank(ascending=False, method="min")
    )
    return frame.sort_values(["rank", "gene"], na_position="last", ignore_index=True)


def main():
    folder = private(TMP / "pair")
    sg, a, ca = load(SAMPLES[0])
    rg, b, cb = load(SAMPLES[1])
    require(np.array_equal(sg, rg), "Panel order")
    frame = screen(sg, a, b, readj(OUT / "tumor/boundary.json"))
    tsv(frame, folder / "screen.tsv")
    finish(
        "pair",
        "screen",
        ["screen.tsv"],
        {**ca, **cb},
        measured=len(frame),
        excluded=int(frame.excluded.sum()),
        eligible=int(frame.eligible.sum()),
        consistent=int(frame.consistent.sum()),
    )
    print(frame[["excluded", "eligible", "consistent"]].sum())
    print(frame.head(22).round(2).to_string(index=False))
    print(
        frame.loc[~frame.planned_member & (frame.primary < 1)].head(12).round(2).to_string(index=False)
    )


if __name__ == "__main__":
    main()
