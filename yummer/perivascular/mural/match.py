"""Contrast raw profiles and matched subsets on comparable morphology and molecular support."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from arborst.common import require, tsv

from ...core import SAMPLES
from ...response.base import finish, previous
from .base import HERE, SAVE, WORK
from .profiles import TESTED

FEATURES = ["n_cells", "area_um2", "length_um", "direct_um2", "eligible_n", "eligible_depth"]
DESIGNS = ["morphology", "shape", "neighborhood"]


def match(a, b, design):
    """Maximum feasible cardinality and then minimum squared difference, without replacement."""

    def gap(k, offset=0):
        delta = np.log(a[k].to_numpy()[:, None] + offset) - np.log(b[k].to_numpy()[None, :] + offset)
        return np.abs(delta)

    cell = a.n_cells.to_numpy()[:, None] == b.n_cells.to_numpy()[None, :]
    shape = a.profile_class.to_numpy()[:, None] == b.profile_class.to_numpy()[None, :]
    pieces = [gap("area_um2") / np.log(1.5), gap("length_um") / np.log(1.5)]
    good = cell.copy()
    if design in ("shape", "neighborhood"):
        good &= shape
    if design == "neighborhood":
        pieces += [gap("eligible_n", 1) / np.log(1.6), gap("eligible_depth", 1) / np.log(1.6)]
    for delta in pieces:
        good &= delta <= 1 + 1e-12
    dist = sum(d**2 for d in pieces)
    penalty = 1 + (len(pieces) + 1) * max(len(a), len(b))
    i, j = linear_sum_assignment(np.where(good, dist, penalty))
    keep = good[i, j]
    return i[keep], j[keep]


def extract(name):
    scratch = WORK / name
    previous(scratch / "profile.json")
    p = pd.read_parquet(scratch / "profiles.parquet")
    p = p.loc[~p.exclusive].copy()
    p["eligible_depth"] = p.eligible_genic / np.maximum(p.eligible_n, 1)
    require(np.isfinite(p[FEATURES]).all().all() and p.length_um.min() > 0, "Invalid profile features")
    return p


def run():
    data = [extract(s) for s in SAMPLES]
    rows = []
    balance = []
    ledger = []
    for radius in (10, 25):
        profiles = [t[t.radius_um == radius].reset_index(drop=True) for t in data]
        for design in DESIGNS:
            left, right = match(*profiles, design)
            require(len(np.unique(left)) == len(left) == len(np.unique(right)), "Reused profile")
            s, r = [
                frame.iloc[key].reset_index(drop=True)
                for frame, key in zip(profiles, [left, right], strict=True)
            ]
            require(np.array_equal(s.n_cells, r.n_cells), "Unequal source-cell counts")
            ledger.extend(
                {"radius_um": radius, "design": design, "s_profile": a, "r_profile": b}
                for a, b in zip(s.profile_id, r.profile_id, strict=True)
            )
            sets = {
                "all": s.n_cells >= 1,
                "one": s.n_cells == 1,
                "multi": s.n_cells >= 2,
                "four": s.n_cells >= 4,
            }
            for subset, include in sets.items():
                n = int(include.sum())
                if not n:
                    continue
                base = {"radius_um": radius, "design": design, "subset": subset, "pairs": n}
                for sample, paired, source in zip(SAMPLES, [s, r], profiles, strict=True):
                    original = source.loc[
                        {
                            "all": source.n_cells >= 1,
                            "one": source.n_cells == 1,
                            "multi": source.n_cells >= 2,
                            "four": source.n_cells >= 4,
                        }[subset]
                    ]
                    b = paired.loc[include]
                    for key in FEATURES:
                        balance.append(
                            dict(
                                **base,
                                sample=sample,
                                feature=key,
                                original=len(original),
                                before=original[key].mean(),
                                after=b[key].mean(),
                            )
                        )
                for label in TESTED:
                    a, b = [f.loc[include, label].to_numpy() > 0 for f in [s, r]]
                    p, q = [100 * f.loc[include, "p400_" + label].mean() for f in [s, r]]
                    rows.append(
                        dict(
                            **base,
                            group=label,
                            s_hits=int(a.sum()),
                            r_hits=int(b.sum()),
                            s_pct=100 * a.mean(),
                            r_pct=100 * b.mean(),
                            delta_pp=100 * (b.mean() - a.mean()),
                            s_expected_pct=p,
                            r_expected_pct=q,
                            delta_excess_pp=100 * (b.mean() - a.mean()) - (q - p),
                            s_only=int((a & ~b).sum()),
                            r_only=int((b & ~a).sum()),
                            both=int((a & b).sum()),
                        )
                    )
    summary = pd.DataFrame(rows)
    tsv(summary, SAVE / "matched.tsv")
    tsv(pd.DataFrame(balance), SAVE / "profile_balance.tsv")
    tsv(pd.DataFrame(ledger), WORK / "pairs.tsv")
    finish(
        WORK / "matched.json",
        [SAVE / "matched.tsv", SAVE / "profile_balance.tsv", WORK / "pairs.tsv"],
        [
            HERE / "match.py",
            HERE / "profiles.py",
            HERE / "base.py",
            HERE / "plan.json",
            HERE / "challenge.json",
            *(WORK / name / "profile.json" for name in SAMPLES),
        ],
    )
    print(
        summary.query(
            "subset=='multi' and radius_um==10 and group in ('mural','channel','fibro','contractile')"
        )
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
