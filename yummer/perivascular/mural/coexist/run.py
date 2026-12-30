"""Test whether increased stromal RNA represents preferential association with mural-negative profiles."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readtsv, require, sha, tsv, writej

from ....core import SAMPLES, private
from ....response.base import previous, sign
from ....tumor.measure import load_wall
from ..base import SAVE, WORK, depth_strata, field, stage
from ..profiles import expected, links, relation

HERE = Path(__file__).resolve().parent
OUT = SAVE / "coexist"
SCRATCH = WORK / "coexist"


def joint(m, f):
    return {
        "m_only": int((m & ~f).sum()),
        "f_only": int((f & ~m).sum()),
        "both": int((m & f).sum()),
        "neither": int((~m & ~f).sum()),
    }


def contrast(m, f, p):
    """Stromal frequency on profiles without minus with mural evidence, on the percentage point scale."""
    results = joint(m, f)
    if m.all() or not m.any():
        return results
    without = f[~m].mean() * 100
    with_m = f[m].mean() * 100
    results.update(f_pct_without_m=without, f_pct_with_m=with_m, delta_pp=without - with_m)
    if p is not None:
        bg = (p[~m].mean() - p[m].mean()) * 100
        results.update(
            expected_without=100 * p[~m].mean(),
            expected_with=100 * p[m].mean(),
            expected_delta_pp=bg,
            residual_pp=without - with_m - bg,
        )
    return results


def measure(name):
    c, _ = stage(name)
    scratch = WORK / name
    previous(scratch / "profile.json")
    previous(scratch / "native.json")
    profiles = pd.read_parquet(scratch / "profiles.parquet")
    p = profiles[(profiles.radius_um == 10) & ~profiles.exclusive].reset_index(drop=True)
    v = pd.read_parquet(scratch / "native.parquet")
    require(np.array_equal(v.profile_id, p.profile_id), "Native alignment")
    ids, _, _, _, frame, _ = load_wall(name, "base")
    keys = frame.set_index("profile_id").loc[p.profile_id].local_id.to_numpy()
    sites = c[c.region & c.eligible].reset_index(drop=True)
    xy = sites[["x_um", "y_um"]].to_numpy().astype(int)
    row, col, d2 = links(ids, keys, xy, 25)
    pairs = readtsv(WORK / "pairs.tsv")
    selected = pairs[(pairs.design == "neighborhood") & (pairs.radius_um == 10)][
        "s_profile" if name == SAMPLES[0] else "r_profile"
    ]
    multi = p.n_cells.to_numpy() >= 2
    subsets = {
        "multi": multi,
        "four": p.n_cells.to_numpy() >= 4,
        "matched": multi & p.profile_id.isin(selected).to_numpy(),
    }
    stromal = ["fibro_only", "fibro_no_mural"]
    murals = ["mural", "channel", "clean_mural"]
    ledger = []
    for subset, keep in subsets.items():
        for geometry in ("native", "10um", "25um"):
            prepared = {}
            if geometry == "native":
                measured = {k: v["n5_" + k].to_numpy()[keep] > 0 for k in [*murals, "fibro_only"]}
            else:
                rad = 10 if geometry == "10um" else 25
                adj = relation(row, col, d2, rad, (len(p), len(sites)))[keep]
                measured = {k: (adj @ sites[k].to_numpy(dtype=int)) > 0 for k in [*murals, *stromal]}
                for k in [*murals, "fibro_only"]:
                    prior = (
                        profiles.loc[(profiles.radius_um == rad) & ~profiles.exclusive, k].to_numpy()[
                            keep
                        ]
                        > 0
                    )
                    require(np.array_equal(measured[k], prior), "Centroid supports changed")
                accessible = np.asarray(adj.sum(0)).ravel() > 0
                for f in stromal:
                    eligible = (~sites.mural.to_numpy()) & accessible
                    if f == "fibro_only":
                        eligible &= sites.clean.to_numpy()
                    require(
                        not np.any(sites[f].to_numpy() & sites.mural.to_numpy()), "Overlapping cells"
                    )
                    target = sites.loc[eligible, f].to_numpy(dtype=int)[:, None]
                    part = adj[:, eligible]
                    require(
                        np.array_equal(measured[f], (part @ target).ravel() > 0),
                        "Candidate cannot be reassigned",
                    )
                    sub = sites.loc[eligible]
                    for width in [200, 400, 800]:
                        z = field(sub, width) * 100 + depth_strata(sub.depth.to_numpy())
                        pr = expected(part, target, z).ravel()
                        prepared[f, width] = (
                            pr,
                            int(eligible.sum()),
                            int(target.sum()),
                            len(np.unique(z)),
                        )
            for k in murals:
                m = measured[k]
                for f in ["fibro_only"] if geometry == "native" else stromal:
                    y = measured[f]
                    for width in [0] if geometry == "native" else [200, 400, 800]:
                        prob, n, hit, n_strata = prepared.get((f, width), (None, None, None, None))
                        item = contrast(m, y, prob)
                        require(sum(joint(m, y).values()) == int(keep.sum()), "Joint profile partition")
                        if prob is not None and "residual_pp" in item:
                            deltas = []
                            block = p.block.to_numpy()[keep]
                            for drop in np.unique(block):
                                ix = block != drop
                                score = contrast(m[ix], y[ix], prob[ix])
                                if "residual_pp" in score:
                                    deltas.append(score["residual_pp"])
                            if deltas:
                                item.update(omit_min=min(deltas), omit_max=max(deltas))
                        ledger.append(
                            dict(
                                sample=name,
                                subset=subset,
                                geometry=geometry,
                                mural=k,
                                stromal=f,
                                width=width,
                                n_profiles=int(keep.sum()),
                                n_stromal_candidates=hit,
                                potential_positions=n,
                                strata=n_strata,
                                **item,
                            )
                        )
    return pd.DataFrame(ledger)


def run():
    private(OUT)
    private(SCRATCH)
    previous(SAVE / "verification.json")
    previous(WORK / "matched.json")
    table = pd.concat([measure(name) for name in SAMPLES], ignore_index=True)
    target = OUT / "joint.tsv"
    tsv(table, target)
    inputs = sign([HERE / "run.py", HERE / "plan.json", SAVE / "verification.json"])
    audit = SCRATCH / "inputs.json"
    writej(
        audit,
        sign(
            [
                WORK / "pairs.tsv",
                WORK / "matched.json",
                *(
                    WORK / k / f
                    for k in SAMPLES
                    for f in [
                        "measured.json",
                        "profile.json",
                        "native.json",
                        "profiles.parquet",
                        "native.parquet",
                    ]
                ),
            ]
        ),
    )
    writej(
        OUT / "verification.json",
        {
            "status": "verified",
            "study": "mural_coexist",
            "job": os.getenv("SLURM_JOB_ID"),
            "inputs": inputs,
            "files": sign([target]),
            "restricted_audit_sha256": sha(audit),
        },
    )
    previous(OUT / "verification.json")
    print(
        table.query(
            "geometry in ('10um','native') and mural=='mural' and stromal=='fibro_only' and width in (0,400)"
        )
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
