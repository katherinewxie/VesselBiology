"""Dissociate depth, ambiguous calls, wall overlap and marker dependence from profile support."""

import numpy as np
import pandas as pd

from arborst.common import require, tsv

from ...core import RULE, SAMPLES
from ...response.base import finish, matrix, previous, sample
from ...tumor.measure import load_wall
from .base import GATE_PANEL, GATES, HERE, LABELS, READS, SAVE, WORK, P, read_panel, stage
from .profiles import links, relation

ABLATABLE = ["mural", "fibro", "channel"]


def sample_counts(markers, total, target, rng):
    """Draw a common number of counts jointly, with every other gene in a remainder category."""
    n = total.astype("i8", copy=True)
    need = np.minimum(n, target)
    result = np.zeros_like(markers)
    require(np.all(markers.sum(1) <= n), "Marker counts exceed library")
    for i in range(markers.shape[1]):
        use = (markers[:, i] > 0) & (need > 0)
        positive = markers[use, i]
        hit = rng.hypergeometric(positive, n[use] - positive, need[use])
        result[use, i] = hit
        n[use] -= positive
        need[use] -= hit
    require(
        np.all(need >= 0) and np.all(result <= markers) and np.all(need <= n), "Invalid marker sample"
    )
    return result


def rules(name, c, counts, ec):
    genes = pd.Index(GATE_PANEL)
    anchor = P["gates"]["mural"]["anchor"].split()
    lib = c.depth.to_numpy()

    def call(a=counts, d=lib):
        return read_panel(a, genes, d)

    original = call()
    require(all(np.array_equal(c[k], v) for k, v in original.items()), "Selected cell mismatch")
    clean = c.clean.to_numpy()
    for rule, evidence in [
        ("base", np.ones(len(c), bool)),
        ("clean", clean),
        ("clear_wall", c.wall_um.to_numpy() > 0),
        ("gap3", c.wall_um.to_numpy() > 3),
        ("gap5", c.wall_um.to_numpy() > 5),
        ("no_core", ec == 0),
        ("no_core_clean", clean & (ec == 0)),
        ("unambiguous", c.wall_call.to_numpy() == "other"),
    ]:
        yield rule, -1, evidence, {k: v & evidence for k, v in original.items()}
    for level in ["tight", "loose"]:
        yield level, -1, np.ones(len(c), bool), {k: c[level + "_" + k].to_numpy() for k in LABELS}
    for k in sorted({v for group in ABLATABLE for v in GATES[group]["genes"].split()}):
        a = counts.copy()
        a[:, genes.get_loc(k)] = 0
        yield (
            "omit_" + k,
            -1,
            np.ones(len(c), bool),
            {group: v for group, v in call(a).items() if k in GATES[group]["genes"].split()},
        )
    for k in anchor:
        yield "single_" + k, -1, np.ones(len(c), bool), {"mural": counts[:, genes.get_loc(k)] > 0}
    for target in [P["depth"], 400]:
        eligible = lib >= target
        yield f"eligible{target}", -1, eligible, {k: v & eligible for k, v in original.items()}
        for j in range(P["draws"]):
            rng = np.random.default_rng(
                np.random.SeedSequence([P["seed"], SAMPLES.index(name), target, j])
            )
            y = sample_counts(counts, lib, target, rng)
            calls = call(y, np.minimum(lib, target))
            yield f"thin{target}", j, eligible, {k: v & eligible for k, v in calls.items()}


def run(name):
    out = SAVE / name
    scratch = WORK / name
    previous(scratch / "profile.json")
    c, y = stage(name)
    x, obs, g = matrix(name)
    require(np.array_equal(obs.cell_id, c.cell_id), "Incorrect cell keys")
    choose = (c.region & c.eligible).to_numpy()
    ec = np.asarray(x[choose][:, g.get_indexer(RULE["core"])].sum(1)).ravel()
    cells = c[choose].reset_index(drop=True)
    z = y[choose][:, pd.Index(READS).get_indexer(GATE_PANEL)]
    xy = cells[["x_um", "y_um"]].to_numpy().astype(int)
    profile = pd.read_parquet(scratch / "profiles.parquet")
    p = profile[(profile.radius_um == 10) & ~profile.exclusive].reset_index(drop=True)
    ids, _, _, _, all_profiles, _ = load_wall(name, "base")
    local = all_profiles.set_index("profile_id").loc[p.profile_id, "local_id"].to_numpy()
    rr, cc, d2 = links(ids, local, xy, 25)
    paired = {radius: relation(rr, cc, d2, radius, (len(p), len(cells))) for radius in (10, 25)}
    strata = {
        "all": np.ones(len(p), bool),
        "multi": p.n_cells.to_numpy() >= 2,
        "four": p.n_cells.to_numpy() >= 4,
    }
    rows = []
    for key, draw, denom, flags in rules(name, cells, z, ec):
        hits = np.column_stack(list(flags.values())).astype("i8")
        for radius, adj in paired.items():
            near = cells.wall_um.to_numpy() <= radius
            linked = adj @ hits
            eligible = (adj @ denom.astype(int)) > 0
            if key == "base" and radius == 10:
                require(np.array_equal(linked, p[list(flags)].to_numpy()), "Profile support changed")
            for level, keep in strata.items():
                for j, label in enumerate(flags):
                    observed = linked[keep, j] > 0
                    require(np.all(~observed | eligible[keep]), "Invalid profile eligibility")
                    rows.append(
                        {
                            "sample": name,
                            "group": label,
                            "rule": key,
                            "draw": draw,
                            "radius_um": radius,
                            "subset": level,
                            "n": int(flags[label].sum()),
                            "eligible": int(denom.sum()),
                            "near": int((near & flags[label]).sum()),
                            "eligible_near": int((near & denom).sum()),
                            "profiles": int(keep.sum()),
                            "profiles_with_eligible": int(eligible[keep].sum()),
                            "supported": int(observed.sum()),
                            "pct": 100 * observed.mean(),
                        }
                    )
    table = pd.DataFrame(rows)
    tsv(table, out / "depth.tsv")
    finish(
        scratch / "depth.json",
        [out / "depth.tsv"],
        [
            HERE / "depth.py",
            HERE / "profiles.py",
            HERE / "base.py",
            HERE / "plan.json",
            scratch / "profile.json",
            scratch / "measured.json",
        ],
        name=name,
    )
    print(
        name,
        table.query("group=='mural' and subset=='multi' and radius_um==10")
        .groupby("rule")
        .pct.agg(["mean", "min", "max"])
        .round(2)
        .to_string(),
    )


if __name__ == "__main__":
    run(sample())
