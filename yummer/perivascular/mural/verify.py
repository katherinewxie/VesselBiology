"""Reconcile all source digests, primary cell/RNA ledgers, profile support and compact estimates."""

import os

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy import sparse

from arborst.common import readj, readtsv, require, sha, writej

from ...core import OUT, ROOT, SAMPLES, private
from ...response.base import check, matrix, previous, sign
from ...tumor.matrices import O
from ...tumor.measure import load_wall
from .base import BANDS, GATES, HERE, READS, SAVE, WORK, P, stage
from .measure import POOLS
from .profiles import TESTED
from .public import LIBRARIES
from .summary import summarize, table


def ledger():
    receipts = [
        WORK / name / (stage_name + ".json")
        for name in SAMPLES
        for stage_name in ["measured", "profile", "depth", "leads", "native", "territory"]
    ]
    receipts += [WORK / "public" / (name + ".json") for name in LIBRARIES]
    receipts += [WORK / "matched.json", WORK / "robust.json"]
    paths = sign(receipts)
    jobs = {}
    for path in receipts:
        record = previous(path)
        jobs[str(path.relative_to(WORK))] = record["job"]
        for section in ("files", "inputs"):
            for key, digest in record[section].items():
                require(
                    paths.setdefault(key, digest) == digest, "Measurement inconsistent between stages"
                )
    for key, digest in sign([*HERE.glob("*.py"), *HERE.glob("*.json")]).items():
        require(paths.setdefault(key, digest) == digest, "Mural code changed")
    return paths, jobs


def check_cells(name):
    c, y = stage(name)
    x, obs, g = matrix(name)
    require(
        np.array_equal(c.cell_id, obs.cell_id) and np.array_equal(c.depth, obs.transcript_counts),
        "Prior cell identifiers",
    )
    for key, spec in GATES.items():
        genes = g.get_indexer(spec["genes"].split())
        z = x[:, genes]
        seen = np.asarray((z > 0).sum(1)).ravel()
        n = np.asarray(z.sum(1)).ravel()
        anchor = np.asarray(x[:, g.get_indexer(spec["anchor"].split())].sum(1)).ravel()
        positive = (
            (n >= 3) & (seen >= 2) & (anchor > 0) & (n * 10000 >= spec["per10k"] * c.depth.to_numpy())
        )
        require(
            np.array_equal(c["raw_" + key], positive)
            and np.array_equal(c[key], positive & (c.wall_call != "blood") & ~c.has_endothelial),
            "Gate counts mismatch",
        )
    roi = c.region.to_numpy()
    r = readj(O / "verification.json")["counts"][name]
    require(roi.sum() == r["cells"], "Territory size")
    for i, cols in enumerate(READS.values()):
        expected = np.asarray(x[:, g.get_indexer(cols)].sum(1)).ravel()
        require(np.array_equal(y[:, i], expected), "Panel sums differ")
    tab = table(name, "cells")
    counts = table(name, "expression")
    keys = ["band", "group"]
    require(len(tab) == len(POOLS) * len(BANDS) and not tab.duplicated(keys).any(), "Band ledger keys")
    dist = c.wall_um.to_numpy()[roi]
    flags = {
        "all": np.ones(len(dist), bool),
        "near": dist <= 25,
        "mid": (dist > 25) & (dist <= 50),
        "outer": (dist > 50) & (dist <= 100),
        "far": dist > 100,
        "immediate": dist <= 10,
        "adjacent": (dist > 10) & (dist <= 25),
        "within50": dist <= 50,
    }
    flags_group = {k: c[k].to_numpy()[roi] for k in POOLS}
    design = sparse.csr_matrix(
        np.vstack([flags[b] & flags_group[k] for b, k in tab[keys].itertuples(index=False, name=None)]),
        dtype=np.int64,
    )
    require(
        np.array_equal(np.asarray(design.sum(1)).ravel(), tab.n)
        and np.array_equal(design @ c.depth.to_numpy()[roi], tab.library),
        "Band cell totals",
    )
    for key, observed in [("count", y[roi]), ("detected", (y[roi] > 0).astype(int))]:
        aligned = counts[counts.metric == key].set_index(keys).loc[pd.MultiIndex.from_frame(tab[keys])]
        require(np.array_equal(design @ observed, aligned[list(READS)].to_numpy()), "Band RNA totals")
    for _, partition in table(name, "areas").groupby(["region", "wall"]):
        a = partition.set_index("band").area_um2
        require(
            a[P["bands"]].sum() == a["all"]
            and a.immediate + a.adjacent == a.near
            and a.near + a.mid == a.within50,
            "Area partition",
        )
    require(
        tab[(tab.band == "all") & (tab.group == "all")].area_um2.item() == r["area"], "Regional area"
    )
    variants = table(name, "variants").query("region=='main' and wall=='base' and gate=='primary'")
    indexed = variants.set_index(keys)
    for k in ["n", "area_um2", "library"]:
        require(
            np.array_equal(indexed[k], tab.set_index(keys).loc[indexed.index, k]),
            "Sensitivity baseline changed",
        )
    lead = table(name, "leads")
    for k, group in lead[lead.partition].groupby(["band", "gene"]):
        require(
            group["count"].sum() == group.total.iloc[0]
            and group.library.sum() == group.total_library.iloc[0],
            "Lead source partition",
        )
    return c, {
        "n": int(roi.sum()),
        "area_um2": int(r["area"]),
        "groups": len(POOLS),
        "bands": len(BANDS),
        "readouts": len(READS),
    }


def check_profiles(name, c):
    f = WORK / name
    p = pd.read_parquet(f / "profiles.parquet")
    ids, _, _, _, base, _ = load_wall(name, "base")
    direct = p[(p.radius_um == 10) & ~p.exclusive].reset_index(drop=True)
    ids_order = base.set_index("profile_id").loc[direct.profile_id].local_id.to_numpy()
    expected = readj(O / "verification.json")["counts"][name]
    require(
        len(direct) == expected["profiles"]
        and (direct.n_cells >= 2).sum() == expected["multi"]
        and direct.profile_id.is_unique,
        "Profile denominators",
    )
    for group in ["mural", "channel", "fibro", "contractile"]:
        # Independently check reverse geometry. Seed at candidate centroids, then minimize over profile pixels.
        selected = c.loc[c.region & c[group]]
        background = np.ones_like(ids, dtype=bool)
        background[selected.y_um.to_numpy().astype(int), selected.x_um.to_numpy().astype(int)] = False
        distances = ndi.distance_transform_edt(background)
        smallest = ndi.minimum(distances, labels=ids, index=ids_order)
        for rad in (10, 25):
            subset = p[(p.radius_um == rad) & ~p.exclusive]
            require(
                np.array_equal(subset.profile_id, direct.profile_id)
                and np.array_equal(subset[group] > 0, smallest <= rad),
                "Reverse distance check failed",
            )
        del distances, background
    native = pd.read_parquet(f / "native.parquet")
    require(np.array_equal(native.profile_id, direct.profile_id), "Native order")
    rows = table(name, "native")
    t = table(name, "profiles")
    for group in TESTED:
        require(
            (native["n1_" + group] >= native["n5_" + group]).all()
            and (native["n5_" + group] >= native["n15_" + group]).all(),
            "Side threshold order",
        )
        for threshold in (1, 5, 15):
            eligible = direct.n_cells >= 2
            row = rows[
                (rows.group == group) & (rows.subset == "multi") & (rows.min_sides == threshold)
            ].iloc[0]
            hit = native["n" + str(threshold) + "_" + group] > 0
            require(
                row.supported == (eligible & hit).sum()
                and row.both == (eligible & hit & (direct[group] > 0)).sum(),
                "Native summary totals",
            )
        for radius in (10, 25):
            keys = (t.group == group) & (t.radius_um == radius) & ~t.exclusive
            target = t[keys].set_index("subset")
            require(
                target.loc["one", "supported"] + target.loc["multi", "supported"]
                == target.loc["all", "supported"]
                and target.loc["two_three", "supported"] + target.loc["four", "supported"]
                == target.loc["multi", "supported"],
                "Profile group partition",
            )
    ref = table(name, "territory_profiles")
    inside = ref[
        (ref.region == "inside")
        & (ref.scope == "same")
        & (ref.subset == "multi")
        & (ref.radius_um == 10)
    ]
    for q in inside.itertuples():
        require(
            q.supported == np.sum((direct.n_cells >= 2) & (direct[q.group] > 0)),
            "Changed territory summary",
        )
    return direct


def check_match(profiles):
    pairs = readtsv(WORK / "pairs.tsv")
    rows = readtsv(SAVE / "matched.tsv")
    for design in ("morphology", "shape", "neighborhood"):
        m = pairs[(pairs.radius_um == 10) & (pairs.design == design)]
        require(m.s_profile.is_unique and m.r_profile.is_unique, "Duplicate profile pairing")
        a, b = [
            q.set_index("profile_id").loc[ids].reset_index(drop=True)
            for q, ids in zip(profiles, [m.s_profile, m.r_profile], strict=True)
        ]
        require(np.array_equal(a.n_cells, b.n_cells), "Cell counts not matched")
        if design != "morphology":
            require(np.array_equal(a.profile_class, b.profile_class), "Shape class mismatch")
        for k in ("area_um2", "length_um"):
            require(
                (np.maximum(a[k], b[k]) <= 1.5 * np.minimum(a[k], b[k]) + 1e-9).all(),
                "Geometry caliper mismatch",
            )
        if design == "neighborhood":
            for k in ("eligible_n", "eligible_depth"):
                x, y = [
                    (v[k] if k == "eligible_n" else v.eligible_genic / np.maximum(v.eligible_n, 1)) + 1
                    for v in [a, b]
                ]
                require(
                    (np.maximum(x, y) <= 1.6 * np.minimum(x, y) + 1e-9).all(),
                    "Eligibility caliper mismatch",
                )
        s = rows[(rows.radius_um == 10) & (rows.design == design) & (rows.subset == "multi")]
        for r in s.itertuples():
            use = a.n_cells >= 2
            require(
                r.pairs == use.sum()
                and r.s_hits == (a.loc[use, r.group] > 0).sum()
                and r.r_hits == (b.loc[use, r.group] > 0).sum(),
                "Matching audit",
            )


def run():
    private(SAVE)
    evidence, jobs = ledger()
    samples = {}
    p = []
    for name in SAMPLES:
        c, samples[name] = check_cells(name)
        p.append(check_profiles(name, c))
        print(name, samples[name], "cells and profiles verified", flush=True)
    check_match(p)
    created = summarize()
    evidence.update(sign(created))
    output = {k: v for k, v in evidence.items() if k.startswith("results/yummer/perivascular/mural/")}
    upstream = sign(
        [OUT / "verification.json", O / "verification.json", OUT / "response/verification.json"]
    )
    inputs = {k: v for k, v in evidence.items() if k.startswith("yummer/") or k in upstream}
    require(all(inputs[k] == v for k, v in upstream.items()), "Upstream audit mismatch")
    raw = {k: v for k, v in evidence.items() if k not in inputs and k not in output}
    require(all((ROOT / k).stat().st_mode & 0o077 == 0 for k in output), "Unrestricted derived table")
    check(output)
    check(inputs)
    writej(WORK / "audit.json", {"sources": raw, "jobs": jobs, "samples": samples})
    writej(
        SAVE / "verification.json",
        {
            "study": P["id"],
            "status": "verified",
            "job": os.environ.get("SLURM_JOB_ID", "local"),
            "samples": samples,
            "files": output,
            "inputs": inputs,
            "restricted_audit_sha256": sha(WORK / "audit.json"),
            "checks": [
                "All signed source-chain digests",
                "Primary marker sums versus 5006-gene matrix",
                "Cell labels, area and group partitions",
                "Reverse distance to candidates over profile pixels",
                "Profile size strata and native adjacency thresholds",
                "Matched profile calipers and source allocations",
            ],
            "stages": len(jobs),
        },
    )
    previous(SAVE / "verification.json")
    print(
        "Verified",
        len(output),
        "files",
        len(inputs),
        "portable inputs and",
        len(raw),
        "restricted sources",
    )


if __name__ == "__main__":
    run()
