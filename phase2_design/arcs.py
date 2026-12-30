"""Geometry-only test of available arc length and available exterior area."""

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import shapely as sg

from arborst.common import digest, writej
from biology import allocation, geometry
from refinement.records import receipt

from .freeze import CACHE, OUT, ROOT, check, read, require, sha

PLAN = Path(__file__).with_name("arcs.json")
PREVIOUS = ROOT / "results/biology/technical/allocation.json"
DIRECTORY = CACHE / "arcs"


def expected(a, lengths, rates):
    """Return expected occupied lengths. No outcome labels or random draws."""
    if not len(a):
        return np.zeros((len(rates), 2))
    require(a.sum() > 0 and len(lengths) == len(a) and min(a) >= 0, "Invalid sampling domain")
    probs = a.astype(float) / a.sum()
    values = []
    for rate in rates:
        n = math.floor(len(a) * rate + 0.5)
        values.append([lengths.sum() * (1 - (1 - 1 / len(a)) ** n), lengths @ (1 - (1 - probs) ** n)])
    return np.array(values)


def project(part, rings, selected, width):
    """Keep area of every original profile, with footpoints only for the arc check."""
    xyrows = []
    total = np.zeros(len(rings), np.int64)
    flat = part.labels.ravel()
    ties = 0
    for start in range(0, len(flat), 131072):
        slab = flat[start : start + 131072]
        active = np.flatnonzero(slab)
        if not len(active):
            continue
        pos = part.coords(*np.divmod(start + active, part.labels.shape[1]))
        q = part._query(pos, slab[active])
        take = np.flatnonzero((q.owner >= 0) & (q.distance <= width))
        total += np.bincount(q.owner[take], minlength=len(rings))
        keep = take[selected[q.owner[take]]]
        ties += int(q.tied[keep].sum())
        if len(keep):
            idx = q.owner[keep]
            arc = sg.line_locate_point(rings[idx], sg.points(pos[keep]))
            xyrows.append((idx, arc))
    if not xyrows:
        return total, np.array([], int), np.array([], float), ties
    idx, arc = (np.concatenate(rows) for rows in zip(*xyrows, strict=True))
    require(np.isfinite(arc).all() and (arc >= 0).all(), "Bad projection")
    return total, idx, arc, ties


def partition(idx, arc, lengths, bins, mask, origin):
    offsets = np.r_[0, np.cumsum(bins[:-1])]
    use = mask[idx]
    loc, pt = idx[use], arc[use]
    phases = pt / lengths[loc] * bins[loc] + origin
    codes = offsets[loc] + np.floor(phases).astype(int) % bins[loc]
    avail = np.bincount(codes, minlength=int(bins.sum()))
    seg = np.repeat(lengths[mask] / bins[mask], bins[mask])
    require(
        len(seg) == len(avail)
        and int(avail.sum()) == int(use.sum())
        and np.isclose(seg.sum(), lengths[mask].sum()),
        "Arc conservation failed",
    )
    return avail, seg


def run(i):
    os.umask(0o077)
    check()
    protocol = read(PLAN)
    frozen, roster, _ = allocation.setup()
    row = roster[i]
    profiles, _, domain, origin = allocation.load(frozen, row)
    part = geometry.Partition(profiles, domain, section=row["section"], origin_um=origin)
    original = pd.read_parquet(
        frozen.source(row["path"] + "/profiles.parquet"),
        columns=["lineage", "profile_id", "confidence", "n_cells", "profile_class", "length_um"],
    )
    old = original.loc[original.lineage == "blood"].sort_values("profile_id")
    length = part.table.original_length_um.to_numpy()
    require(np.allclose(length, old.length_um, rtol=1e-10, atol=1e-9), "Incorrect profile order")
    rings = sg.get_exterior_ring(part.polys)
    direct = part.keep & (old.confidence.to_numpy() == 1.0)
    multi = direct & (old.n_cells.to_numpy() >= 2) & sg.is_ring(rings)
    ring = multi & old.profile_class.eq("ring").to_numpy()
    selected = multi & (length >= 2 * min(protocol["length_um"]))
    total, idx, arc, ties = project(part, rings, selected, protocol["band_um"])
    previous = ROOT / "runs/cache/discovery/space" / row["section"]
    path = previous / "profiles.parquet"
    rec = receipt(previous / "base.json")
    require(sha(path) == rec["outputs"][str(path.relative_to(ROOT))], "Changed prior technical support")
    audit = pd.read_parquet(path, columns=["profile_id", "area_um2", "length_um"]).sort_values(
        "profile_id"
    )
    require(
        np.array_equal(part.table.profile_id[part.keep], audit.profile_id)
        and np.array_equal(total[part.keep], audit.area_um2)
        and np.allclose(length[part.keep], audit.length_um)
        and (total[part.keep] > 0).all(),
        "Profile geometry or area changed",
    )
    data = []
    for w in protocol["length_um"]:
        for strict in [False, True]:
            bins = np.floor(length / w).astype(int)
            mask = (ring if strict else multi) & (bins >= (4 if strict else 2))
            bins[~mask] = 0
            for offset in protocol["origins_in_bins"]:
                areas, seg = partition(idx, arc, length, bins, mask, offset)
                require(areas.sum() == total[mask].sum(), "Missing territory")
                data.append(
                    {
                        "w": w,
                        "strict": strict,
                        "origin": offset,
                        "profiles": int(mask.sum()),
                        "areas": areas,
                        "segments": seg,
                        "expected": expected(areas, seg, protocol["intensities"]),
                    }
                )
    funnel = {
        name: {
            "profiles": int(sel.sum()),
            "area_um2": int(total[sel].sum()),
            "length_um": float(length[sel].sum()),
        }
        for name, sel in [("intact", part.keep), ("direct", direct), ("multi", multi), ("ring", ring)]
    }
    writej(
        DIRECTORY / f"{i}.json",
        {
            "code": sha(__file__),
            "plan": sha(PLAN),
            "funnel": funnel,
            "data": data,
            "ties": ties,
            "i": i,
            "source": sha(path),
            "section": row["section"],
            "donor": row["donor"],
        },
    )
    print("Verified section index", i, "and", int(part.keep.sum()), "technical profile areas")


def collect():
    check()
    read(PLAN)
    _, roster, _ = allocation.setup()
    files = [read(DIRECTORY / f"{i}.json") for i in range(len(roster))]
    require(
        all(
            r["i"] == i
            and r["section"] == roster[i]["section"]
            and r["donor"] == roster[i]["donor"]
            and r["code"] == sha(__file__)
            and r["plan"] == sha(PLAN)
            for i, r in enumerate(files)
        ),
        "Rebuild geometry workers",
    )
    prior = read(PREVIOUS)
    people = len({r["donor"] for r in files})
    funnel = {
        k: {x: sum(r["funnel"][k][x] for r in files) for x in v} for k, v in files[0]["funnel"].items()
    }
    start = funnel["intact"]
    require(
        start["profiles"] == prior["totals"]["assigned_profiles"]
        and start["area_um2"] == prior["totals"]["primary_pixels"]
        and abs(start["length_um"] - prior["totals"]["length_um"]) < 1e-6
        and len(files) == prior["sections"]
        and people == prior["donors"],
        "Different geometry",
    )
    summaries = []
    for i, params in enumerate(files[0]["data"]):
        ent = [r["data"][i] for r in files]
        heads = {k: params[k] for k in ["w", "strict", "origin"]}
        require(all(all(v[k] == value for k, value in heads.items()) for v in ent), "Arc order")
        areas = np.concatenate([x["areas"] for x in ent])
        seg = np.concatenate([x["segments"] for x in ent])
        values = np.sum([x["expected"] for x in ent], axis=0)
        donors = {r["donor"] for r in files if r["data"][i]["profiles"]}
        summaries.append(
            {
                **heads,
                "profiles": sum(x["profiles"] for x in ent),
                "people": len(donors),
                "arcs": len(areas),
                "empty": int((areas == 0).sum()),
                "length_um": float(seg.sum()),
                "area_um2": int(areas.sum()),
                "area_per_um_p10_p50_p90": np.percentile(areas / seg, [10, 50, 90]).tolist()
                if len(areas)
                else None,
                "fraction": (values / seg.sum()).tolist() if len(seg) else None,
            }
        )
    result = {
        "people": people,
        "sections": len(files),
        "funnel": funnel,
        "settings": summaries,
        "code": sha(__file__),
        "plan": sha(PLAN),
        "prior": sha(PREVIOUS),
        "clinical_estimate": False,
        "input_digest": digest([r["source"] for r in files]),
        "tied_centers_at_smallest_width": sum(x["ties"] for x in files),
    }
    dest = OUT / "arcs.json"
    if dest.exists():
        require(read(dest) == result, "Technical arc results changed")
    else:
        writej(dest, result)
    print("Verified", sha(dest))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", action="store_true")
    if cli.parse_args().collect:
        collect()
    else:
        run(int(os.environ["SLURM_ARRAY_TASK_ID"]))
