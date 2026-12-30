"""End-to-end controlled examples on artificial contours. No biological inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shapely

from . import geometry
from .sim import sources
from .stats import multiplicity, paired_delta, require, rng
from .stats_count import arc_test, background, count_model, subtype
from .stats_h20 import aggregate, section_test
from .stats_paired import FLAGS, paired_analysis, paired_sensitivity

ARC_FILES = ("biology/geometry_arcs.py",)
PITCH = 2.5
SIDE = 750
BINS = 8


@dataclass
class Sample:
    donor: str
    biopsy: str
    condition: str
    level: int
    section: str
    fold: str
    scale: float
    labels: pd.DataFrame


def synthetic_inputs(plan):
    """A regular field of jittered vessels and independent synthetic cell sites."""
    seed = plan["simulation"]["demonstration_seed"]
    gen = rng(seed, "templates")
    xy = np.stack(np.meshgrid(75 + 150 * np.arange(5), 75 + 150 * np.arange(5)), axis=-1).reshape(-1, 2)
    xy = xy + gen.uniform(-8, 8, size=xy.shape)
    r = gen.uniform(8, 15, len(xy))
    profiles = pd.DataFrame(
        {
            "profile_id": [f"P{i:02d}" for i in range(len(xy))],
            "depth_um": xy[:, 1],
            "appendage_um": abs(xy[:, 0] - 370),
            "subtype": np.where(gen.random(len(xy)) < 0.5, "capillary", "venular"),
            "caliber_um": 2 * r,
            "lineage": "blood",
            "truncated": False,
            "geometry": shapely.buffer(shapely.points(xy), r, quad_segs=8),
        }
    )
    pos = gen.uniform(0, SIDE, size=(8000, 2))
    cells = pd.DataFrame(
        {
            "cell_id": np.arange(len(pos)),
            "x_um": pos[:, 0],
            "y_um": pos[:, 1],
            "depth_um": pos[:, 1],
            "appendage_um": abs(pos[:, 0] - 370),
        }
    )
    proximity = np.linalg.norm(pos[:, None, :] - xy[None, :, :], axis=-1) - r
    nearest = proximity.argmin(axis=1)
    samples = []
    for i in range(1, 10):
        donor = f"SYN-{i:02d}"
        donor_factor = float(rng(seed, donor).uniform(0.8, 1.15))
        for condition in ("lesion", "nonlesion", "week12"):
            if condition == "nonlesion" and i == 9:
                continue
            # Two donors with a second level plus one independent biopsy.
            repeats = [(1, 1)]
            if i in [1, 3] and condition != "nonlesion":
                repeats.append((1, 2))
            if i == 1 and condition == "lesion":
                repeats.append((2, 1))
            for b, level in repeats:
                biopsy = f"{donor}-{condition}-B{b}"
                section = f"{biopsy}-L{level}"
                g = rng(seed, section)
                scale = {"lesion": 1.0, "nonlesion": 0.95, "week12": [0.88, 0.97, 1.07][i % 3]}[
                    condition
                ]
                focal = np.zeros(len(xy), bool)
                focal[g.choice(len(xy), 5, replace=False)] = True
                wall = focal[nearest] & (proximity.min(axis=1) <= 40)
                # Cell identities are generated before marker status and held fixed under perturbation.
                immune = g.random(len(pos)) < 0.38
                fibro = (~immune) & (g.random(len(pos)) < 0.58)
                p = {"lesion": 0.23, "week12": 0.18, "nonlesion": 0.16}[condition]
                boost = {"lesion": 0.40, "week12": 0.17, "nonlesion": 0.01}[condition]
                tc = immune & (g.random(len(pos)) < donor_factor * (p + boost * wall))
                if condition == "week12" and i == 9:
                    tc[:] = False
                dc = immune & (~tc) & (g.random(len(pos)) < 0.18)
                q20 = g.poisson(0.12 + 0.22 * wall)
                pos_f = fibro & (q20 >= plan["allocation"]["ccl19_min_q20_molecules_per_fibroblast"])
                labels = pd.DataFrame(
                    {
                        "t_cell": tc,
                        "immune": immune,
                        "dendritic": dc,
                        "fibroblast": fibro,
                        "ccl19_positive": pos_f,
                    }
                )
                samples.append(
                    Sample(donor, biopsy, condition, level, section, f"holdout-{donor}", scale, labels)
                )
    return profiles, cells, samples


def template(profiles, cells, scale, variant):
    """Exact reallocation for shape, registration and tissue masks on the same cell sites."""
    p = profiles.copy()
    kind = {"erosion1": -1, "dilation1": 1}.get(variant, 0)
    p["caliber_um"] = p.caliber_um * scale + 2 * kind
    xy = shapely.get_coordinates(shapely.centroid(p.geometry.to_numpy()))
    if variant == "registration_shift":
        xy[:, 0] += 2.0
        p["appendage_um"] = abs(xy[:, 0] - 370)
    p["geometry"] = shapely.buffer(shapely.points(xy), p.caliber_um.to_numpy() / 2, quad_segs=8)
    size = int(SIDE / PITCH)
    support = np.ones((size, size), bool)
    edge = {"mild_crop": 720, "deep_crop": 660}.get(variant, SIDE)
    support[:, int(edge / PITCH) :] = False
    return geometry.allocate(
        p,
        cells,
        support,
        section="synthetic_template",
        pitch_um=PITCH,
        return_partition=scale == 1 and variant == "base",
    )


def _counts(cells, profiles):
    counts = {}
    ids = pd.Index(profiles.profile_id).get_indexer(cells.profile_id)
    require((ids >= 0).all(), "Unknown simulated assignment")
    for flag, label in geometry.LABELS.items():
        counts[label] = np.bincount(ids[cells[flag]], minlength=len(profiles))
    return counts


def measurements(allocation, sample, radius, plan):
    """Propagate subject labels to exact ownership, caching only unlabeled geometry."""
    c = allocation.cells.copy()
    flags = sample.labels.iloc[c.cell_id.to_numpy()]
    c[flags.columns] = flags.to_numpy()
    p = allocation.profiles.copy()
    p["section"] = c["section"] = sample.section
    for key in ("donor", "biopsy", "fold", "condition"):
        p[key] = getattr(sample, key)
    p["source"] = "synthetic"
    p["area_um2"] = allocation.shells.loc[
        allocation.shells.shell.eq(f"0-{radius}"), "area_um2"
    ].to_numpy()
    within = c[c.distance_um <= radius]
    p = p.assign(**_counts(within, p))
    p["n_cells"] = p.profile_id.map(within.profile_id.value_counts()).fillna(0).astype(int)
    p["ccl19_fraction"] = p.n_ccl19 / p.n_fibroblast.where(p.n_fibroblast > 0)
    ring = allocation.shells[allocation.shells.shell.eq("80-150")].copy()
    ring["section"] = sample.section
    ring = ring.assign(**_counts(c[c.shell == "80-150"], p))
    p = background(p, ring, plan)
    c["inflammation"] = c.profile_id.map(p.set_index("profile_id").inflammation)
    require(
        c.cell_id.is_unique
        and p.n_t.sum() == within.t_cell.sum()
        and p.n_cells.sum() == len(within)
        and np.isclose(p.length_um.sum(), allocation.audit["length_um"]),
        "Simulated geometry or count mismatch",
    )
    row = {
        "donor": sample.donor,
        "biopsy": sample.biopsy,
        "section": sample.section,
        "condition": sample.condition,
        "fold": sample.fold,
        "level_order": sample.level,
        "therapy": "dupilumab",
        **dict.fromkeys(FLAGS, True),
        "area_mm2": allocation.audit["eligible_area_um2"] * 1e-6,
        "length_mm": allocation.audit["length_um"] * 1e-3,
        "n_t": int(p.n_t.sum()),
        "n_t80": int(c.loc[c.distance_um <= 80, "t_cell"].sum()),
        "n_ccl19": int(p.n_ccl19.sum()),
        "band_area_mm2": float(p.area_um2.sum()) * 1e-6,
    }
    return p, c, row


def arc_counts(sectors, p, c):
    """Use projected arclength for cells and the identical arc convention for area."""
    from .geometry_arcs import arc_indices

    out = sectors.copy()
    q = c[c.within_40 & c.arc_um.notna()].copy()
    length = q.profile_id.map(p.set_index("profile_id").length_um)
    q["arc"] = arc_indices(q.arc_um, length, BINS)
    counts = q.groupby(["profile_id", "arc"], as_index=False)[["t_cell", "ccl19_positive"]].sum()
    counts = counts.rename(columns={"t_cell": "n_t", "ccl19_positive": "n_ccl19"})
    out = out.merge(counts, on=["profile_id", "arc"], how="left", validate="1:1")
    for k in ("n_t", "n_ccl19"):
        out[k] = out[k].fillna(0).astype(int)
        require(out[k].sum() == p[k].sum(), "Lost cells in simulated arc transfer")
    require(np.isclose(out.area_um2.sum(), p.area_um2.sum()), "Arc area drift")
    for key in ("section", "donor", "biopsy"):
        out[key] = p[key].iloc[0]
    return out


def simulation_corrections(d1, d2, plan):
    primary = d2["contrasts"]["week12_minus_lesion"]
    after = d2["contrasts"]["week12_minus_nonlesion"]
    before = d2["contrasts"]["lesion_minus_nonlesion"]
    secondary = {
        "composition": {
            k: d1[k]["p"] for k in ("immune", "dendritic", "lesion_minus_nonlesion", "block", "subtype")
        },
        "stromal": {k: d1[k]["p"] for k in ("ccl19", "arcs")},
        "treatment": {
            **{
                k: primary[k]["p"]
                for k in (
                    "wall_density",
                    "t_density",
                    "log_component_difference",
                    "absolute_log_component_difference",
                )
            },
            "lesion_minus_nonlesion": before["t_per_mm"]["p"],
            "week12_minus_nonlesion": after["t_per_mm"]["p"],
            "residual_ccl19": after["ccl19_density"]["p"],
            "residual_h20": d1["week12_minus_nonlesion"]["p"],
        },
    }
    return multiplicity(plan, d1["lesion"]["p"], primary["t_per_mm"]["p"], secondary)


def _scenario(sample, key):
    if key == "coverage":
        return "deep_crop" if sample.condition == "week12" else "mild_crop"
    if key == "equal_coverage":
        return "deep_crop"
    if key in ("dilation1", "erosion1", "registration_shift"):
        return key
    return "base"


def summarize_sensitivity(scenario, h, model, pair):
    return {
        "scenario": scenario,
        "n_h20": h["n_donors"],
        "mean_excess": h["mean_excess"],
        "h20_interval": h.get("interval"),
        "n_sections": h["n_sections"],
        "n_pairs": pair["n"],
        "t_per_mm": pair["estimate"],
        "t_per_mm_interval": pair["interval"],
        "ccl19_rr": model["rate_ratio"],
        "ccl19_interval": model["interval"],
        "ccl19_model": model["method"],
        "ccl19_reason": model["reason"],
        "ccl19_profiles": model["n_complete"],
        "ccl19_donors": model["n_donors"],
    }


def demonstrate(plan, cutoffs):
    """Exercise the full formulas and ownership code on a deterministic teaching example."""
    pins = sources(ARC_FILES)
    from .geometry_arcs import arc_areas

    profiles, cells, samples = synthetic_inputs(plan)
    cache = {}
    primary = {"lesion": [], "nonlesion": [], "week12": []}
    controls = {key: [] for key in ("immune", "dendritic", "block", "matched")}
    arcs = []
    sectors = None
    sensitivity = []
    d1 = {}
    d2 = {}
    for key in ["base", *plan["direction2"]["scenarios"]]:
        radius = {"radius20": 20, "radius80": 80}.get(key, plan["allocation"]["primary_um"])
        h = []
        lesions = []
        tables = []
        for s in samples:
            if key != "base" and s.condition == "nonlesion":
                continue
            if key == "one_level" and s.level != 1:
                continue
            variant = _scenario(s, key)
            memo = (s.scale, variant)
            if memo not in cache:
                cache[memo] = template(profiles, cells, *memo)
            a = cache[memo]
            p, c, row = measurements(a, s, radius, plan)
            tables.append(row)
            if s.condition == "lesion" or key == "base":
                stat = section_test(p, c, cutoffs, plan, radius=radius, curve=key == "base")
                if key == "base":
                    primary[s.condition].append(stat)
                if s.condition == "lesion":
                    h.append(stat)
                    lesions.append(p)
                    if key == "base":
                        for kind, collection in controls.items():
                            matched = kind == "matched"
                            collection.append(
                                section_test(
                                    p,
                                    c,
                                    cutoffs,
                                    plan,
                                    kind="composition" if matched else kind,
                                    radius=radius,
                                    matched=matched,
                                )
                            )
                        if sectors is None:
                            sectors = arc_areas(a, bins=BINS)
                        arcs.append(arc_counts(sectors, p, c))
        lesion = aggregate(h, plan, "h20:lesion")
        frame = pd.concat(lesions, ignore_index=True)
        model = count_model(frame, plan, caliber_qualified=True, marker_verified=True)
        paired = pd.DataFrame(tables)
        if key == "base":
            d1 = {
                "lesion": lesion,
                "ccl19": model,
                "subtype": subtype(frame, plan),
                "arcs": arc_test(pd.concat(arcs, ignore_index=True), plan, segments_qualified=True),
            }
            for name, batch in {**primary, **controls}.items():
                if name != "lesion":
                    d1[name] = aggregate(batch, plan, f"h20:{name}")
            # The matched subset and the other two time points are descriptive alone.
            for name in ("matched", "nonlesion", "week12"):
                d1[name].update(p=None, status="descriptive")
            for name in ("lesion", "week12"):
                label = f"{name}_minus_nonlesion"
                d1[label] = paired_delta(
                    *[
                        {r["donor"]: r["excess"] for r in d1[condition]["donors"]}
                        for condition in ("nonlesion", name)
                    ],
                    plan,
                    label,
                )
            d2 = paired_analysis(paired, plan, synthetic=True)
            effect = d2["contrasts"]["week12_minus_lesion"]["t_per_mm"]
        else:
            effect = paired_sensitivity(paired, plan, key, synthetic=True)
        sensitivity.append(summarize_sensitivity(key, lesion, model, effect))
        print("Synthetic demonstration", key, "complete", flush=True)
    hashes = sources(ARC_FILES)
    require(hashes == pins, "Arc module changed during run")
    return {
        "arc_sources": pins,
        "direction1": d1,
        "direction2": d2,
        "multiplicity": simulation_corrections(d1, d2, plan),
        "sensitivity": sensitivity,
        "demonstration": {
            "donors": len({s.donor for s in samples}),
            "biopsies": len({s.biopsy for s in samples}),
            "sections": len(samples),
            "profiles_per_template": len(profiles),
            "sites_per_template": len(cells),
            "templates": len(cache),
            "pitch_um": PITCH,
            "side_um": SIDE,
            "arc_bins": BINS,
            "missing_nonlesion": ["SYN-09"],
            "zero_week12": ["SYN-09"],
            "shapely": shapely.__version__,
            "geos": shapely.geos_version_string,
        },
    }
