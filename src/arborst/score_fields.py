"""Field measurements made only after the step-05 freeze.

This is the sole step that joins predictor output and reference instances.
Field-level context for differential error is read here, never by a predictor.
Only technical measurement errors are compared.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import metrics as met, profiles
from .common import DER, MAN, readj, readtsv, require, resolve
from .xenium import Grid

TREATMENTS = ("dilate_1um", "erode_1um", "empirical_TRE")
STRESS_METHODS = ("A", "B", "C")
DIST_KEYS = ("ref_d", "pred_d", "ref_w", "pred_w")


def sl(f):
    return np.s_[f.y_px : f.y_px + f.width_um, f.x_px : f.x_px + f.width_um]


def shifted_crop(a, f, delta=None, fill=0):
    """Translate raster x by dx and y by dy. Never wrap a section edge."""
    if delta is None:
        return a[sl(f)]
    dx, dy = np.rint(delta).astype(int)
    x, y = f.x_px - dx, f.y_px - dy
    w = f.width_um
    if x >= 0 and y >= 0 and x + w <= a.shape[1] and y + w <= a.shape[0]:
        return a[y : y + w, x : x + w]
    out = np.full((w, w), fill, a.dtype)
    x0, x1 = max(0, x), min(a.shape[1], x + w)
    y0, y1 = max(0, y), min(a.shape[0], y + w)
    if x1 > x0 and y1 > y0:
        out[y0 - y : y1 - y, x0 - x : x1 - x] = a[y0:y1, x0:x1]
    return out


def inputs(section, bundle, mode):
    return [
        DER / "inputs" / section / "grid.json",
        DER / "inputs" / section / "support.npz",
        DER / "inputs" / section / "cells.parquet",
        DER / "registration" / section / "landmarks.parquet",
        DER / "references" / section / "weak.npz",
        DER / "audit" / "matches" / (bundle + ".parquet"),
        MAN / "classes.tsv",
        DER / "geometry" / mode / section / "centroids.parquet",
    ]


def evaluator_cells(section, bundle):
    """Broad immune density for technical stratification, with no patient outcomes."""
    cells = pd.read_parquet(
        DER / "inputs" / section / "cells.parquet", columns=["cell_id", "x_um", "y_um"]
    )
    labels = pd.read_parquet(
        DER / "audit" / "matches" / (bundle + ".parquet"),
        columns=["cell_id", "annotation", "bundle", "error_um"],
    )
    require((labels.bundle == bundle).all() and (labels.error_um <= 0.001).all(), "Ambiguous cell key")
    labels = labels[["cell_id", "annotation"]]
    a = cells.merge(labels, how="left", on="cell_id", validate="1:1")
    names = readtsv(MAN / "classes.tsv", keep_default_na=False).set_index("label").group
    ann = a.annotation.astype("string")
    group = ann.map(names)
    require((ann.isna() | group.notna()).all(), "Annotation not inventoried")
    linked = ann.notna()
    immune = (
        group.isin(["T_cell", "dendritic"])
        | ann.isin(["Bcell", "Mast cell", "Monocyte", "NK", "Neutrophil", "Plasma cell"])
        | ann.str.startswith(("ILC", "Mac"), na=False)
    )
    return a[["x_um", "y_um"]].to_numpy(float), linked.to_numpy(bool), immune.to_numpy(bool)


def infer_context(xy, linked, immune, domain, grid, fields):
    """No cell identifiers or specific cell-class counts leave the evaluator."""
    in_domain = profiles.supported_points(xy, grid, domain, 0)
    rows = {}
    coords = {}
    for f in fields.itertuples():
        active = in_domain & met.inside(xy, (f.x_um, f.y_um), f.width_um)
        n = int(active.sum())
        m = int((linked & active).sum())
        area = int(domain[sl(f)].sum())
        require(area == f.valid_um2, "Sampling and scoring domains differ")
        usable = bool(n and m / n >= 0.50)
        rows[f.field_id] = dict(
            supported_cells=n,
            linked_cells=m,
            cell_coverage=met.ratio(m, n),
            immune_per_mm2=1e6 * float(immune[active].sum()) / area if usable else np.nan,
        )
        coords[f.field_id] = xy[active]
    return rows, coords


def local_residuals(section, fields):
    a = pd.read_parquet(
        DER / "registration" / section / "landmarks.parquet",
        columns=["role", "accepted", "x_um", "y_um", "ex_um", "ey_um", "tre_um", "fixed_id"],
    )
    a = a[a.accepted & a.role.eq("audit")].sort_values("fixed_id")
    require(len(a) and np.allclose(np.hypot(a.ex_um, a.ey_um), a.tre_um), "Missing held-out residuals")
    centers = fields[["x_um", "y_um"]].to_numpy() + fields.width_um.to_numpy()[:, None] / 2
    distance, loc = cKDTree(a[["x_um", "y_um"]].to_numpy()).query(centers)
    out = {}
    for fid, r, d in zip(fields.field_id, a.iloc[loc].itertuples(), distance, strict=True):
        out[fid] = dict(
            dx_um=float(r.ex_um),
            dy_um=float(r.ey_um),
            residual_um=float(r.tre_um),
            landmark_distance_um=float(d),
            landmark_id=r.fixed_id,
        )
    return out


def profile_summary(table, cfg):
    cols = {}
    for item in table.itertuples():
        small, large = cfg["diameter_breaks_um"]
        diameter = item.diameter_um
        size = "small" if diameter < small else "medium" if diameter < large else "large"
        angle = item.orientation_deg
        orient = (
            "round_or_uncertain"
            if not np.isfinite(angle)
            else ("horizontal" if min(angle, 180 - angle) <= 45 else "vertical")
        )
        cols[item.local_id] = dict(
            ref_diameter_um=diameter,
            ref_caliber_um=item.caliber_um,
            ref_clipped=item.truncated,
            orientation=orient,
            size=size,
        )
    return cols


@dataclass
class Outline:
    wall: np.ndarray
    lumen: np.ndarray
    filled: np.ndarray
    curve: met.Curve
    widths: dict
    table: pd.DataFrame

    @classmethod
    def build(cls, ids, masks, table, k, cfg):
        t = table[table.lineage == profiles.LINEAGES[k]]
        return cls(
            masks[2 * k],
            masks[2 * k + 1],
            profiles.filled_ids(ids[k]),
            met.Curve.from_wkb(t.outer_wkb, cfg["profiles"]["score_contour_step_um"]),
            t.set_index("local_id").caliber_um.to_dict(),
            t,
        )


def reference_masks(state, ids, domain, grid, section, cfg, variant):
    mask = state > 0
    if variant != "base":
        require(variant in ("erode_1um", "dilate_1um"), "Unexpected label perturbation")
        fn = cv2.erode if variant == "erode_1um" else cv2.dilate
        ids = np.zeros_like(ids)
        for k in (0, 1):
            h = 2 * k
            # Erode against explicit negatives only. Unknown pixels cannot seed
            # loss of a known wall. No opening or caliber is inferred after a
            # wall perturbation changes enclosure.
            source = mask[h] | (state[h] < 0) if variant == "erode_1um" else mask[h]
            m = fn(source.astype("uint8"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
            mask[h] = m & (state[h] >= 0)
            mask[h + 1] = False
            n, labels = cv2.connectedComponentsWithAlgorithm(
                mask[h].astype("uint8"), 8, cv2.CV_32S, cv2.CCL_WU
            )
            require(n - 1 <= np.iinfo(ids.dtype).max, "Perturbed instance ID overflow")
            ids[k] = labels
    table = profiles.vectorize(ids, mask, domain, grid, section, "protein_proxy", cfg)
    return [Outline.build(ids, mask, table, k, cfg) for k in (0, 1)]


def add_prefix(stats, source, prefix):
    stats.update({prefix + k: v for k, v in source.items()})


class SectionScore:
    """One fixed reference, shared coordinates and uncut curves across every method."""

    def __init__(self, section, fields, mode, cfg):
        self.cfg = cfg
        self.m = cfg["metrics"]
        self.section = section
        self.mode = mode
        self.grid = Grid(**readj(DER / "inputs" / section / "grid.json")["grid"])
        require(self.grid.pitch == 1, "Only the reference lattice may be scored")
        require(
            set(fields.section) == {section} and fields.bundle.nunique() == 1,
            "Different physical section",
        )
        self.fields = fields.copy()
        self.centroids = pd.read_parquet(DER / "geometry" / mode / section / "centroids.parquet")
        with np.load(DER / "inputs" / section / "support.npz") as masks:
            self.dermis = masks["dermis"]
            self.tissue = masks["tissue"]
        with np.load(DER / "references" / section / "weak.npz") as w:
            self.domain = w["domain"]
            self.state = w["state"]
            ids = w["ids"]
            stain = w["stain"]
            reg = w["registration"]
        self.known = self.state >= 0
        self.full_support = None
        cxy = self.centroids[["x_um", "y_um"]].to_numpy()
        self.centroid_targets = [
            self.centroids.loc[
                profiles.supported_points(cxy, self.grid, self.domain, self.m["context_margin_px"])
                & profiles.supported_points(cxy, self.grid, self.known[h], 0)
            ]
            for h in [0, 2]
        ]
        require(not self.known[:, ~self.domain].any(), "Invalid reference support")
        self.reference = {}
        self.parts = {}
        self.records = []
        self.instances = []
        self.pr = []
        self.meta = []
        self.centroid_rows = []
        self.coverage = []
        self.raw_columns = None
        values = evaluator_cells(section, fields.bundle.iloc[0])
        context, xys = infer_context(*values, self.domain, self.grid, self.fields)
        self.residuals = local_residuals(section, self.fields)
        self.names = {}
        self.coords = {}
        for variant in ["base", "dilate_1um", "erode_1um"]:
            alt = reference_masks(self.state, ids, self.domain, self.grid, section, cfg, variant)
            for k, ref in enumerate(alt):
                ref.curve = ref.curve.supported(
                    self.grid, self.domain, self.known[2 * k], self.m["context_margin_px"]
                )
                self.reference[variant, k] = ref
                self.parts[variant, k] = profile_summary(ref.table, self.m)
        for f in self.fields.itertuples():
            cut = sl(f)
            fid = f.field_id
            mean_registration = float(reg[cut][self.domain[cut]].mean(dtype=np.float64))
            for k, lin in enumerate(profiles.LINEAGES):
                h = 2 * k
                pos = stain[h][cut][self.state[h][cut] > 0]
                avg = float(np.mean(pos) / 255) if len(pos) else np.nan
                known_cells = xys[fid][profiles.supported_points(xys[fid], self.grid, self.known[h], 0)]
                self.coords[fid, k] = known_cells
                keys = dict(
                    section=section,
                    field_id=fid,
                    donor=f.donor,
                    lineage=lin,
                    condition=f.condition,
                    slide=f.scan,
                    depth=f.depth,
                    depth_um=f.depth_um,
                    sample=f.sample,
                    challenge=f.challenge,
                    weight=float(f.weight) if f.sample == "primary" else 1.0,
                    registration="high"
                    if mean_registration >= self.m["high_registration_weight"]
                    else "moderate",
                    stain="no_positive"
                    if not len(pos)
                    else "high"
                    if avg >= self.m["high_stain_confidence"]
                    else "moderate",
                )
                self.names[fid, k] = keys
                self.meta.append(
                    dict(
                        **keys,
                        **context[fid],
                        **self.residuals[fid],
                        reg_weight=mean_registration,
                        stain_positive=avg,
                        domain_um2=f.valid_um2,
                        known_um2=int(self.known[h][cut].sum()),
                        band_input_n=len(known_cells),
                    )
                )
                from .geometry import nearest_centroid

                count = met.bands(
                    nearest_centroid(known_cells, self.centroid_targets[k], lin),
                    self.reference["base", k].curve.distances(known_cells),
                    self.m["band_um"],
                    self.m["band_denominator_um"],
                )
                self.centroid_rows.append(dict(**keys, **count))

    def score(self, entry):
        d = resolve(entry.path)
        pred = profiles.load(d)
        require(
            pred.grid.to_dict() == self.grid.to_dict()
            and pred.section == self.section
            and pred.method == entry.method,
            "Prediction identity or corner mismatch",
        )
        primary = entry.role == "test" and entry.variant == "base" and entry.design in ("LODO", "pilot")
        variants = [entry.variant]
        if primary and entry.method in STRESS_METHODS:
            variants.extend(TREATMENTS)
        prob = None
        if self.mode == "full" and entry.variant == "base":
            if self.full_support is None:
                self.full_support = pred.support.copy()
            require(np.array_equal(self.full_support, pred.support), "Deployment supports differ")
        if primary and entry.method not in ("A", "union"):
            with np.load(d / "probability.npz") as z:
                require(np.array_equal(pred.support, z["support"]), "Probability support mismatch")
                prob = z["mean"]
                enabled = z["enabled"]
        if entry.role == "test" and entry.variant == "base":
            for h, target in enumerate(self.cfg["label_order"]):
                area = pred.support & ~pred.unknown[h]
                self.coverage.append(
                    dict(
                        section=self.section,
                        donor=entry.donor,
                        fold=entry.fold,
                        design=entry.design,
                        method=entry.method,
                        target=target,
                        tissue_um2=int(self.tissue.sum()),
                        dermis_um2=int(self.dermis.sum()),
                        registered_um2=int(self.domain.sum()),
                        common_um2=int(self.known[h].sum()),
                        supported_tissue_um2=int((pred.support & self.tissue).sum()),
                        called_dermis_um2=int((area & self.dermis).sum()),
                        called_common_um2=int((area & self.known[h]).sum()),
                        called_tissue_um2=int((area & self.tissue).sum()),
                        labeled_positive_um2=int((self.state[h] > 0).sum()),
                    )
                )
        for k in range(2):
            h = k * 2
            outer = Outline.build(pred.ids, pred.masks, pred.table, k, self.cfg)
            # Mask the predictor's own artificial crop edges but never censor
            # the reference on that basis. Misses from abstention must count.
            outer.curve = outer.curve.subset(
                profiles.supported_points(outer.curve.xy, self.grid, pred.support, 1)
            )
            predicted = outer.curve.supported(
                self.grid, self.domain, self.known[h], self.m["context_margin_px"]
            )
            active = pred.support & ~pred.unknown[h]
            for alt in variants:
                key = alt if alt in ("dilate_1um", "erode_1um") else "base"
                ref = self.reference[key, k]
                conditional_ref = ref.curve.subset(
                    profiles.supported_points(ref.curve.xy, self.grid, active, 0)
                )
                conditional_pred = predicted.subset(
                    profiles.supported_points(predicted.xy, self.grid, active, 0)
                )
                for f in self.fields.itertuples():
                    if entry.role == "validation" and f.sample != "primary":
                        continue
                    fid = f.field_id
                    keys = dict(
                        **self.names[fid, k],
                        fold=entry.fold,
                        design=entry.design,
                        method=entry.method,
                        role=entry.role,
                        variant=alt,
                    )
                    delta = None
                    pc = predicted
                    cp, cr = conditional_pred, conditional_ref
                    if alt == "empirical_TRE":
                        residual = self.residuals[fid]
                        delta = np.array([residual["dx_um"], residual["dy_um"]])
                        pc = outer.curve.shift(delta).supported(
                            self.grid, self.domain, self.known[h], self.m["context_margin_px"]
                        )
                        cp = pc.subset(profiles.supported_points(pc.xy - delta, self.grid, active, 0))
                        cr = ref.curve.subset(
                            profiles.supported_points(ref.curve.xy - delta, self.grid, active, 0)
                        )
                    origin = np.array([f.x_um, f.y_um])
                    stat, dist = met.boundaries(
                        pc, ref.curve, origin, f.width_um, self.m["tolerances_um"]
                    )
                    checks, _ = met.boundaries(cp, cr, origin, f.width_um, [5])
                    add_prefix(stat, checks, "cond_")
                    window = sl(f)
                    wall = shifted_crop(outer.wall, f, delta)
                    lumen = shifted_crop(outer.lumen, f, delta)
                    filled = shifted_crop(outer.filled, f, delta)
                    on = shifted_crop(active, f, delta)
                    lumen_on = ~shifted_crop(pred.unknown[h + 1], f, delta, fill=True)
                    support = shifted_crop(pred.support, f, delta)
                    known = self.known[h][window]
                    domain = self.domain[window]
                    stat.update(
                        domain_area=int(domain.sum()),
                        support_area=int((domain & support).sum()),
                        abstain_area=int((known & ~on).sum()),
                        lumen_abstain_area=int((self.known[h + 1][window] & ~lumen_on).sum()),
                    )
                    add_prefix(stat, met.pixels(wall, ref.wall[window], known), "wall_")
                    add_prefix(
                        stat, met.pixels(lumen, ref.lumen[window], self.known[h + 1][window]), "lumen_"
                    )
                    add_prefix(stat, met.pixels(wall, ref.wall[window], known & on), "conditional_wall_")
                    add_prefix(
                        stat,
                        met.pixels(lumen, ref.lumen[window], self.known[h + 1][window] & lumen_on),
                        "conditional_lumen_",
                    )
                    pairs, objs = met.instances(
                        filled,
                        ref.filled[window],
                        known,
                        self.m["instance_iou"],
                        self.m["split_merge_overlap"],
                    )
                    stat.update(pairs)
                    stat.update(met.amplitude(objs, ref.widths, outer.widths))
                    coords = self.coords[fid, k]
                    reference_distance = ref.curve.distances(coords)
                    stat["null_band_n"] = int(
                        (reference_distance <= self.m["band_denominator_um"]).sum()
                    )
                    stat["null_band_positives"] = int((reference_distance <= self.m["band_um"]).sum())
                    stat.update(
                        met.bands(
                            pc.distances(coords),
                            reference_distance,
                            self.m["band_um"],
                            self.m["band_denominator_um"],
                        )
                    )
                    if self.raw_columns is None:
                        self.raw_columns = list(stat)
                    require(set(stat) == set(self.raw_columns), "Missing field statistics")
                    self.records.append({**keys, **stat, **dist})
                    if primary and alt == "base":
                        for record in objs:
                            self.instances.append(
                                {**keys, **record, **self.parts[key, k][record["ref_id"]]}
                            )
                        if prob is not None:
                            for idx in [h, h + 1]:
                                if not enabled[idx]:
                                    continue
                                counts = met.pr_counts(
                                    prob[idx][window],
                                    self.state[idx][window] == 1,
                                    self.known[idx][window],
                                    support,
                                    self.m["pr_thresholds"],
                                )
                                for threshold, (n, p, r) in zip(
                                    self.m["pr_thresholds"], counts, strict=True
                                ):
                                    self.pr.append(
                                        {
                                            **keys,
                                            "label": self.cfg["label_order"][idx],
                                            "threshold": threshold,
                                            "pred": n,
                                            "tp": p,
                                            "ref": r,
                                        }
                                    )
