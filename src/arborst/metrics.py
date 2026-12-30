"""Stage I scoring primitives on fixed support.

A row contains sufficient statistics for one field. Do not average field F1s.
Lengths and inverse probabilities enter before any donor-level ratios. Areas
are on the 1 µm reference lattice even when a sensitivity uses a different pitch.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import shapely
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .common import require
from .profiles import supported_points


def ratio(a, b):
    return float(a / b) if b > 0 else np.nan


def harmonic(precision, recall, n_pred, n_ref):
    """Retain a one-sided failure. Simultaneously empty domains carry no F1."""
    if not n_pred and not n_ref:
        return np.nan
    if not n_pred or not n_ref or precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def quantiles(values, weights, probs=(0.5, 0.9, 0.95)):
    values = np.asarray(values)
    weights = np.asarray(weights, dtype=float)
    require(
        values.shape == weights.shape and np.isfinite(weights).all() and (weights >= 0).all(),
        "Bad length weights",
    )
    keep = np.isfinite(values) & (weights > 0)
    if not keep.any():
        return np.full(len(probs), np.nan)
    values, weights = values[keep], weights[keep]
    order = np.argsort(values)
    cw = np.cumsum(weights[order])
    return values[order[np.searchsorted(cw, np.asarray(probs) * cw[-1]).clip(0, len(order) - 1)]]


@dataclass
class Curve:
    """Uniform source quadrature with exact target segments for each retained bin.

    When a bin spans a vertex, split its target geometry at the vertex. This
    avoids both straight chords and the positive distance bias of matching
    midpoint to midpoint. A hand-constructed point cloud has no segments.
    """

    xy: np.ndarray
    length: np.ndarray
    segments: np.ndarray | None = None
    owner: np.ndarray | None = None

    def __post_init__(self):
        self.xy = np.asarray(self.xy, dtype=float).reshape(-1, 2)
        self.length = np.asarray(self.length, dtype=float)
        require(
            self.length.shape == (len(self.xy),)
            and np.isfinite(self.xy).all()
            and np.isfinite(self.length).all()
            and (self.length > 0).all(),
            "Invalid exterior",
        )
        if self.segments is not None:
            require(
                self.segments.shape == (len(self.owner), 2, 2)
                and np.isfinite(self.segments).all()
                and ((self.owner >= 0) & (self.owner < len(self.xy))).all(),
                "Invalid target geometry",
            )

    @classmethod
    def from_wkb(cls, parts, step):
        require(step > 0, "Invalid sampling step")
        points, lengths, pieces, bins = [], [], [], []
        offset = 0
        for geometry in parts:
            geom = shapely.from_wkb(geometry) if isinstance(geometry, bytes) else geometry
            for line in shapely.get_parts(geom):
                require(line.geom_type in ("LinearRing", "LineString"), "Use exterior lines")
                xy = shapely.get_coordinates(line)
                if len(xy) < 2:
                    continue
                pos = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
                if not pos[-1]:
                    continue
                n = int(np.ceil(pos[-1] / step))
                width = pos[-1] / n
                mid = (np.arange(n) + 0.5) * width
                points.append(np.column_stack([np.interp(mid, pos, v) for v in xy.T]))
                lengths.append(np.full(n, width))
                split = np.unique(np.r_[pos, np.arange(1, n) * width])
                nodes = np.column_stack([np.interp(split, pos, v) for v in xy.T])
                pieces.append(np.stack([nodes[:-1], nodes[1:]], axis=1))
                bins.append(
                    offset + np.minimum(n - 1, ((split[:-1] + split[1:]) / (2 * width)).astype(int))
                )
                offset += n
        if not offset:
            return cls([], [])
        return cls(*(np.concatenate(v) for v in (points, lengths, pieces, bins)))

    @cached_property
    def tree(self):
        if self.segments is not None:
            return shapely.STRtree(shapely.linestrings(self.segments))
        return cKDTree(self.xy)

    def subset(self, keep):
        if self.segments is None:
            return Curve(self.xy[keep], self.length[keep])
        keep = np.asarray(keep, bool)
        take = keep[self.owner]
        lookup = np.cumsum(keep) - 1
        return Curve(self.xy[keep], self.length[keep], self.segments[take], lookup[self.owner[take]])

    def shift(self, xy):
        return Curve(
            self.xy + xy, self.length, None if self.segments is None else self.segments + xy, self.owner
        )

    def supported(self, grid, domain, known, margin=1):
        ok = supported_points(self.xy, grid, domain, margin)
        ok &= supported_points(self.xy, grid, known, 0)
        return self.subset(ok)

    def inside(self, origin, w):
        # The in-field source contributes only quadrature samples.
        keep = inside(self.xy, origin, w)
        return Curve(self.xy[keep], self.length[keep])

    def distances(self, xy):
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if not len(xy) or not len(self.xy):
            return np.full(len(xy), np.inf)
        if self.segments is None:
            return self.tree.query(xy, workers=1)[0]
        idx, ds = self.tree.query_nearest(shapely.points(xy), all_matches=False, return_distance=True)
        require(len(ds) == len(xy), "Missing target distance")
        out = np.empty(len(xy))
        out[idx[0]] = ds
        return out


def inside(xy, origin, w):
    return ((xy >= origin) & (xy < np.asarray(origin) + w)).all(1)


def boundaries(pred, ref, origin, width, tolerances):
    """Query the whole supported opposite curve for each *in-field* sample."""
    stats = {}
    dist = {}
    for k, src, target in (("pred", pred, ref), ("ref", ref, pred)):
        local = src.inside(origin, width)
        d = target.distances(local.xy)
        w = local.length
        stats[k + "_um"] = float(w.sum())
        stats[k + "_unpaired_um"] = float(w[~np.isfinite(d)].sum())
        for t in tolerances:
            stats[k + f"_hit{t}_um"] = float(w[d <= t].sum())
        dist[k + "_d"] = d
        dist[k + "_w"] = w
    return stats, dist


def bands(pred_distances, ref_distances, cutoff=40, maximum=80):
    """Assess identical cells. An absent boundary is infinitely far away."""
    p = np.asarray(pred_distances)
    r = np.asarray(ref_distances)
    require(
        p.shape == r.shape and (p >= 0).all() and (r >= 0).all() and 0 < cutoff < maximum,
        "Bad band inputs",
    )
    use = (p <= maximum) | (r <= maximum)
    pos = p[use] <= cutoff
    actual = r[use] <= cutoff
    return {
        "band_n": int(use.sum()),
        "band_tp": int((pos & actual).sum()),
        "band_fp": int((pos & ~actual).sum()),
        "band_fn": int((~pos & actual).sum()),
        "band_tn": int((~pos & ~actual).sum()),
    }


def overlap(pred, ref, known):
    """Compact local contingency table. ID zero denotes background."""
    require(pred.shape == ref.shape == known.shape and known.dtype == bool, "Instance lattice mismatch")
    require(
        np.issubdtype(pred.dtype, np.integer) and np.issubdtype(ref.dtype, np.integer),
        "IDs must be integers",
    )
    use = known & ((pred != 0) | (ref != 0))
    p = pred[use]
    r = ref[use]
    require((p >= 0).all() and (r >= 0).all(), "Negative instance ID")
    pp, ip = np.unique(np.r_[0, p], return_inverse=True)
    rr, ir = np.unique(np.r_[0, r], return_inverse=True)
    n, m = len(pp), len(rr)
    cross = np.bincount(ip[1:] * m + ir[1:], minlength=n * m).reshape(n, m)
    intersection = cross[1:, 1:]
    p_area = cross[1:, :].sum(1)[:, None]
    r_area = cross[:, 1:].sum(0)[None, :]
    iou = intersection / (p_area + r_area - intersection)
    shared = intersection / np.minimum(p_area, r_area)
    return pp[1:], rr[1:], iou, shared


def match(iou, threshold):
    """Lexicographically maximize number of pairs then summed IoU."""
    require(iou.ndim == 2 and 0 < threshold <= 1 and ((iou >= 0) & (iou <= 1)).all(), "Bad IoU")
    ok = iou >= threshold
    # Any additional eligible pair outweighs at most min(N, M) IoU units.
    benefit = np.where(ok, min(iou.shape) + 1 + iou, 0)
    p, r = linear_sum_assignment(benefit, maximize=True)
    keep = ok[p, r]
    return p[keep], r[keep]


def instances(pred, ref, known, thresholds=(0.5, 0.25), split_overlap=0.1):
    pp, rr, iou, shared = overlap(pred, ref, known)
    adjacency = shared >= split_overlap
    deg_p = adjacency.sum(1)
    deg_r = adjacency.sum(0)
    stats = {
        "n_pred": len(pp),
        "n_ref": len(rr),
        "splits": int((deg_r > 1).sum()),
        "merges": int((deg_p > 1).sum()),
        "empty_n": int(len(rr) == 0 and known.any()),
        "empty_fp": len(pp) if len(rr) == 0 else 0,
        "empty_um2": int(known.sum()) if len(rr) == 0 else 0,
    }
    records = {int(v): {"ref_id": int(v), "degree": int(deg_r[i])} for i, v in enumerate(rr)}
    for threshold in thresholds:
        suffix = str(round(100 * threshold))
        p, r = match(iou, threshold)
        stats["tp" + suffix] = len(p)
        for row in records.values():
            row["pred_id" + suffix] = 0
            row["iou" + suffix] = np.nan
        for a, b in zip(p, r, strict=True):
            row = records[int(rr[b])]
            row["pred_id" + suffix] = int(pp[a])
            row["iou" + suffix] = float(iou[a, b])
    return stats, list(records.values())


def pixels(pred, ref, known):
    require(
        pred.shape == ref.shape == known.shape and all(a.dtype == bool for a in (pred, ref, known)),
        "Use boolean class masks and label validity",
    )
    return {
        "area": int(known.sum()),
        "pred": int((pred & known).sum()),
        "ref": int((ref & known).sum()),
        "tp": int((pred & ref & known).sum()),
    }


def pr_counts(probs, ref, known, available, thresholds):
    """Sweep raw sigmoid scores. A missing prediction is a negative at all thresholds."""
    require(probs.shape == ref.shape == known.shape == available.shape, "Prediction score mismatch")
    obs = known & available
    raw = probs[obs]
    thresholds = np.asarray(thresholds, dtype=raw.dtype)
    require(np.all((0 <= raw) & (raw <= 1)), "Invalid probability")
    y = ref[obs]
    ordered = np.sort(raw)
    pos = np.sort(raw[y])
    return np.stack(
        [
            len(ordered) - np.searchsorted(ordered, thresholds),
            len(pos) - np.searchsorted(pos, thresholds),
            np.full(len(thresholds), int(ref[known].sum())),
        ],
        axis=1,
    )


def amplitude(pairs, ref, pred):
    """Absolute paired errors only where both matched profiles have resolved caliber."""
    out = {"n_pair_width": 0, "ref_width_sum": 0.0, "pred_width_sum": 0.0, "abs_width_sum": 0.0}
    for row in pairs:
        if not row["pred_id50"]:
            continue
        r = ref[row["ref_id"]]
        p = pred[row["pred_id50"]]
        if not (np.isfinite(r) and np.isfinite(p)):
            continue
        out["n_pair_width"] += 1
        out["ref_width_sum"] += float(r)
        out["pred_width_sum"] += float(p)
        out["abs_width_sum"] += abs(float(r - p))
    return out


def boundary_ratios(stats, tolerances):
    s = stats
    out = {}
    for t in tolerances:
        p = ratio(s[f"pred_hit{t}_um"], s["pred_um"])
        r = ratio(s[f"ref_hit{t}_um"], s["ref_um"])
        out[f"precision_{t}um"] = p
        out[f"recall_{t}um"] = r
        out[f"boundary_f1_{t}um"] = harmonic(p, r, s["pred_um"], s["ref_um"])
    return out


def distance_ratios(distrows, weights):
    """Weighted empirical distribution with an explicit unpaired-length ledger."""
    out = {}
    for k in ("pred", "ref"):
        d = np.concatenate([v[k + "_d"] for v in distrows])
        l = np.concatenate([v[k + "_w"] * w for v, w in zip(distrows, weights, strict=True)])
        q = quantiles(d, l)
        for name, value in zip(("median", "p90", "p95"), q, strict=True):
            out[k + "_to_" + ("ref" if k == "pred" else "pred") + "_" + name + "_um"] = value
    out["hd95_um"] = float(np.maximum(out["pred_to_ref_p95_um"], out["ref_to_pred_p95_um"]))
    return out


def band_ratios(s):
    tp, fp, fn, tn = (s["band_" + k] for k in ("tp", "fp", "fn", "tn"))
    return {
        "band_agreement": ratio(tp + tn, s["band_n"]),
        "band_recall": ratio(tp, tp + fn),
        "band_false_inclusion": ratio(fp, fp + tn),
        "band_false_discovery": ratio(fp, fp + tp),
        "band_false_exclusion": ratio(fn, tp + fn),
        "band_disagreement": ratio(fp + fn, s["band_n"]),
        "band_signed_bias": ratio(fp - fn, s["band_n"]),
        "band_fraction_pred": ratio(tp + fp, s["band_n"]),
        "band_fraction_ref": ratio(tp + fn, s["band_n"]),
        "band_total": s["band_n"],
        "band_pred": tp + fp,
        "band_ref": tp + fn,
    }


def ratios(s, m):
    """Reduce an already length/area/design-weighted set of sufficient statistics."""
    out = boundary_ratios(s, m["tolerances_um"])
    out.update(band_ratios(s))
    for t in m["instance_iou"]:
        k = str(round(100 * t))
        hits = s["tp" + k]
        out["matched_" + k] = hits
        out["instance_f1_" + k] = ratio(2 * hits, s["n_pred"] + s["n_ref"])
        out["instance_precision_" + k] = ratio(hits, s["n_pred"])
        out["instance_recall_" + k] = ratio(hits, s["n_ref"])
        out["missed_" + k] = s["n_ref"] - hits
        out["false_positive_mm2_" + k] = ratio(1e6 * (s["n_pred"] - hits), s["wall_area"])
    out.update(
        {
            "split_rate": ratio(s["splits"], s["n_ref"]),
            "merge_rate": ratio(s["merges"], s["n_pred"]),
            "empty_false_positive_mm2": ratio(1e6 * s["empty_fp"], s["empty_um2"]),
            "signed_length_error_um": s["pred_um"] - s["ref_um"],
            "absolute_length_error_um": abs(s["pred_um"] - s["ref_um"]),
            "relative_length_error": ratio(s["pred_um"] - s["ref_um"], s["ref_um"]),
            "absolute_relative_length_error": ratio(abs(s["pred_um"] - s["ref_um"]), s["ref_um"]),
            "relative_count_error": ratio(s["n_pred"] - s["n_ref"], s["n_ref"]),
            "absolute_relative_count_error": ratio(abs(s["n_pred"] - s["n_ref"]), s["n_ref"]),
            "absolute_count_error": abs(s["n_pred"] - s["n_ref"]),
            "absolute_band_bias": abs(out["band_signed_bias"]),
            "relative_band_error": ratio(s["band_fp"] - s["band_fn"], out["band_ref"]),
            "absolute_relative_band_error": ratio(abs(s["band_fp"] - s["band_fn"]), out["band_ref"]),
            "absolute_band_count_error": abs(s["band_fp"] - s["band_fn"]),
            "caliber_mae_um": ratio(s["abs_width_sum"], s["n_pair_width"]),
            "known_fraction": ratio(s["wall_area"], s["domain_area"]),
            "abstained_fraction": ratio(s["abstain_area"], s["wall_area"]),
            "lumen_abstained_fraction": ratio(s["lumen_abstain_area"], s["lumen_area"]),
            "deployment_coverage": ratio(s["support_area"], s["domain_area"]),
            "selective_f1_5um": boundary_ratios(
                {k[5:]: v for k, v in s.items() if k.startswith("cond_")}, [5]
            )["boundary_f1_5um"],
            "caliber_error_um": ratio(s["pred_width_sum"] - s["ref_width_sum"], s["n_pair_width"]),
            "caliber_relative_error": ratio(
                s["pred_width_sum"] - s["ref_width_sum"], s["ref_width_sum"]
            ),
            "caliber_relative_mae": ratio(s["abs_width_sum"], s["ref_width_sum"]),
        }
    )
    for k in ("ref", "pred"):
        out["length_" + k + "_mm_per_mm2"] = ratio(1000 * s[k + "_um"], s["wall_area"])
        out["count_" + k + "_per_mm2"] = ratio(1e6 * s["n_" + k], s["wall_area"])
        out["caliber_" + k + "_um"] = ratio(s[k + "_width_sum"], s["n_pair_width"])
    for cls in ("wall", "lumen", "conditional_wall", "conditional_lumen"):
        p, r, tp = (s[cls + "_" + a] for a in ("pred", "ref", "tp"))
        out[cls + "_dice"] = ratio(2 * tp, p + r)
        out[cls + "_iou"] = ratio(tp, p + r - tp)
        out[cls + "_precision"] = ratio(tp, p)
        out[cls + "_recall"] = ratio(tp, r)
    for k in (
        "n_ref",
        "n_pred",
        "ref_um",
        "pred_um",
        "ref_unpaired_um",
        "pred_unpaired_um",
        "splits",
        "merges",
        "empty_n",
        "empty_fp",
        "empty_um2",
        "wall_area",
        "lumen_area",
        "lumen_ref",
        "lumen_pred",
        "wall_ref",
        "wall_pred",
        "lumen_abstain_area",
        "n_pair_width",
        "domain_area",
        "support_area",
        "abstain_area",
    ):
        out[k] = s[k]
    return out
