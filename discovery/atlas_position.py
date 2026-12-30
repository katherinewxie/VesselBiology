"""Nearest annotated blood endothelial centroids. Distances are sample-local."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from arborst.common import require

VENOUS = ("VE3_Ven", "VE3_Ven_APLN+")
CAPILLARY = "VE4_Cap"
BLOOD = ("VE1_Art", "VE2", *VENOUS, CAPILLARY)
LINK_UM = 40


def components(xy):
    """Proxy for disconnected islands in one atlas sample. All cell classes enter."""
    p, q = cKDTree(xy).query_pairs(LINK_UM, output_type="ndarray").T
    graph = coo_matrix((np.ones(len(p), dtype=bool), (p, q)), shape=(len(xy), len(xy)))
    return connected_components(graph, directed=False, return_labels=True)[1]


def position(frame):
    """Measure one confirmed atlas subset at a time. Retain ambiguous assignments."""
    require("sample" not in frame or frame["sample"].nunique(dropna=False) == 1, "Crossed samples")
    label = frame.annotation.astype("string").fillna("")
    xy = frame[["x_um", "y_um"]].to_numpy(dtype=float)
    require(np.isfinite(xy).all(), "Invalid atlas coordinates")
    ve = label.isin(BLOOD).to_numpy(bool)
    kc = label.str.startswith("KC").to_numpy(bool)
    sweat = label.str.startswith("Sweat gland").to_numpy(bool)
    epithelium = kc | sweat
    require(ve.sum() >= 2, "Insufficient vascular centroids")
    d, idx = cKDTree(xy[ve]).query(xy, k=2)
    # Keep all endothelial anchors when assigning distance. VE1/VE2 may
    # preclude a subtype comparison even when VE3/VE4 are nearby.
    kind = np.select(
        [label.isin(VENOUS).to_numpy(bool), label.eq(CAPILLARY).to_numpy(bool)],
        [3, 4],
        default=0,
    )[ve]
    ties = np.abs(d[:, 1] - d[:, 0]) <= 1e-9
    nearest = np.where(ties, 0, kind[idx[:, 0]])
    nearest_two_agree = (nearest != 0) & (nearest == kind[idx[:, 1]])
    first = d[:, 0]
    island = components(xy)
    linked = island[ve][idx] == island[:, None]
    # A missing epithelial anchor means unknown depth, not sight of deep tissue.
    epi_distance = cKDTree(xy[epithelium]).query(xy)[0] if epithelium.any() else np.full(len(xy), np.inf)
    return {
        "xy": xy,
        "island": island,
        "connected": linked[:, 0],
        "connected_second": linked[:, 1],
        "ve": ve,
        "epithelial": epithelium,
        "distance": first,
        "second": d[:, 1],
        "subtype": nearest,
        "epithelial_distance": epi_distance,
        "same_type": nearest_two_agree,
        "tied": ties,
    }


def layout(frames):
    """Return coordinates and annotations in memory, with aggregate QC counts."""
    from .labels import atlas_flags

    data, audits = {}, {}
    for sample, frame in frames.items():
        geo = position(frame)
        flags = {k: v.to_numpy(bool) for k, v in atlas_flags(frame.annotation).items()}
        require(np.array_equal(geo["ve"], flags["blood"]), "Vascular labels disagree")
        flags["frc"] = frame.annotation.eq("F3: FRC-like").fillna(False).to_numpy(bool)
        missing = frame.annotation.isna().to_numpy()
        require(not (flags["frc"] & ~flags["fibroblast"]).any(), "Unexpected F3 annotation")
        nonve = ~geo["ve"] & ~geo["epithelial"] & ~missing
        near = nonve & (geo["distance"] > 0) & (geo["distance"] <= 85)
        audits[sample] = {
            "matched": len(frame),
            "unlabeled": int(missing.sum()),
            "ve": int(geo["ve"].sum()),
            "epithelial": int(geo["epithelial"].sum()),
            "nonve_nonepithelial": int(nonve.sum()),
            "samples_without_epithelium": int(not geo["epithelial"].any()),
            "within_85": int(near.sum()),
            "ties": int((near & geo["tied"]).sum()),
            "disconnected": int((near & ~geo["connected"]).sum()),
        }
        data[sample] = {**geo, **flags, "nonve": nonve}
    return data, audits


if __name__ == "__main__":
    from collections import Counter

    from .atlas_data import samples

    _, frames, _ = samples()
    _, audits = layout(frames)
    totals = Counter()
    for d in audits.values():
        totals.update(d)
    print(totals)
