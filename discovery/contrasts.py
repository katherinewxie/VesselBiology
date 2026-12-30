"""Exploratory cell composition, nearest-wall specialization and stromal proximity."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from arborst.common import require

from . import stats

OUTCOMES = {
    "t_if": ("t_cell", "pool"),
    "immune_if": ("immune", "pool"),
    "t_immune": ("t_cell", "immune"),
    "f3_f": ("frc", "fibroblast"),
    "ccl19_rna": ("ccl", "rna_fibroblast"),
    "dc_immune": ("dendritic", "immune"),
    "mac_immune": ("macrophage", "immune"),
    "mast_immune": ("mast", "immune"),
}
RADIAL = tuple(OUTCOMES)
TYPE = RADIAL[:4]
ADHESION = RADIAL[:2]


def spatial(t, size=250, shift=0, *extra):
    return stats.codes(
        t.support_component,
        t.depth,
        np.floor((t.x_um + shift) / size),
        np.floor((t.y_um + shift) / size),
        *extra,
    )


def eligible_data(t, name):
    """Keep the RNA-only denominators distinct from matched atlas denominators."""
    num, den = OUTCOMES[name]
    if name != "ccl19_rna":
        require(not (t[den] & ~t.matched).any(), "Unknown atlas denominator")
    return t[num], t[den]


def radial(t, mode="base"):
    """A cell is counted once. Distance grouping uses the original physical centroid."""
    d = t.distance_um
    low, high, middle, limit = 0, 20, 40, 80
    size, shift, extras = 250, 0, []
    scope = np.ones(len(t), dtype=bool)
    if mode == "fine":
        size = 125
    elif mode == "coarse":
        size = 500
    elif mode == "shift":
        shift = 125
    elif mode == "gap":
        low = 5
    elif mode == "near10":
        high = 10
    elif mode == "near40":
        high, middle, limit = 40, 80, 150
    elif mode == "epithelial":
        scope &= t.epi_um.to_numpy() > 50
    elif mode == "deep":
        scope &= t.epi_um.to_numpy() >= 150
    elif mode == "capture":
        extras = [t.nonccl]
    elif mode == "supported":
        scope &= t.n_ve.to_numpy() > 0
    elif mode == "multiple":
        scope &= t.n_src.to_numpy() >= 2
    elif mode == "seed":
        d = t.seed_um
        high, middle, limit = 25, 45, 85
    else:
        require(mode in ("base", "same", "concordant", "ccl_two"), "Unknown radial option")
    key = stats.codes(t.profile_id) if mode == "same" else spatial(t, size, shift, *extras)
    left = (d > low) & (d <= high) & scope
    right = (d > middle) & (d <= limit) & scope
    result = {}
    for name in RADIAL:
        y, den = eligible_data(t, name)
        if name == "ccl19_rna":
            if mode == "concordant":
                den = den & t.fibroblast
            if mode == "ccl_two":
                y = t.CCL19 >= 2
        result["radial_" + name] = stats.match(left & den, right & den, y, key)
    # No cell assignment outside these outcomes is inferred from the reference.
    for name, y, den in [
        ("rna_t", t.rna_t, t.q20.ge(20)),
        ("rna_t_f", t.rna_t, t.rna_t | t.rna_fibroblast),
        ("cc_f", t.ccl, t.fibroblast),
        ("annotation", t.matched, np.ones(len(t), dtype=bool)),
        ("cd3", (t.CD3E + t.CD3G) > 0, t.q20.ge(20)),
        ("ccl_f3", t.ccl, t.frc),
        ("pericyte", t.pericyte, t.pericyte | t.pool),
    ]:
        result["check_" + name] = stats.match(left & den, right & den, y, key)
    return result


def typology(t, mode="base"):
    """Compare profile annotations on local common support, conditioning on cell radius."""
    d = t.distance_um
    valid = t.n_src.gt(0) & d.le(40)
    extra = [np.ceil(d / 10)]
    size = 500
    strict = t["type"]
    active = t.adhesion.ge(1)
    if mode == "fine":
        size = 250
    elif mode == "coarse":
        size = 1000
    elif mode == "gap":
        valid &= d.gt(5)
    elif mode == "near20":
        valid &= d.le(20)
    elif mode == "far":
        valid = t.n_src.gt(0) & d.gt(40) & d.le(80)
    elif mode == "size":
        extra += [np.digitize(t.length_um, [60, 120, 240])]
    elif mode == "capture":
        extra += [np.digitize(t.src_depth, [150, 300, 600])]
    elif mode == "unique":
        valid &= t.n_ve.eq(t.n_src) & t.n_src.eq(t.unique_src)
    elif mode == "multiple":
        valid &= t.n_src.ge(2)
    elif mode == "sele":
        active = t.sele.ge(1)
    elif mode == "same_type":
        valid &= strict.gt(0)
    elif mode == "same_n":
        extra += [t.n_src.clip(upper=3)]
    else:
        require(mode == "base", "Unknown profile option")
    result = {}
    for kind in ("type", "adhesion"):
        args = list(extra)
        if kind == "type":
            a, b = valid & strict.eq(3), valid & strict.eq(4)
            if mode in ("same_type", "sele"):
                continue
        else:
            a, b = valid & active, valid & ~active
            args += [t.n_src]  # exact multiplicity, before looking at expression
            if mode == "same_type":
                args += [strict]
        key = spatial(t, size, 0, *args)
        for name in TYPE if kind == "type" else ADHESION:
            event, den = eligible_data(t, name)
            result[kind + "_" + name] = stats.match(a & den, b & den, event, key)
        result["check_" + kind + "_rna"] = stats.match(
            a & (t.q20 >= 20), b & (t.q20 >= 20), t.rna_t, key
        )
    return result


def t_neighbor(t, r=30.0, target="t_cell"):
    """Indicator of another target cell within r, sharing the same closest profile."""
    xy = t[["x_um", "y_um"]].to_numpy()
    flag = t[target].to_numpy()
    present = np.zeros(len(t), bool)
    if len(t):
        i, j = cKDTree(xy).query_pairs(r, output_type="ndarray").T
        owners = t.profile_id.to_numpy()
        hit = owners[i] == owners[j]
        present[i[hit & flag[j]]] = True
        present[j[hit & flag[i]]] = True
    return present


def stroma(t, mode="base"):
    t = t[t.distance_um <= 40].reset_index(drop=True)
    f, exposed = t.rna_fibroblast.copy(), t.ccl
    if mode == "atlas":
        f = t.fibroblast
    elif mode == "both":
        f &= t.fibroblast
    elif mode == "noimmune":
        f &= ~t.immune
    elif mode == "two":
        exposed = t.CCL19.ge(2)
        f &= t.CCL19.ne(1)
    elif mode == "gap":
        t = t[t.distance_um > 5].reset_index(drop=True)
        f, exposed = t.rna_fibroblast, t.ccl
    elif mode not in ("base", "rna", "r20", "r40", "exact"):
        raise ValueError(mode)
    y = t_neighbor(t, {"r20": 20, "r40": 40}.get(mode, 30), "rna_t" if mode == "rna" else "t_cell")
    shell = np.ceil(t.distance_um / 10)
    k = spatial(t, 250, 0, shell, t.nonccl)
    within = stats.codes(t.profile_id, shell, t.nonccl) if mode == "exact" else stats.codes(t.profile_id)
    return {
        "ccl19_local": stats.match(f & exposed, f & ~exposed, y, k),
        "ccl19_same": stats.match(f & exposed, f & ~exposed, y, within),
    }
