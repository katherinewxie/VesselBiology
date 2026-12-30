"""Count concentration beyond local cell opportunities on one tissue section."""

from __future__ import annotations

import numpy as np

from arborst.common import require
from biology.stats_h20 import h20, shuffled_counts

from . import stats

SETTINGS = ("base", "fine", "block", "join6", "join12", "radius20", "radius80", "capture")


def measure(t, profiles, name, setting, draws, seed):
    """Condition each candidate pool on anatomy and the observed number of targets."""
    require(setting in SETTINGS and name in ("t_immune", "immune_if"), "Focal choice")
    den = "immune" if name == "t_immune" else "pool"
    num = "t_cell" if name == "t_immune" else "immune"
    radius = {"radius20": 20, "radius80": 80}.get(setting, 40)
    c = t.loc[t[den] & (t.distance_um <= radius)].reset_index(drop=True)
    target = c[num].to_numpy()
    index = profiles.set_index("profile_id")
    code = index[setting] if setting.startswith("join") else np.arange(len(index))
    n = int(np.max(code)) + 1
    owner = np.asarray(code)[index.index.get_indexer(c.profile_id)]
    require(c.profile_id.isin(index.index).all(), "Lost ownership")
    width = 250 if setting == "fine" else 500
    keys = [
        c.support_component,
        c.depth,
        np.ceil(c.distance_um / 20),
        np.floor(c.x_um / width),
        np.floor(c.y_um / width),
    ]
    if setting == "capture":
        keys.append(c.qbin)
    strata = stats.codes(*keys)
    flags = {
        "eligible": len(c),
        "used1": int(target.sum()),
        "used0": int((~target).sum()),
        "strata": len(np.unique(strata)),
        "profiles": n,
        "top": (n + 4) // 5,
        "weight": 0.0,
        "left": None,
        "right": None,
        "delta": None,
        "movable": 0,
    }
    if n < 10 or target.sum() < 5 or target.all():
        return flags
    counts = np.bincount(owner[target], minlength=n)
    obs = float(h20(counts))
    shuffled, audit = shuffled_counts(
        c,
        owner,
        target,
        n,
        strata[:, None],
        draws,
        np.random.default_rng(seed),
        block_um=50 if setting == "block" else None,
    )
    null = h20(shuffled)
    mean = float(null.mean())
    return {
        **flags,
        "weight": float(audit["movable_cells"]),
        "left": obs,
        "right": mean,
        "delta": obs - mean,
        "movable": int(audit["movable_cells"]),
        "null_sd": float(null.std()),
        "null_mc_se": float(null.std() / np.sqrt(draws)),
        "draws": draws,
    }
