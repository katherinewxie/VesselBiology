"""Post hoc overlap checks for residual differences inside broad tissue strata.

No model uses any vessel response. A sample-membership model only supplies descriptive
weights. Check the likelihood equations and effective support, including failures.
"""

import numpy as np
import pandas as pd
from scipy.special import expit

from arborst.common import require

from .compare import design
from .tiles import overlap

CONTEXT = ["edge_um", "immune", "matrix"]
DENSITY = [*CONTEXT, "cell_mm2"]
MODELS = {
    "context": CONTEXT,
    "activity": [*CONTEXT, "cycling"],
    "density": DENSITY,
    "depth": [*DENSITY, "median_counts"],
    "expanded": [*DENSITY, "median_counts", "cycling"],
}


def continuous(frames, columns):
    """Area-weighted logistic fit. Return weights with equal first moments or fail."""
    d = pd.concat(frames, ignore_index=True)
    which = np.repeat([0.0, 1.0], [len(t) for t in frames])
    keep = d.eligible.to_numpy(bool)
    y = which[keep]
    x = d.loc[keep, columns].to_numpy(float)
    if min(y.sum(), len(y) - y.sum()) < len(columns) + 1:
        return None
    require(np.isfinite(x).all(), "Invalid covariate")
    scale = x.std(axis=0)
    x = np.column_stack([np.ones(len(y)), (x - x.mean(axis=0)) / np.maximum(scale, 1e-12)])
    area = d.area.to_numpy()[keep] / np.square(d.width_um.to_numpy()[keep])
    # Large lattices sum up to a million contributions. Scale the numerical
    # tolerance with that sum and test the *normalized* moments independently.
    tol = max(1e-9, 1e-12 * area.sum())
    coef = np.zeros(x.shape[1])
    for _ in range(60):
        z = x @ coef
        p = expit(z)
        score = x.T @ (area * (y - p))
        if np.abs(score).max() < tol:
            break
        h = x.T @ ((area * p * (1 - p))[:, None] * x)
        if np.linalg.cond(h) > 1e12:
            return None
        step = np.linalg.solve(h, score)
        loss = area @ np.logaddexp(0, (1 - 2 * y) * z)
        for a in 0.5 ** np.arange(21):
            cur = area @ np.logaddexp(0, (1 - 2 * y) * (x @ (coef + a * step)))
            if cur <= loss + 1e-12 * (1 + loss):
                coef += a * step
                break
        else:
            return None
    else:
        return None
    w = np.zeros(len(d))
    w[keep] = area * expit((1 - 2 * y) * z)
    if w.sum() < 1e-5:
        return None
    if np.abs(x.T @ ((1 - 2 * y) * w[keep])).max() / w.sum() > 1e-8:
        return None
    return np.split(w, [len(frames[0])])


def assess(frames, models=MODELS):
    result = {}
    for name, cols in models.items():
        ws = continuous(frames, cols)
        info = design(frames, ws) if ws is not None else None
        if info is not None:
            info["columns"] = cols
            info["max_weight"] = [float(w.max() / w.sum()) for w in ws]
            info["weight90_tiles"] = [
                int(np.searchsorted(np.cumsum(np.sort(w)[::-1]), 0.90 * w.sum()) + 1) for w in ws
            ]
            info["weights"] = [w / w.sum() for w in ws]
            for col in cols:
                require(
                    np.isclose(info["balance"][0][col], info["balance"][1][col], atol=1e-7),
                    f"Mean balance failure {col}",
                )
        result[name] = info
    return result


def estimates(frames, include=("whole", "overlap", "context", "density")):
    """Recompute the intended support under each design, flagging lack of overlap."""
    out = []
    for method in include:
        if method == "whole":
            weights = [d.area.to_numpy() for d in frames]
        elif method == "overlap":
            weights = overlap(frames)[0]
        else:
            weights = continuous(frames, MODELS[method])
        row = {"design": method, "supported": False}
        if weights is not None and min(w.sum() for w in weights) > 0:
            row["supported"] = True
            for code, d, w in zip(["s", "r"], frames, weights, strict=True):
                row[code + "_eff"] = w.sum() ** 2 / (w @ w)
                row[code + "_area"] = d.area.to_numpy()[w > 0].sum() / 1e6
                for key in ("wall_pct", "direct_pct", "multi_pct", "profile_mm2", "multi_mm2", "ec_mm2"):
                    row[code + "_" + key] = np.average(d[key], weights=w)
            row["delta"] = row["r_wall_pct"] - row["s_wall_pct"]
            row["ratio"] = row["r_wall_pct"] / row["s_wall_pct"] if row["s_wall_pct"] > 0 else None
            row["profile_delta"] = row["r_profile_mm2"] - row["s_profile_mm2"]
        out.append(row)
    return out


def deletion(frames):
    """One square removed from one section at a time. Refit all weights after deletion."""
    rows = []
    for size in [400, 800, 1200]:
        n = size // 200
        for j, d in enumerate(frames):
            blocks = d.groupby([d.row // n, d.col // n], sort=True)
            for (r, c), block in blocks:
                pair = list(frames)
                pair[j] = d.drop(block.index).reset_index(drop=True)
                for est in estimates(pair):
                    rows.append(
                        dict(
                            est, side=j, row=int(r), col=int(c), size=size, removed_um2=block.area.sum()
                        )
                    )
    return pd.DataFrame(rows)
