"""Descriptive depth sensitivity via conditional sampling of observed transcripts."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from arborst import geometry
from arborst.common import readj, require, sha, tsv, writej

from ..core import CALL_GENES, private, protocol, task
from ..infer import inputs, predict, representative, section
from .domains import HERE, STEP, read_masks
from .matrices import MAIN, O, T
from .measure import at_grid, quantify

ADDED = readj(HERE / "checks.json")


def calibrate(source, other, all_counts):
    """Map source quantiles to a common lower envelope. Use midranks for ties."""
    own = np.sort(source)
    target = np.sort(other)
    left = np.searchsorted(own, all_counts, side="left")
    right = np.searchsorted(own, all_counts, side="right")
    q = (left + right) / (2 * len(own))
    assignment = target[np.minimum((q * len(target)).astype(int), len(target) - 1)]
    return np.minimum(all_counts, assignment)


def marginal(x, totals, draws, rng):
    """Sequential hypergeometric counts, marginalizing the non-marker category."""
    require(
        ((draws >= 0) & (draws <= totals)).all() and (x.sum(axis=1) <= totals).all(),
        "Invalid cell depth",
    )
    remaining = totals.copy()
    n = draws.copy()
    result = np.zeros_like(x)
    for j, counts in enumerate(x.T):
        take = (n > 0) & (counts > 0)
        s = rng.hypergeometric(counts[take], remaining[take] - counts[take], n[take])
        result[take, j] = s
        n[take] -= s
        remaining -= counts
    require((result <= x).all() and (n <= remaining).all(), "Molecule sampling mismatch")
    return result


def execute(i):
    cv2.setNumThreads(2)
    index, draw = i % 2, i // 2
    require(0 <= draw < ADDED["draws"], "Invalid thinning replicate")
    name = MAIN[index]
    grid, cells, nuc = inputs(name)
    yy = (cells.y_um.to_numpy() // STEP).astype(int)
    xx = (cells.x_um.to_numpy() // STEP).astype(int)
    main = read_masks(name)["main"]
    inside = cells.main.to_numpy() & main[yy, xx]
    x = cells[CALL_GENES].to_numpy("i8")
    totals = cells.transcript_counts.to_numpy("i8")
    ref = pd.read_parquet(
        T / MAIN[1 - index] / "local_cells.parquet", columns=["region", "transcript_counts"]
    )
    target = ref.loc[ref.region, "transcript_counts"].to_numpy("i8")
    n = calibrate(totals[inside], target, totals)
    generator = np.random.default_rng([ADDED["seed"], i])
    subsampled = marginal(x, totals, n, generator)
    cells.loc[:, CALL_GENES] = subsampled.astype("i4")
    data = section(name, "base", grid, cells, nuc)
    features = geometry.build_features(data, protocol())
    r, _ = predict(features, 8)
    ids = r.ids[0]
    p = r.table.copy()
    p[["anchor_x_um", "anchor_y_um"]] = grid.physical(representative(ids))
    s = at_grid(ids, np.r_[0, p.n_cells.to_numpy()], features.raw[0], r.unknown[0], p, r.support)
    overview = quantify(s, main)
    require(n[inside].sum() <= totals[inside].sum(), "Excess molecules")
    out = private(T / "matched")
    values = dict(
        sample=name,
        replicate=draw,
        task=i,
        n=inside.sum(),
        genes=len(CALL_GENES),
        rna_before=totals[inside].sum(),
        rna_after=n[inside].sum(),
        changed=((n < totals) & inside).sum(),
        markers_before=x[inside].sum(),
        markers_after=subsampled[inside].sum(),
        **overview,
    )
    for pct in [10, 25, 50, 75, 90]:
        values["p" + str(pct)] = np.percentile(n[inside], pct)
    writej(
        out / f"draw{i}.json",
        {
            "program": sha(Path(__file__)),
            "plan": sha(HERE / "checks.json"),
            "mask": sha(O / "boundary.json"),
            "source": [sha(T / v / "local_cells.parquet") for v in MAIN],
            "observed": values,
        },
    )
    print(name, draw, overview["wall_pct"], overview["profile_mm2"], values["p50"])


def combine():
    f = T / "matched"
    records = []
    for i in range(2 * ADDED["draws"]):
        q = readj(f / f"draw{i}.json")
        require(
            q["observed"]["task"] == i
            and q["program"] == sha(Path(__file__))
            and q["mask"] == sha(O / "boundary.json")
            and q["plan"] == sha(HERE / "checks.json")
            and q["source"] == [sha(T / v / "local_cells.parquet") for v in MAIN],
            "Rerun paired seeds",
        )
        records.append(q["observed"])
    d = pd.DataFrame(records)
    require(d.groupby("sample").replicate.nunique().min() == ADDED["draws"], "Incomplete depth stresses")
    tsv(d, O / "equalized.tsv")
    return d


if __name__ == "__main__":
    execute(task())
