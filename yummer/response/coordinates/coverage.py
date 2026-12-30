"""Expected occupied tumor area after global and local genic depth standardization."""

import numpy as np
import pandas as pd
from scipy.special import gammaln

from arborst.common import require, sha, tsv, writej

from ...core import SAMPLES, task
from . import HERE, RESULTS
from .aggregate import GROUPS, PLAN, SPOTS, grouped, load_main, offsets, ratio


def no_hit(n, c, draw):
    """Probability that a size-draw sample without replacement contains no marked molecules."""
    n, c = np.broadcast_arrays(n, c)
    require(0 <= draw and (n >= draw).all() and ((0 <= c) & (c <= n)).all(), "Bad draw")
    gaps = n - draw
    ok = gaps >= c
    misses = np.zeros(n.shape, dtype=float)
    misses[ok] = np.exp(
        gammaln((n - c)[ok] + 1)
        - gammaln(n[ok] + 1)
        + gammaln(gaps[ok] + 1)
        - gammaln((gaps - c)[ok] + 1)
    )
    misses[c == 0] = 1
    return misses


def occupancy(counts, misses):
    """Probability of retaining ≥2 distinct markers, or ≥1 molecule for a single-gene group."""
    total = counts.sum(axis=1, keepdims=True)
    none = misses(total).ravel()
    if counts.shape[1] == 1:
        p = 1 - none
    else:
        # For gene j, missing all other genes includes missing the whole set.
        only = misses(total - counts) - none[:, None]
        p = 1 - none - only.sum(axis=1)
        p[(counts > 0).sum(axis=1) < 2] = 0
    require(((p >= -1e-6) & (p <= 1 + 1e-6)).all(), "Probability out of range")
    return p.clip(0, 1)


def eligibility(f, width):
    n = PLAN["draw_per_um2"] * width**2
    ready = (f.area.to_numpy() >= SPOTS["min_support"] * width**2) & (f.genic.to_numpy() >= n)
    return n, ready


def coverage(f, fraction, width, oy, ox):
    draw, eligible = eligibility(f, width)
    area = f.area.to_numpy()
    n = f.genic.to_numpy()
    total = int(area.sum())
    included = int(area[eligible].sum())
    require(0 < fraction <= 1 and included > 0, "Thin or draw support")
    base = {
        "width_um": width,
        "y_offset": oy,
        "x_offset": ox,
        "n_squares": len(f),
        "area_um2": total,
        "retain": fraction,
        "draw": draw,
        "eligible_squares": int(eligible.sum()),
        "eligible_um2": included,
    }
    rows = []
    for key, genes in GROUPS.items():
        calls = f[genes].to_numpy()
        observed = (calls > 0).sum(axis=1) >= min(2, len(genes))
        thinned = occupancy(calls, lambda x: (1.0 - fraction) ** x)
        rarefied = occupancy(calls[eligible], lambda x: no_hit(n[eligible, None], x, draw))
        require(
            (thinned <= observed + 1e-6).all() and (rarefied <= observed[eligible] + 1e-6).all(),
            "Thinning increased occupancy",
        )
        occupied = int(area[observed].sum())
        signal = int(f.loc[observed, key].sum())
        rows.append(
            dict(
                **base,
                marker=key,
                observed_squares=int(observed.sum()),
                observed_um2=occupied,
                observed_pct=100 * occupied / total,
                equal_pct=100 * (thinned @ area) / total,
                draw_pct=100 * (rarefied @ area[eligible]) / included,
                eligible_observed_pct=100 * area[eligible & observed].sum() / included,
                counts_in_occupied=signal,
                in_occupied_mm2=ratio(1e6 * signal, occupied),
            )
        )
    return rows


def run(name):
    frame = load_main(name)
    rates = {}
    sources = {}
    for key in SAMPLES:
        qc = pd.read_csv(RESULTS / key / "quality.tsv", sep="\t").set_index(["mode", "region"])
        r = qc.loc[("Q20", "main")]
        rates[key] = r.genic / r.area_um2
        sources[key] = sha(RESULTS / key / "aggregate.json")
    require(np.isclose(rates[name], frame.genic.sum() / frame.area.sum()), "Overall genic density")
    fraction = min(rates.values()) / rates[name]
    out = []
    for width in PLAN["widths_um"]:
        for oy, ox in offsets(width):
            f = grouped(frame, width, oy, ox)
            out += coverage(f, fraction, width, oy, ox)
    dst = RESULTS / name / "coverage.tsv"
    df = pd.DataFrame(out)
    tsv(df, dst)
    writej(
        dst.with_suffix(".json"),
        {
            "sample": name,
            "inputs": sources,
            "plan": sha(HERE / "plan.json"),
            "code": sha(HERE / "coverage.py"),
            "density": rates,
            "retain": fraction,
            "result": sha(dst),
        },
    )
    print(name, "thinned fraction retained", fraction)
    print(
        df[
            (df.x_offset == 0)
            & (df.y_offset == 0)
            & df.marker.isin(["CD3", "T_core", "IFN", "cytotoxic", "division", "Ngf", "Arg1", "myeloid"])
        ][["marker", "width_um", "observed_pct", "equal_pct", "draw_pct", "eligible_um2"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run(SAMPLES[task()])
