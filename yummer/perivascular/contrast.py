"""Contrasts, distance standardization and within-image spatial sensitivity."""

import numpy as np
import pandas as pd

from arborst.common import require, tsv

from ..core import SAMPLES
from ..response.base import ratio
from .base import BANDS, HERE, PLAN, RESULTS, prior, save, setup
from .data import FACTORS, load

KEYS = ["group", "marker", "unit"]


def standardize(y, z, scale):
    """Symmetric decomposition across all distance intervals. Last axis holds bands."""
    mean = ratio(y.sum(-1), z.sum(-1)) * scale
    weight = ratio(z, z.sum(-1)[..., None])
    band = ratio(y, z) * scale[..., None]
    common = (weight[0] + weight[1]) / 2
    within = (band * common).sum(-1)
    change = (weight[1] - weight[0]) * band.mean(axis=0)
    mix = change.sum(-1)
    good = np.isfinite(mix)
    require(np.allclose((within[1] - within[0] + mix)[good], (mean[1] - mean[0])[good]), "Decomposition")
    return mean, within, mix


def aggregate(ledger, labels, width, shift):
    f = ledger.field.to_numpy()
    x, y = (f % 1000 + shift) // width, (f // 1000 + shift) // width
    where = y * 1000 + x
    ix = pd.MultiIndex.from_product([np.unique(where), BANDS])
    array = ledger.groupby([where, "band"])[labels].sum().reindex(ix, fill_value=0)
    return array.to_numpy(dtype=float).reshape(-1, 4, len(labels)).transpose(0, 2, 1)


def resample(u, v, raw, scale, rng):
    # Draw independent, identically weighted occupied blocks. Compare ratios of sums.
    n = len(raw)
    require(n >= 2, "Insufficient spatial blocks")
    reps = PLAN["draws"]
    repeats = rng.multinomial(n, np.ones(n) / n, size=reps)
    weights = np.vstack([np.ones(n), np.ones((n, n)) - np.eye(n), repeats])
    hist = (weights @ raw.reshape(n, -1)).reshape(len(weights), *raw.shape[1:])
    rates = ratio(hist[:, u], hist[:, v]) * scale[None, :, None]
    return hist[0, u], hist[0, v], rates[0], rates[1 : n + 1], rates[n + 1 :]


def bounds(x):
    q = np.nanquantile(x, [0.025, 0.975], axis=0)
    return q[0], q[1], np.isfinite(x).sum(0)


def contrasts(meta, output):
    summary = meta.copy()
    scale = meta.unit.map(FACTORS).to_numpy()
    y, z, point, omit, reps = zip(*output, strict=True)
    avg, matched, mix = standardize(np.stack(y), np.stack(z), scale)
    summary["distance_mix"] = mix
    for i, key in enumerate(["s", "r"]):
        summary[key + "_total"] = avg[i]
        summary[key + "_equal"] = matched[i]
        for col, x in enumerate(BANDS):
            summary[key + "_" + x] = point[i][:, col]
            summary[key + "_" + x + "_num"] = y[i][:, col].astype(int)
            summary[key + "_" + x + "_den"] = z[i][:, col].astype(int)
        summary[key + "_blocks"] = len(omit[i])
        summary[key + "_gradient"] = point[i][:, 0] - point[i][:, 2]
        values = reps[i][:, :, 0] - reps[i][:, :, 2]
        summary[key + "_lo"], summary[key + "_hi"], summary[key + "_finite"] = bounds(values)
        d = omit[i][:, :, 0] - omit[i][:, :, 2]
        summary[key + "_drop_min"] = np.nanmin(d, axis=0)
        summary[key + "_drop_max"] = np.nanmax(d, axis=0)
    summary["marginal"] = avg[1] - avg[0]
    summary["standard"] = matched[1] - matched[0]
    summary["gradient_change"] = summary.r_gradient - summary.s_gradient
    diff = reps[1] - reps[0]
    for k, delta in (
        ("near", diff[:, :, 0]),
        ("outer", diff[:, :, 2]),
        ("change", diff[:, :, 0] - diff[:, :, 2]),
    ):
        summary[k + "_lo"], summary[k + "_hi"], summary[k + "_finite"] = bounds(delta)
    summary["change_drop_min"] = summary.r_drop_min - summary.s_drop_max
    summary["change_drop_max"] = summary.r_drop_max - summary.s_drop_min
    return summary


def main():
    setup()
    receipts = [prior("measure", s) for s in SAMPLES]
    ledgers = [RESULTS / s / "ledger.tsv" for s in SAMPLES]
    sources = [*receipts, *ledgers, HERE / "data.py"]
    dat = load(SAMPLES[0])
    tab, defs = dat.counts()
    del dat
    keys = pd.DataFrame(list(defs), columns=KEYS)
    columns = ["area", *tab.columns]
    sel = [[columns.index(val[i]) for val in defs.values()] for i in [0, 1]]
    stages = [pd.read_csv(f, sep="\t") for f in ledgers]
    rng = np.random.default_rng(PLAN["seed"])
    outs = []
    for w, shift in [(4, 0), (4, 2), (2, 0), (6, 0)]:
        x = [
            resample(*sel, aggregate(d, columns, w, shift), keys.unit.map(FACTORS).to_numpy(), rng)
            for d in stages
        ]
        t = contrasts(keys, x)
        t["width"] = 200 * w
        t["offset"] = 200 * shift
        if (w, shift) == (4, 0):
            primary = t.copy()
            print(
                t.query(
                    "marker in ['division','IFN','Ccr2','Igf2bp1','glycolysis_hypoxia','has_T','Ccl2'] and group in ['tumor','myeloid','all']"
                )[
                    KEYS
                    + [
                        "marginal",
                        "standard",
                        "s_gradient",
                        "r_gradient",
                        "gradient_change",
                        "change_lo",
                        "change_hi",
                    ]
                ]
                .round(3)
                .to_string(index=False)
            )
        outs.append(t)
    tsv(primary, RESULTS / "contrasts.tsv")
    tsv(pd.concat(outs, ignore_index=True), RESULTS / "scales.tsv")
    save(
        "contrast",
        [RESULTS / "contrasts.tsv", RESULTS / "scales.tsv"],
        sources,
        measurements=len(keys),
        grids=len(outs),
        draws=PLAN["draws"],
    )


if __name__ == "__main__":
    main()
