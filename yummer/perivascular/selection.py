"""Separate loss of common support and changes of stratum weight from conditional matching."""

import numpy as np
import pandas as pd

from arborst.common import readj, require, tsv

from ..core import SAMPLES
from .base import HERE, RESULTS, WORK, prior, save, setup

MARKERS = ["division_pct", "ring_metabolism", "ring_B16", "ring_IFN", "ec150", "depth", "area", "wall"]
SIGNALS = {
    "count": "ec150",
    "anchor": "anchor150",
    "metabolism": "ring_metabolism",
    "B16": "ring_B16",
    "IFN": "ring_IFN",
}


def estimate(ix, arm, y, mask=None, forced_weights=None):
    """Return weights for all strata including zero-weight ones."""
    use = np.ones(len(arm), bool) if mask is None else mask
    a, b = use & arm, use & ~arm
    u = np.bincount(ix[a], minlength=ix.max() + 1)
    v = np.bincount(ix[b], minlength=len(u))
    weights = u * v / np.maximum(u + v, 1)
    seen = weights > 0
    if forced_weights is not None:
        require(np.array_equal(seen, forced_weights > 0), "Unbalanced support")
        weights = forced_weights
    require(weights.sum() > 0, "No overlap")
    wa = (weights / np.maximum(u, 1))[ix] * a
    wb = (weights / np.maximum(v, 1))[ix] * b
    q = weights.sum()
    require(np.allclose([wa.sum(), wb.sum()], [q, q]), "Lost weight")
    obs = {
        "first": wa @ y / q,
        "second": wb @ y / q,
        "n1": u[seen].sum(),
        "n0": v[seen].sum(),
        "ess1": q**2 / (wa @ wa),
        "ess0": q**2 / (wb @ wb),
        "strata": seen.sum(),
        "mass": q,
    }
    obs["delta"] = obs["first"] - obs["second"]
    return obs, weights


def separate(ix, arm, y, extra, mask=None):
    k = extra.max() + 1
    full = ix * k + extra
    final, w = estimate(full, arm, y, mask)
    use = w[full] > 0
    if mask is not None:
        use &= mask
    fixed = np.bincount(np.arange(len(w)) // k, weights=w, minlength=ix.max() + 1)
    start = estimate(ix, arm, y, mask)[0]
    retained = estimate(ix, arm, y, use)[0]
    mass = estimate(ix, arm, y, use, fixed)[0]
    require(all(final[key] == retained[key] == mass[key] for key in ("n0", "n1")), "Selection counts")
    return {"baseline": start, "retained": retained, "mass": mass, "balanced": final}


def keys(t, across):
    parts = [t.background // 100]
    if across:
        parts.extend(
            [
                np.ceil(t.wall / 5),
                np.searchsorted([50, 80, 120, 180], t.area),
                np.searchsorted([50, 100, 200, 400], t.edge),
            ]
        )
        arm = t.r.to_numpy()
    else:
        parts.append(t.field)
        arm = (t.band == 0).to_numpy()
    return np.unique(np.column_stack(parts), axis=0, return_inverse=True)[1].ravel(), arm


def measure(t, mode, design, config, reference):
    across = mode == "across"
    ix, arm = keys(t, across)
    y = t[MARKERS].to_numpy()
    block = t.block.to_numpy() + t.r.to_numpy().astype(int) * 1000000
    results, detail = [], []
    for signal, key in SIGNALS.items():
        cuts = {"main": config[key]}
        if signal == "metabolism":
            cuts.update(fine=np.arange(10, 210, 10), coarse=[40, 80], shift=[30, 45, 60, 80, 100, 130])
        for method, thresholds in cuts.items():
            extra = np.searchsorted(thresholds, t[key])
            summary = separate(ix, arm, y, extra)
            if method == "main":
                old = reference.loc[(mode, design, signal)]
                require(
                    np.isclose(old.delta, summary["balanced"]["delta"][0])
                    and np.isclose(old.n1, summary["balanced"]["n1"])
                    and np.isclose(old.n0, summary["balanced"]["n0"]),
                    "Original context mismatch",
                )
            frames = []
            for step, stats in summary.items():
                df = pd.DataFrame({"marker": MARKERS, **stats})
                df["step"] = step
                frames.append(df)
            d = pd.concat(frames, ignore_index=True)
            d["mode"] = mode
            d["band"] = design
            d["case"] = signal
            d["cuts"] = method
            if (
                method == "main"
                and design in ("all", "gradient")
                and signal in ("metabolism", "B16", "count")
            ):
                # Refit each comparison, including the support filter, with one independent spatial block removed.
                drops = []
                for k in np.unique(block):
                    q = separate(ix, arm, y[:, :1].copy(), extra, block != k)
                    drops.append([v["delta"][0] for v in q.values()])
                sel = d.marker == "division_pct"
                d.loc[sel, "min"] = np.min(drops, axis=0)
                d.loc[sel, "max"] = np.max(drops, axis=0)
            results.append(d)
            if method == "main" and signal in ("metabolism", "B16", "IFN", "count"):
                total = 0
                for b in np.unique(extra):
                    take = extra == b
                    if not len(np.intersect1d(ix[take & arm], ix[take & ~arm])):
                        continue
                    v, _ = estimate(ix, arm, y, take)
                    total += v["mass"]
                    z = pd.DataFrame(dict(marker=MARKERS, **v))
                    z["mode"] = mode
                    z["band"] = design
                    z["case"] = signal
                    z["bin"] = int(b)
                    z["share"] = v["mass"] / summary["balanced"]["mass"]
                    detail.append(z)
                require(np.isclose(total, summary["balanced"]["mass"]), "Missing strata")
    return pd.concat(results, ignore_index=True), pd.concat(detail, ignore_index=True)


def main():
    setup()
    record = prior("context")
    config = readj(record)["bins"]
    paths = [WORK / name / "context.parquet" for name in SAMPLES]
    src = RESULTS / "context.tsv"
    ref = (
        pd.read_csv(src, sep="\t")
        .query("marker=='division_pct'")
        .set_index(["mode", "band", "case"], verify_integrity=True)
    )
    t = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    rows = []
    for m, b, sel in [
        ("across", "all", np.ones(len(t), bool)),
        ("across", "near", t.band == 0),
        ("across", "outer", t.band == 2),
        ("S", "gradient", ~t.r & t.band.isin([0, 2])),
        ("R", "gradient", t.r & t.band.isin([0, 2])),
    ]:
        rows.append(measure(t[sel], m, b, config, ref))
        print(m, b, "done")
    main, detail = [pd.concat(tables, ignore_index=True) for tables in zip(*rows, strict=True)]
    outputs = [RESULTS / "selection.tsv", RESULTS / "partition.tsv"]
    tsv(main, outputs[0])
    tsv(detail, outputs[1])
    print(
        main.query("marker=='division_pct' and cuts=='main' and band in ('gradient','all')")
        .pivot(index=["mode", "case"], columns="step", values="delta")
        .round(2)
    )
    print(
        detail.query("marker=='division_pct' and case=='metabolism' and band=='all'")
        .round(2)
        .to_string(index=False)
    )
    save("selection", outputs, [record, HERE / "selection.json", src], cache=paths)


if __name__ == "__main__":
    main()
