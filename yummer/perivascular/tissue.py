"""Separate cell density from division percentage at each distance from blood walls."""

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv

from ..core import OUT, SAMPLES
from .base import BANDS, HERE, RESULTS, WORK, prior, save, setup
from .contrast import aggregate
from .focus import P

D = "tumor_division_positive"
COLUMNS = [
    "area",
    "tumor",
    D,
    "tumor_division_molecules",
    "has_T",
    "tumor_IFN_positive",
    "tumor_joint_positive",
    "tumor_glycolysis_hypoxia_molecules",
    "segment",
]
CASES = ["all", *BANDS]
OUTCOMES = {
    "population": ("tumor", "area", 1e6),
    "dividing": (D, "area", 1e6),
    "fraction": (D, "tumor", 100.0),
    "division_RNA": ("tumor_division_molecules", "area", 1e6),
    "T": ("has_T", "area", 1e6),
    "IFN": ("tumor_IFN_positive", "area", 1e6),
    "joint": ("tumor_joint_positive", "area", 1e6),
    "metabolic_RNA": ("tumor_glycolysis_hypoxia_molecules", "area", 1e6),
    "segments": ("segment", "area", 1e6),
}


def safe(y, z):
    return np.divide(y, z, out=np.full(np.broadcast_shapes(y.shape, z.shape), np.nan), where=z > 0)


def decompose(counts):
    s, r = counts
    valid = np.isfinite(s["fraction"] + r["fraction"])
    mix = (r["population"] - s["population"]) * (r["fraction"] + s["fraction"]) * 0.005
    level = (r["fraction"] - s["fraction"]) * (r["population"] + s["population"]) * 0.005
    gap = r["dividing"] - s["dividing"]
    require(np.allclose((mix + level)[valid], gap[valid]), "Density identity")
    return {"packing": mix, "positivity": level, "net": gap}


def interval(values):
    valid = values[np.isfinite(values)]
    require(len(valid) > 0, "No resample support")
    lo, hi = np.quantile(valid, [0.025, 0.975])
    return {"lo": lo, "hi": hi, "valid": len(valid)}


def estimates(tables, width, shift, rng):
    scores = []
    output = []
    design = {"width": width * 200, "offset": shift * 200}
    for side, table in zip(["S", "R"], tables, strict=True):
        data = aggregate(table, COLUMNS, width, shift)
        n = len(data)
        counts = rng.multinomial(n, np.ones(n) / n, P["draws"])
        draws = (np.vstack([np.ones(n), counts]) @ data.reshape(n, -1)).reshape(-1, len(COLUMNS), 4)
        totals = np.concatenate([draws.sum(-1, keepdims=True), draws], axis=2)
        row = {}
        for tag, (a, b, factor) in OUTCOMES.items():
            y, z = totals[:, COLUMNS.index(a)], totals[:, COLUMNS.index(b)]
            result = factor * safe(y, z)
            row[tag] = np.column_stack([result, result[:, 1] - result[:, 3]])
            for j, band in enumerate([*CASES, "gradient"]):
                output.append(
                    dict(
                        **design,
                        side=side,
                        metric=tag,
                        band=band,
                        blocks=n,
                        estimate=row[tag][0, j],
                        **interval(row[tag][1:, j]),
                        y=y[0, j] if j < 5 else None,
                        z=z[0, j] if j < 5 else None,
                    )
                )
        scores.append(row)
    for tag in OUTCOMES:
        dif = scores[1][tag] - scores[0][tag]
        for j, band in enumerate([*CASES, "gradient"]):
            output.append(
                dict(
                    **design,
                    side="R-S",
                    metric=tag,
                    band=band,
                    estimate=dif[0, j],
                    **interval(dif[1:, j]),
                )
            )
    parts = decompose([{k: v[:, :5] for k, v in s.items()} for s in scores])
    for label, gap in parts.items():
        for j, band in enumerate(CASES):
            output.append(
                dict(
                    **design,
                    side="R-S",
                    metric=label,
                    band=band,
                    estimate=gap[0, j],
                    **interval(gap[1:, j]),
                )
            )
    return output


def shared(a, b, metric):
    x, y, scale = OUTCOMES[metric]
    use = (a[y] > 0) & (b[y] > 0)
    n = int(use.sum())
    if n == 0:
        return None
    s, r = a[use], b[use]
    weight = s[y] * r[y] / (s[y] + r[y])
    ls, lr = [np.average(z[x] * scale / z[y], weights=weight) for z in (s, r)]
    return {
        "n": n,
        "s": ls,
        "r": lr,
        "difference": lr - ls,
        "s_mass": int(s[y].sum()),
        "r_mass": int(r[y].sum()),
        "s_area": int(s.area.sum()),
        "r_area": int(r.area.sum()),
        "s_initial": int(a[y].sum()),
        "r_initial": int(b[y].sum()),
        "s_kept": scale * s[x].sum() / s[y].sum(),
        "r_kept": scale * r[x].sum() / r[y].sum(),
        "largest": (weight / weight.sum()).max(),
    }


def balance(table):
    # Field intensities pool the entire supported part of the field, ignoring wall distance and biology.
    profiles = table.drop_duplicates(["side", "field"])
    rows = []
    for case, tags, bins in [
        ("all", [], 1),
        ("dapi", ["dapi"], 5),
        ("ribosomal", ["ribosomal"], 5),
        ("both", ["dapi", "ribosomal"], 5),
        ("fine", ["dapi", "ribosomal"], 8),
    ]:
        strata = np.zeros(len(table), dtype=int)
        for ch in tags:
            cuts = np.quantile(profiles.loc[profiles.tissue >= 5000, ch], np.arange(1, bins) / bins)
            strata = strata * bins + np.searchsorted(cuts, table[ch].to_numpy())
        for band in CASES:
            selected = (table.tissue >= 5000) & ((table.band == band) | (band == "all"))
            p = (
                table[selected]
                .groupby(["side", strata[selected]])[COLUMNS]
                .sum()
                .reindex(
                    pd.MultiIndex.from_product([["S", "R"], range(bins ** len(tags))]), fill_value=0
                )
            )
            for k in OUTCOMES:
                result = shared(p.loc["S"], p.loc["R"], k)
                if result is not None:
                    rows.append(dict(case=case, band=band, metric=k, **result))
    return rows


def paired(tables, pairs):
    rows = []
    for case, frame in pairs.groupby("scenario"):
        for band in CASES:
            both = []
            for group, tab in zip(["s", "r"], tables, strict=True):
                more = tab if band == "all" else tab[tab.band == band]
                fields = frame[group + "_row"] * 1000 + frame[group + "_col"]
                counts = more.groupby("field")[COLUMNS].sum().reindex(fields, fill_value=0)
                both.append(counts.reset_index(drop=True))
            a, b = both
            for threshold in [500, 1500]:
                for k, (num, den, scale) in OUTCOMES.items():
                    use = (a.area >= threshold) & (b.area >= threshold) & (a[den] > 0) & (b[den] > 0)
                    if den == "tumor":
                        use &= (a.tumor >= 10) & (b.tumor >= 10)
                    if not use.any():
                        continue
                    s, r = [scale * z.loc[use, num] / z.loc[use, den] for z in both]
                    gap = r - s
                    rows.append(
                        {
                            "case": case,
                            "band": band,
                            "threshold": threshold,
                            "metric": k,
                            "pairs": len(gap),
                            "s": s.mean(),
                            "r": r.mean(),
                            "delta": gap.mean(),
                            "higher": int((gap > 0).sum()),
                            "lower": int((gap < 0).sum()),
                            "median": gap.median(),
                        }
                    )
    return rows


def main():
    setup()
    cache = []
    base = RESULTS / "verification.json"
    pins = readj(base)["files"]
    earlier = OUT / "tumor" / "pairs.tsv"
    authority = earlier.with_suffix(".json")
    require(readj(authority)["files"]["pairs.tsv"] == sha(earlier), "Earlier matched tissue")
    sources = [base, earlier, authority, HERE / "contrast.py", HERE / "stains.json", HERE / "focus.py"]
    tables = []
    for side, name in zip(["S", "R"], SAMPLES, strict=True):
        stain = prior("stains", name)
        field = WORK / name / "stain_fields.tsv"
        ledger = RESULTS / name / "ledger.tsv"
        require(
            sha(ledger) == pins["results/yummer/perivascular/" + name + "/ledger.tsv"],
            "Ledger signature",
        )
        sources.extend([stain, ledger])
        cache.append(field)
        t = pd.read_csv(ledger, sep="\t")
        avg = (
            pd.read_csv(field, sep="\t")
            .rename(columns={"area": "tissue"})
            .set_index("field", verify_integrity=True)
        )
        require(
            np.array_equal(t.groupby("field").area.sum().sort_index(), avg.sort_index().tissue),
            "Field support",
        )
        tab = t.join(avg[["tissue", "dapi", "ribosomal"]], on="field", validate="m:1").assign(side=side)
        require(not tab.tissue.isna().any(), "Field intensities")
        tables.append(tab)
    frames = []
    rng = np.random.default_rng(P["seed"])
    for width, offset in [(4, 0), (4, 2), (2, 0), (6, 0)]:
        frames.extend(estimates(tables, width, offset, rng))
    summary = pd.DataFrame(frames)
    v = summary.query(
        "width==800 and offset==0 and metric in ('population','dividing','division_RNA','fraction','packing','positivity') and band in ('all','near','outer','gradient')"
    )
    print(v[["side", "band", "metric", "estimate", "lo", "hi"]].round(3).to_string(index=False))
    results = {
        "density": summary,
        "density_support": pd.DataFrame(balance(pd.concat(tables, ignore_index=True))),
        "density_pairs": pd.DataFrame(paired(tables, pd.read_csv(earlier, sep="\t"))),
    }
    paths = []
    for k, r in results.items():
        paths.append(RESULTS / (k + ".tsv"))
        tsv(r, paths[-1])
    save(
        "tissue",
        paths,
        sources,
        cache=cache,
        draws=P["draws"],
        rows={k: len(t) for k, t in results.items()},
    )


if __name__ == "__main__":
    main()
