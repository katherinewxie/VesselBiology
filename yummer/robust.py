"""Re-estimate alternative domains and selection rules, recording overlap and sensitivity."""

import numpy as np
import pandas as pd

from arborst.common import readj, require, tsv, writej

from .balance import assess, deletion, estimates
from .core import CACHE, OUT, PLAN, ROOT, SAMPLES, check, hashes, private
from .stress import DOMAIN, SCALES, VARIANTS


def load():
    folder = CACHE / "stress"
    pieces = []
    for j in range(6):
        meta = readj(folder / f"part{j}.json")
        check(ROOT, meta["sources"])
        check(ROOT, meta["receipts"])
        check(folder, meta["measurements"])
        pieces.append(pd.read_parquet(folder / f"part{j}.parquet"))
    for name in SAMPLES:
        source = CACHE / name / "alternative"
        info = readj(source / "diagnostic.json")
        check(ROOT, info["code"])
        check(source, info["files"])
        pieces.append(pd.read_parquet(source / "fields.parquet").assign(variant="alternative"))
    variants = pd.concat(pieces, ignore_index=True)
    return {key: d.reset_index(drop=True) for key, d in variants.groupby(["sample", "variant"])}


def summary(df):
    stats = []
    for (size, key), d in df.groupby(["size", "design"]):
        sub = d[d.supported]
        rec = {"size": size, "design": key, "deletions": len(d), "successful": len(sub)}
        if len(sub):
            rec.update(
                lo=sub.delta.min(),
                hi=sub.delta.max(),
                positive=(sub.delta > 0).sum(),
                profile_lo=sub.profile_delta.min(),
                profile_hi=sub.profile_delta.max(),
                min_effective=min(sub.s_eff.min(), sub.r_eff.min()),
            )
        stats.append(rec)
    return pd.DataFrame(stats)


def run():
    private(OUT)
    data = load()
    frames = [data[n, "base"] for n in SAMPLES]
    results = assess(frames)
    writej(OUT / "balanced.json", results)
    for k, info in results.items():
        if info is None:
            print(k, "no overlap")
        else:
            print(
                k,
                [
                    (x["wall_pct"], x["profile_mm2"], x["multi_mm2"], x["effective_tiles"])
                    for x in info["estimates"]
                ],
            )
    balanced = []
    for j, (name, d) in enumerate(zip(SAMPLES, frames, strict=True)):
        original = pd.read_csv(OUT / name / "tiles.tsv", sep="\t")
        require(
            np.array_equal(d.wall, original.wall) and np.array_equal(d.area, original.area),
            "Frame changed",
        )
        for k, info in results.items():
            if info is not None:
                original[k + "_weight"] = info["weights"][j]
        balanced.append(original)
    tsv(pd.concat(balanced), OUT / "fields.tsv")
    rows = []
    for v in sorted({k for n, k in data}):
        pair = [data[SAMPLES[0], v], data[SAMPLES[1], "base" if v.startswith("thin") else v]]
        for item in estimates(pair):
            rows.append(dict(item, variant=v))
    sensitivity = pd.DataFrame(rows)
    n = len(VARIANTS) + len(DOMAIN) + 2 * len(SCALES) - 1 + 2 + PLAN["thinning_draws"]
    require(len(sensitivity) == n * 4, "Unaccounted sensitivity")
    tsv(sensitivity, OUT / "sensitivity.tsv")
    print(
        sensitivity[~sensitivity.variant.str.startswith("thin")]
        .pivot(index="variant", columns="design", values="delta")
        .round(3)
        .to_string()
    )
    print(
        sensitivity[sensitivity.variant.str.startswith("thin")]
        .groupby("design")
        .s_wall_pct.agg(["min", "mean", "max"])
        .round(3)
    )
    leave = deletion(frames)
    tsv(leave, OUT / "deletions.tsv")
    s = summary(leave)
    tsv(s, OUT / "influence.tsv")
    print(s.round(3).to_string(index=False))
    writej(
        OUT / "robust.json",
        {
            "code": hashes(
                ROOT,
                [
                    "yummer/robust.py",
                    "yummer/tiles.py",
                    "yummer/compare.py",
                    "yummer/balance.py",
                    "yummer/stress.py",
                    "yummer/plan.json",
                ],
            ),
            "sources": hashes(
                CACHE,
                [f"stress/part{j}.json" for j in range(6)]
                + [f"{n}/alternative/diagnostic.json" for n in SAMPLES],
            ),
            "files": hashes(
                OUT,
                [
                    "balanced.json",
                    "fields.tsv",
                    "sensitivity.tsv",
                    "deletions.tsv",
                    "influence.tsv",
                    "design.json",
                    "strata.tsv",
                    "pairs.tsv",
                    "technical.tsv",
                ]
                + [f"{n}/tiles.tsv" for n in SAMPLES],
            ),
        },
    )


if __name__ == "__main__":
    run()
