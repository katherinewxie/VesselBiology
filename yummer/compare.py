"""Compare whole sections and common spatial contexts without pseudo-replicate tests."""

import pandas as pd

from arborst.common import require, tsv, writej

from .core import OUT, SAMPLES, private
from .tiles import STD, anatomy, balance, compute, frame, measure, overlap, pairs, prediction, strata


def contrast(estimates):
    left, right = estimates
    return {
        k: {"delta": right[k] - v, "ratio": right[k] / v if v > 0 else None}
        for k, v in left.items()
        if k not in {"area_mm2", "tiles", "effective_tiles"}
    }


def design(frames, weights):
    if any(w.sum() == 0 for w in weights):
        return None
    est = [compute(d, w) for d, w in zip(frames, weights, strict=True)]
    return {
        "estimates": est,
        "effects": contrast(est),
        "balance": [balance(d, w) for d, w in zip(frames, weights, strict=True)],
    }


def compare(frames, detailed=False):
    shared, bins = overlap(frames)
    weights = {
        "whole": [d.area.to_numpy() for d in frames],
        "eligible": [d.area.to_numpy() * d.eligible.to_numpy() for d in frames],
        "overlap": shared,
    }
    if detailed:
        weights["same_support"] = [
            d.area.to_numpy() * (w > 0) for d, w in zip(frames, shared, strict=True)
        ]
        for key, fields in [("edge", ["edge"]), ("composition", ["immune", "matrix", "epithelial"])]:
            ws, _ = overlap([d.assign(stratum=strata(d, fields)) for d in frames])
            weights[key] = ws
        for key, adjust in [("pairs", False), ("technical", True)]:
            weights[key], idx = pairs(frames, adjust)
            tsv(pd.DataFrame(idx, columns=SAMPLES), OUT / (key + ".tsv"))
    results = {key: design(frames, w) for key, w in weights.items()}
    return results, weights, bins


def main():
    private(OUT)
    frames = []
    for name in SAMPLES:
        a = anatomy(name)
        w = prediction(a)
        d = measure(a, w, frame(a, STD["tile_um"]))
        frames.append(d)
        print(name, compute(d), flush=True)
        del a, w
    results, weights, bins = compare(frames, True)
    tsv(bins, OUT / "strata.tsv")
    for j, d in enumerate(frames):
        for name, ws in weights.items():
            d[name + "_weight"] = ws[j] / ws[j].sum() if ws[j].sum() > 0 else 0.0
        tsv(d, OUT / SAMPLES[j] / "tiles.tsv")
        require(abs(d.whole_weight.sum() - 1) < 1e-8, "Weight sum")
    writej(OUT / "design.json", results)
    for name, item in results.items():
        if item is None:
            print(name, "no support")
            continue
        print(
            name,
            [
                (
                    v["tiles"],
                    round(v["area_mm2"], 3),
                    round(v["wall_pct"], 4),
                    round(v["profile_mm2"], 1),
                )
                for v in item["estimates"]
            ],
            flush=True,
        )
        print(
            "balance",
            [[k, *(round(b[k], 3) for b in item["balance"])] for k in item["balance"][0]],
            flush=True,
        )
    print(bins[bins.weight > 0].to_string(index=False))


if __name__ == "__main__":
    main()
