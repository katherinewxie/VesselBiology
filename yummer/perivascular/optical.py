"""Pair blood profiles and test the spatial specificity of the mixed morphology signal."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from arborst.common import readj, require, sha, tsv

from ..core import ROOT, SAMPLES
from .base import HERE, RESULTS, WORK, prior, save, setup
from .focus import LABELS, P
from .paired_profiles import assignment, effects

MARKERS = ["mural", "clean_mural", "Aplnr", "CXCL"]
SCORES = [
    ch + "_" + s for ch in LABELS for s in ["rank", "inner", "outer", "bright", "intensity", "coarse"]
] + ["mixed_from0", "mixed_from5"]


def admissible(sub, marker, match):
    positive = np.flatnonzero(sub[marker] > 0)
    negative = np.flatnonzero(sub[marker] == 0)
    loc = sub[["anchor_x_um", "anchor_y_um"]].to_numpy()
    d = cdist(loc[positive], loc[negative])

    def diff(x):
        v = np.asarray(x, float)
        return np.abs(v[positive, None] - v[None, negative])

    area = diff(np.log2(sub.area_um2))
    size = diff(np.searchsorted([3, 6], sub.n_cells))
    valid = (d <= 600) & (area <= 1 + 1e-12) & (size == 0)
    cost = (d / 600) ** 2 + area**2 + diff(np.log2(sub.n_cells)) ** 2
    if match == "stains":
        for channel in ["dapi", "ribosomal"]:
            for key in ["inner", "outer"]:
                delta = diff(sub[channel + "_" + key]) / 15
                valid &= delta <= 1
                cost += delta**2
    elif match == "local":
        valid &= d <= 300
    else:
        require(match == "geometry", "Unknown pairing")
    i, j = assignment(valid, cost)
    require(len(i) > 0, "No comparable profiles")
    return positive[i], negative[j], d[i, j]


def paired(frame):
    v = frame[frame.eligible].reset_index(drop=True)
    block = v.block.to_numpy()
    summary = []
    for marker in MARKERS:
        for match in ["geometry", "stains", "local"]:
            i, j, dist = admissible(v, marker, match)
            x = v[SCORES].to_numpy()
            stats = effects(x[i], x[j], block[i], block[j])
            for k, tag in enumerate(SCORES):
                summary.append(
                    dict(
                        marker=marker,
                        match=match,
                        score=tag,
                        positive=int((v[marker] > 0).sum()),
                        negative=int((v[marker] == 0).sum()),
                        pairs=len(i),
                        separation=np.median(dist),
                        **{m: a[k] if np.ndim(a) else a for m, a in stats.items()},
                    )
                )
    return summary


def summarize(t, side, rule, rng):
    require(len(t) > 0, "Empty profile set")
    values = t[SCORES].to_numpy()
    require(np.isfinite(values).all(), "Undetermined annulus")
    summary = pd.DataFrame(
        {
            "section": side,
            "rule": rule,
            "score": SCORES,
            "profiles": len(t),
            "mean": values.mean(0),
            "median": np.median(values, axis=0),
            "positive": (values > 0).sum(0),
            "mural": int((t.mural > 0).sum()),
        }
    )
    blocks, ix = np.unique(t.block, return_inverse=True)
    count = np.bincount(ix)
    agg = np.zeros((len(blocks), values.shape[1]))
    np.add.at(agg, ix, values)
    weights = rng.multinomial(len(blocks), np.ones(len(blocks)) / len(blocks), size=P["draws"])
    draws = (weights @ agg) / (weights @ count)[:, None]
    summary["blocks"] = len(blocks)
    summary["lo"], summary["hi"] = np.quantile(draws, [0.025, 0.975], axis=0)
    drop = (agg.sum(0) - agg) / (len(t) - count[:, None])
    summary["drop_min"], summary["drop_max"] = drop.min(0), drop.max(0)
    return summary, draws


def compare(sets, rng):
    out = []
    samples = []
    for label, pair in sets.items():
        ss = []
        for side, g in zip(("S", "R"), pair, strict=True):
            result, reps = summarize(g, side, label, rng)
            out.append(result)
            ss.append(reps)
        change = ss[1] - ss[0]
        lower, upper = np.quantile(change, [0.025, 0.975], axis=0)
        est = pair[1][SCORES].mean() - pair[0][SCORES].mean()
        samples.append(
            pd.DataFrame(
                {
                    "rule": label,
                    "score": SCORES,
                    "estimate": est.to_numpy(),
                    "lo": lower,
                    "hi": upper,
                    "s_n": len(pair[0]),
                    "r_n": len(pair[1]),
                }
            )
        )
    return pd.concat(out, ignore_index=True), pd.concat(samples, ignore_index=True)


def across_sections(tables, archive):
    eligible = [v.loc[v.eligible] for v in tables]
    out = {"all": eligible}
    for rule in ("four", "small", "mural", "absent", "tight", "inner"):
        base = []
        for f in eligible:
            criteria = {
                "four": f.n_cells >= 4,
                "small": f.n_cells <= 3,
                "mural": f.mural > 0,
                "absent": f.mural == 0,
                "tight": (f.inner_area >= 200) & (f.outer_area >= 200),
                "inner": f.core_area == f.area_um2,
            }
            base.append(f[criteria[rule]])
        out[rule] = base
    for key in ["morphology", "shape", "neighborhood"]:
        b = archive[(archive.radius_um == 10) & (archive.design == key)]
        u, v = [
            f.set_index("profile_id", verify_integrity=True).loc[b[side + "_profile"]].reset_index()
            for f, side in zip(tables, ["s", "r"], strict=True)
        ]
        good = u.eligible & v.eligible
        require((u.n_cells == v.n_cells).all() and good.any(), "Prior pair support")
        out[key] = [t[good] for t in [u, v]]
    return out


def main():
    setup()
    rng = np.random.default_rng(P["seed"])
    paths = [WORK / name / "optical.parquet" for name in SAMPLES]
    archive = WORK / "mural" / "pairs.tsv"
    base = RESULTS / "verification.json"
    registry = WORK / "audit.json"
    require(
        sha(registry) == readj(base)["restricted_audit_sha256"]
        and sha(archive) == readj(registry)["cache"][str(archive.relative_to(ROOT))],
        "Mural archive",
    )
    inputs = [
        base,
        HERE / "paired_profiles.py",
        HERE / "focus.py",
        HERE / "stains.json",
        *[prior("stains", name) for name in SAMPLES],
    ]
    tables = [pd.read_parquet(path) for path in paths]
    pairs = pd.concat(
        [pd.DataFrame(paired(t)).assign(section=s) for t, s in zip(tables, ["S", "R"], strict=True)],
        ignore_index=True,
    )
    sets = across_sections(tables, pd.read_csv(archive, sep="\t"))
    summary, changes = compare(sets, rng)
    results = {"optical": summary, "optical_changes": changes, "optical_pairs": pairs}
    print(
        summary.query("rule=='all' and score.str.endswith('_rank')", engine="python")
        .round(3)
        .to_string(index=False)
    )
    print(
        pairs.query("score=='mixed_rank'")[
            [
                "section",
                "marker",
                "match",
                "pairs",
                "with_marker",
                "without",
                "delta",
                "drop_min",
                "drop_max",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    outputs = []
    for k, df in results.items():
        outputs.append(RESULTS / (k + ".tsv"))
        tsv(df, outputs[-1])
    save(
        "optical",
        outputs,
        inputs,
        cache=[archive, registry, *paths],
        draws=P["draws"],
        rows={k: len(df) for k, df in results.items()},
    )


if __name__ == "__main__":
    main()
