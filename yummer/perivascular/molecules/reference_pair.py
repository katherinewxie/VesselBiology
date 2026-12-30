"""Exact panel membership, gene direction and 800 µm sensitivity for raw RNA."""

import numpy as np
import pandas as pd

from arborst.common import require, tsv

from ...core import SAMPLES, private
from . import HERE, TMP
from .analysis import finish, upstream
from .local import tile_arms
from .reference import REF, panels
from .spatial import SP, contrast, effect, summarize, weighted_blocks


def section(name, idx):
    folder = TMP / name
    _, a = upstream(name, "reference")
    _, b = upstream(name, "local", ["pairs.npz"])
    with np.load(folder / "reference.npz") as z:
        x, y, values, labels = (z[k] for k in ["x", "y", "values", "labels"])
    with np.load(folder / "pairs.npz") as z:
        pair = z["matched"]
    df = pd.read_csv(folder / "reference_full.tsv", sep="\t")
    payload, rows = {}, []
    for i, key in enumerate(["primary", "ring", "field200", "matched"]):
        blocks = weighted_blocks(x, y, tile_arms(values, key == "ring"), key, pair)
        n = len(blocks)
        rng = np.random.default_rng([SP["seed"], idx, i])
        sampled = rng.multinomial(n, np.full(n, 1 / n), size=SP["draws"])
        point = effect(blocks.sum(0))
        draws = effect((sampled @ blocks.reshape(n, -1)).reshape(len(sampled), *blocks.shape[1:]))
        outcome = df.loc[df.design == key].set_index("marker").loc[labels]
        require(
            np.allclose(point[0], outcome.fold) and np.allclose(point[2], outcome.delta_per10k),
            "Reference point checks",
        )
        rows.append(summarize(name, key, n, point, draws, labels))
        payload[key] = (point, draws)
    return df, rows, payload, {**a, **b}


def compare(s, r, refs):
    output = []
    for method in s.design.unique():
        a, b = [t.loc[t.design == method].set_index("marker") for t in (s, r)]
        for key, genes in refs.items():
            u, v = a.loc[genes], b.loc[genes]
            diff = v.delta_per10k - u.delta_per10k
            reduced = diff.sum() - diff
            row = {
                "panel": key,
                "method": method,
                "n": len(genes),
                "s_up": int((u.delta_per10k > 0).sum()),
                "r_up": int((v.delta_per10k > 0).sum()),
                "positive": int((diff > 0).sum()),
                "negative": int((diff < 0).sum()),
                "delta": diff.sum(),
                "drop_min": reduced.min(),
                "drop_max": reduced.max(),
                "genes": " ".join(genes),
            }
            for g, z, ref in [("s", u, a), ("r", v, b)]:
                near, far = z.near_per10k, z.far_per10k
                row[g + "_near"] = near.sum()
                row[g + "_outer"] = far.sum()
                row[g + "_median_log2"] = np.median(
                    np.log2((near + REF["offset"]) / (far + REF["offset"]))
                )
                require(
                    np.isclose(near.sum(), ref.loc[key, "near_per10k"])
                    and np.isclose(far.sum(), ref.loc[key, "far_per10k"]),
                    "Panel additivity",
                )
            output.append(row)
    return pd.DataFrame(output)


def main():
    folder = private(TMP / "pair")
    refs, inputs = panels()
    s, r = [section(n, i) for i, n in enumerate(SAMPLES)]
    rows = s[1] + r[1]
    for key in s[2]:
        point, boot = [contrast(u, v) for u, v in zip(s[2][key], r[2][key], strict=True)]
        rows.append(summarize("R_over_S", key, None, point, boot, list(refs)))
    uncertainty = pd.concat(rows, ignore_index=True)
    gradients = pd.concat([z[0].loc[z[0].marker.isin(refs)] for z in [s, r]], ignore_index=True)
    results = compare(s[0], r[0], refs)
    tsv(gradients, folder / "reference_gradients.tsv")
    tsv(uncertainty, folder / "reference_uncertainty.tsv")
    tsv(results, folder / "reference.tsv")
    finish(
        "pair",
        "reference_pair",
        ["reference.tsv", "reference_gradients.tsv", "reference_uncertainty.tsv"],
        {**s[3], **r[3]},
        inputs,
        [HERE / p for p in ("local.py", "spatial.py", "reference.py", "reference.json")],
        panels=refs,
        signature_checks=len(results),
    )
    print(
        results[results.method.isin(["primary", "field200", "matched"])]
        .drop(columns="genes")
        .round(3)
        .to_string(index=False),
        uncertainty.loc[
            uncertainty["sample"] == "R_over_S",
            [
                "marker",
                "design",
                "fold",
                "fold_lo",
                "fold_hi",
                "delta_per10k",
                "delta_per10k_lo",
                "delta_per10k_hi",
            ],
        ]
        .round(3)
        .to_string(index=False),
        sep="\n",
    )


if __name__ == "__main__":
    main()
