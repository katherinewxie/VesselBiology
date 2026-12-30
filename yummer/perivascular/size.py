"""Describe public size contrasts across annotated regions, retaining the slide imbalance."""

import numpy as np
import pandas as pd

from arborst.common import readj, require, tsv

from ..response.base import check
from .base import HERE, RESULTS, save, setup
from .public_fetch import ACCESSIONS, DATA, EXPECTED, OUTPUT, inventory


def collect():
    records, samples, all_data, inputs, cache = [], [], [], [], [DATA / name for name in EXPECTED]
    for ident in [*ACCESSIONS, "S", "R"]:
        receipt = OUTPUT / (ident + ".json")
        r = readj(receipt)
        require(r["sample"] == ident and r["status"] == "verified", "Public run failed")
        for key in ("files", "inputs", "cache"):
            check(r[key])
        p = OUTPUT / (ident + ".tsv")
        a = pd.read_csv(p, sep="\t", dtype={"slide": str})
        m = inventory(ident) if ident in ACCESSIONS else {"size": ident, "slide": "0120633"}
        require(
            (a.gsm == ident).all() and (a["size"] == m["size"]).all() and (a.slide == m["slide"]).all(),
            "Series labels",
        )
        require(
            len(r["common"]) == 274 and (not records or r["common"] == records[0]["common"]),
            "Panel differs",
        )
        records.append(r)
        samples.append(
            dict(
                gsm=ident,
                size=m["size"],
                slide=m["slide"],
                **{k: r[k] for k in ("total", "region", "library", "depth", "large_islands", "covered")},
            )
        )
        all_data.append(a)
        inputs.extend([receipt, p])
    sm = pd.DataFrame(samples)
    require(
        sm.query("size == 'Large' and slide=='0036189'").gsm.to_list() == ["GSM9524132"]
        and (sm.query("size=='Small'").slide == "0036189").all(),
        "Review GEO slide",
    )
    return pd.concat(all_data, ignore_index=True), sm, inputs, cache


def differences(v):
    """16 descriptive comparisons reuse GSMs. Ties are separate, no test."""
    x = np.asarray(v)
    require(x.shape == (10,), "Shape")
    large, small = x[:4], x[4:8]
    gt = large[:, None] > small
    return {
        "s": x[8],
        "r": x[9],
        "rs": x[9] - x[8],
        "large": np.median(large),
        "large_min": large.min(),
        "large_max": large.max(),
        "small": np.median(small),
        "small_min": small.min(),
        "small_max": small.max(),
        "ls": np.median(large) - np.median(small),
        "greater": gt.sum(),
        "same": (large[:, None] == small).sum(),
        "on_slide": large[2],
        "within": gt[2].sum(),
    }


def evaluate(a):
    rows = []
    order = [*ACCESSIONS, "S", "R"]
    for (case, group, marker), q in a.groupby(["case", "group", "marker"]):
        freq = marker == "frequency"
        for var in ["value"] if freq else ["value", "positive", "per_cell"]:
            unit = ("per1000" if freq else "per10k") if var == "value" else var
            z = q.pivot(index="gsm", columns="band", values=var).reindex(order)
            if group == "ec":
                z = z[["region"]]
            else:
                z["gradient"] = z.near - z.outer
            for b in z:
                require(
                    np.isfinite(z[b]).all(), f"Missing observation {case} {group} {marker} {var} {b}"
                )
                rows.append(
                    dict(case=case, group=group, marker=marker, unit=unit, band=b, **differences(z[b]))
                )
    return pd.DataFrame(rows)


def main():
    setup()
    a, sm, inputs, cache = collect()
    summary = evaluate(a)
    files = []
    for name, table in [("size", summary), ("size_samples", sm)]:
        file = RESULTS / (name + ".tsv")
        files.append(file)
        tsv(table, file)
    print(sm.to_string(index=False))
    print(summary.shape)
    save(
        "size",
        [*files, *inputs],
        [
            HERE / "public_design.json",
            HERE / "public_fetch.py",
            HERE / "public_hashes.json",
            HERE / "public_panel.py",
        ],
        cache=cache,
    )


if __name__ == "__main__":
    main()
