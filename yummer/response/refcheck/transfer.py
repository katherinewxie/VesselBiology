"""Apply public marker panels to all cells. Select centroids by frozen territory after mapping."""

from itertools import chain

import numpy as np
import pandas as pd
from scipy import sparse

from arborst.common import readj, require, sha, tsv, writej

from ...core import check, hashes, private, task
from ...tumor.discover import top
from ...tumor.domains import STEP, read_masks
from ...tumor.matrices import MAIN, PUBLIC, M, O, load
from .fit import LABELS, RESPONSE, STATES, P, classify, excluded, guarded, sample_markers, source_tokens
from .sources import HERE, SAVE, WORK, signed_inputs

REGIONS = ["main", "panel_b", "intersection", "inner100", "whole", "other"]
GATES = RESPONSE["gates"]
READS = {k: RESPONSE["modules"][k].split() for k in STATES}
READS.update({k: [k] for k in RESPONSE["individual"].split()})
for module in ["chemo_myeloid", "IFN", "division", "cytotoxic", "inhibitory", "glycolysis_hypoxia"]:
    READS.update({k: [k] for k in READS[module]})
READS["score12"] = readj(O / "boundary.json")["positive"]
READS["score35"] = readj(O / "boundary.json")["second"]


def get_fit():
    signed_inputs()
    fit = readj(SAVE / "fit.json")
    require(fit["study"] == P["id"] and fit["inputs"] == source_tokens(), "Rebuild fit")
    check(SAVE, fit["files"])
    allowed = set(fit["allowed"])
    for marks in fit["models"].values():
        require(set(chain.from_iterable(marks.values())) <= allowed, "Panel not eligible")
    return fit


def holdout_calls(x, g, lib):
    """Audit disjoint support without feeding gate labels to reference assignment."""
    agreement = {}
    for key, rule in GATES.items():
        z = top(x, g, rule["genes"].split())
        n = z.sum(1)
        on = top(x, g, rule["anchor"].split()).sum(1) > 0
        agreement[key] = on & (n >= 3) & ((z > 0).sum(1) >= 2) & (n * 10000 >= rule["per10k"] * lib)
    agreement["NK"] &= ~agreement["T"]
    m = np.column_stack(list(agreement.values()))
    k = np.array(list(agreement))[m.argmax(1)]
    return np.where(m.sum(1) == 0, "other", np.where(m.sum(1) > 1, "mixed", k)), agreement


def measurements(x, g):
    columns = np.zeros((len(g), len(READS)), dtype="i4")
    for j, v in enumerate(READS.values()):
        ix = g.get_indexer(v)
        require((ix >= 0).all() and len(set(v)) == len(v), "Absent or duplicated state gene")
        columns[ix, j] = 1
    return (x @ sparse.csr_matrix(columns)).toarray()


def run(sample):
    fit = get_fit()
    out = private(SAVE / sample)
    work = private(WORK / sample)
    x, meta, g, names = load(sample)
    total = np.asarray(x.sum(1)).ravel()
    require(
        len(names) == len(g) == 5006 and np.array_equal(meta.transcript_counts, total), "Matrix mismatch"
    )
    require(not (set(fit["allowed"]) & excluded(g)), "Leaked phenotype or marker gene")
    masks = read_masks(sample)
    rows, cols = np.floor(meta[["y_um", "x_um"]].to_numpy(dtype=float).T / STEP).astype(int)
    covered = {key: masks[key][rows, cols] & meta.main.to_numpy() for key in REGIONS}
    lookup = pd.read_csv(O / "localization.tsv", sep="\t")
    loc = lookup[lookup["sample"] == sample].set_index("region")
    for key, use in covered.items():
        require(use.sum() == loc.loc[key, "cells"], "Mask count changed")
    denom = np.asarray(x[:, g.isin(fit["allowed"])].sum(1)).ravel()
    y, check_gates = holdout_calls(x, g, total)
    data = measurements(x, g)
    ledger, overlap = [], []
    calls_cache = {}

    def aggregate(rule, calls, region="main", sufficient=False):
        choose = covered[region]
        if sufficient:
            choose = choose & (denom >= P["depth"])
        if region == "main":
            calls_cache[rule] = np.where(choose, calls, "outside")
        for group in LABELS:
            ix = choose & (calls == group)
            n = int(ix.sum())
            lib = int(total[ix].sum())
            row = {
                "sample": sample,
                "region": region,
                "rule": rule,
                "label": group,
                "cells": n,
                "support": int(choose.sum()),
                "area_um2": int(loc.loc[region, "area"]),
                "molecules": lib,
                "eligible": int(denom[ix].sum()),
            }
            ledger.append({**row, **dict(zip(READS, data[ix].sum(0).tolist(), strict=True))})
            overlap.append(
                {
                    **row,
                    **{k: int((ix & (y == k)).sum()) for k in [*GATES, "mixed", "other"]},
                    **{"has_" + k: int((ix & v).sum()) for k, v in check_gates.items()},
                }
            )

    full = fit["models"]["all"]
    keys = pd.Index(list(chain.from_iterable(full.values())))
    z = top(x, g, keys)
    estimated = classify(z, keys, full)
    restricted = guarded(x, g, denom, full, estimated)
    for region in REGIONS:
        aggregate("primary", estimated, region)
        aggregate("guard", restricted, region)
    for scheme in ["strict", "binary"]:
        aggregate(scheme, classify(z, keys, full, scheme))
    for omit in PUBLIC:
        markers = fit["models"][omit]
        selected = pd.Index(list(chain.from_iterable(markers.values())))
        subset = top(x, g, selected)
        result = classify(subset, selected, markers)
        aggregate(omit, result)
        aggregate("guard_" + omit, guarded(x, g, denom, markers, result))
    aggregate("eligible", estimated, sufficient=True)
    aggregate("guard_eligible", restricted, sufficient=True)
    # Sample marker and screening genes jointly with an implicit residual category.
    union = keys.union(P["guard_genes"]["stroma"].split(), sort=False)
    require(set(union) <= set(fit["allowed"]), "Contaminated thinning pool")
    all_counts = top(x, g, union)
    for draw in range(P["draws"]):
        seed = np.random.SeedSequence([P["seed"], 1 + MAIN.index(sample), draw])
        sampled = sample_markers(all_counts, denom, np.random.default_rng(seed))
        labels = classify(sampled, union, full)
        screened = guarded(
            sparse.csr_matrix(sampled), union, np.minimum(denom, P["depth"]), full, labels
        )
        aggregate("depth" + str(draw), labels, sufficient=True)
        aggregate("guard_depth" + str(draw), screened, sufficient=True)
    np.savez_compressed(work / "calls.npz", **calls_cache)
    table = pd.DataFrame(ledger)
    tsv(table, out / "counts.tsv")
    tsv(pd.DataFrame(overlap), out / "agreement.tsv")
    writej(
        out / "transfer.json",
        {
            "sample": sample,
            "fit": sha(SAVE / "fit.json"),
            "code": sha(HERE / "transfer.py"),
            "source": sha(M / sample / "receipt.json"),
            "cache": sha(work / "calls.npz"),
            "files": hashes(out, ["counts.tsv", "agreement.tsv"]),
        },
    )
    print(
        sample,
        table.query("region=='main' and rule in ('primary','guard','eligible','depth0')")[
            [
                "rule",
                "label",
                "cells",
                "support",
                "molecules",
                "T_core",
                "myeloid",
                "score12",
                "division",
                "cytotoxic",
                "IFN",
                "Arg1",
                "Cd274",
            ]
        ].to_string(index=False),
    )


if __name__ == "__main__":
    run(MAIN[task()])
