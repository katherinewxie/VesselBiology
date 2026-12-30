"""Read back expression and matched genes, decompose spatial rates, and challenge the cell-cycle interpretation."""

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha
from yummer.gtpase import cycle_cells as cc
from yummer.gtpase import metabolic as met
from yummer.gtpase import myeloid_mix
from yummer.gtpase import public_files as public
from yummer.gtpase.base import DRAW, SEED, before, finish, get_spatial, tab
from yummer.gtpase.spatial import blocks, group_reduce
from yummer.response.base import MODULES, sign

SOURCES = Path(__file__).with_name("cycle_sources.json")
MEASURES = ["Cdc42", "Rhoj"]
LIBRARIES = ["C1", "C2", "Q1", "Q2"]
CELL_LINE = "GSE174520"


def cultures():
    cfg = readj(SOURCES)
    urls = {
        k: "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/" + k
        for k in cfg["files"]
        if k.startswith("wgEncode")
    }
    files, _ = public.fetch(cfg["files"], urls)
    records = public.samples(public.DIRECTORY / "GSE174520_family.soft.gz")
    origins = []
    for gsm, entry in records.items():
        title = public.field(entry, "title")
        code = title.split()[-1]
        gate = "EGFP-p27lowmCherry-Ki67high" if code[0] == "C" else "EGFP-p27highmCherry-Ki67low"
        require(
            code in LIBRARIES and "cell population: " + gate in entry and "GRCh38" in entry,
            "Reporter-selected populations",
        )
        origins.append({"accession": gsm, "library": code, "population": gate, "title": title})
    require(
        len(origins) == 4 and {a["library"] for a in origins} == set(LIBRARIES),
        "Culture sample identities",
    )
    raw = pd.read_csv(public.DIRECTORY / "GSE174520_all.fpkm.txt.gz", sep="\t", index_col=0)
    require(
        len(raw) == 185299 and raw.index.is_unique and raw.index.str.fullmatch(r"ENST[0-9]+").all(),
        "Transcript identifiers",
    )
    v = raw[[k + "_FPKM" for k in LIBRARIES]].copy()
    v.columns = LIBRARIES
    require(np.isfinite(v).all().all() and v.min().min() >= 0, "Transcript-normalized values")
    markers = [k.upper() for k in MODULES["synthesis"]]
    targets = [k.upper() for k in met.TARGETS]
    details = []
    summaries = []
    isoforms = []
    for version in cfg["versions"]:
        annotation = pd.read_csv(
            public.DIRECTORY / f"wgEncodeGencodeAttrsV{version}.txt.gz",
            sep="\t",
            header=None,
            usecols=[0, 1, 4],
            keep_default_na=False,
        )
        annotation.columns = ["parent", "gene", "transcript"]
        for k in ("parent", "transcript"):
            annotation[k] = annotation[k].str.split(".").str[0]
        annotation.loc[
            (annotation.parent == "ENSG00000166803") & (annotation.gene == "KIAA0101"), "gene"
        ] = "PCLAF"
        annotation = annotation.drop_duplicates()
        a = annotation[~annotation.transcript.duplicated(keep=False)].set_index("transcript")
        merged = v.join(a, how="inner")
        b = merged[merged.gene.isin(targets + markers)].copy()
        require(
            set(b.gene) == set(targets + markers) and b.groupby("gene").parent.nunique().eq(1).all(),
            "Gene mapping",
        )
        b["version"] = version
        b.index.name = "transcript"
        isoforms.append(b.reset_index())
        # Post hoc calibration on other detected genes of similar average abundance.
        by_symbol = merged.groupby("gene")[LIBRARIES].sum()
        unique_parent = merged.groupby("gene").parent.nunique().eq(1)
        background = by_symbol[unique_parent & (by_symbol > 0).all(axis=1)].drop(
            index=targets + markers, errors="ignore"
        )
        panel = 0
        for gene in targets + markers:
            gene_rows = b[b.gene == gene]
            totals = gene_rows[LIBRARIES].sum().to_numpy()
            c, q = totals[:2], totals[2:]
            if gene in markers:
                panel += int(c.mean() > q.mean())
            distance = (np.log(background.mean(axis=1)) - np.log(totals.mean())).abs()
            matched = background.loc[distance.nsmallest(200).index].to_numpy()
            percent = matched[:, 2:].min(axis=1) > matched[:, :2].max(axis=1)
            relative = matched[:, 2:].mean(axis=1) / matched[:, :2].mean(axis=1)
            details.append(
                {
                    "version": version,
                    "gene": gene,
                    "transcripts": len(gene_rows),
                    "role": "target" if gene in targets else "synthesis",
                    **dict(zip(LIBRARIES, totals, strict=True)),
                    "cycling": c.mean(),
                    "quiescent": q.mean(),
                    "Q_above_C": bool(q.min() > c.max()),
                    "Q_over_C": q.mean() / c.mean() if c.mean() > 0 else np.nan,
                    "matched": len(matched),
                    "matched_strict": int(percent.sum()),
                    "matched_fold": float(np.median(relative)),
                    "matched_below": int((relative * c.mean() < q.mean()).sum()),
                    "C_above_Q": bool(c.min() > q.max()),
                }
            )
        summaries.append(
            {
                "version": version,
                "assayed": len(raw),
                "mapped": len(merged),
                "proportion": len(merged) / len(raw),
                "higher_in_C": panel,
                "positive_control": panel >= 8,
            }
        )
    return [pd.DataFrame(x) for x in (origins, details, summaries)] + [
        pd.concat(isoforms, ignore_index=True)
    ], files


def binned_counts(side):
    c, g, z = get_spatial(side)
    use = (c.region & c.group.eq("tumor")).to_numpy()
    block = blocks(c)[use]
    x = {}
    for mode in ["Q20", "all_ten", "nuclear", "interior"]:
        method = "Q20" if mode == "all_ten" else mode
        genes = MODULES["synthesis"] if mode == "all_ten" else cc.PANEL
        ix = g.get_indexer(genes)
        j = g.get_indexer(MEASURES)
        require((ix >= 0).all() and (j >= 0).all(), "Synthesis or GTPase transcripts unavailable")
        values = z[method][use]
        group = np.minimum((values[:, ix] > 0).sum(axis=1), 2)
        total = c[method].to_numpy()[use]
        counts = values[:, j]
        v = np.column_stack(
            [np.ones(len(group), dtype=np.int64), total, counts, (counts > 0).astype(int)]
        )
        triples = (v[:, None, :] * (group[:, None, None] == np.arange(3)[None, :, None])).reshape(
            len(group), -1
        )
        ids, raw = group_reduce(block, triples)
        require(
            raw.shape == (len(ids), 18) and np.array_equal(raw.reshape(-1, 3, 6).sum((0, 1)), v.sum(0)),
            "Count reconciliation",
        )
        rng = np.random.default_rng(SEED + 29577 + ord(side))
        reps = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=DRAW)
        x[mode] = (len(ids), np.vstack((raw.sum(axis=0), reps @ raw)).reshape(-1, 3, 6))
    return x


def bounds(x, prefix):
    require(np.isfinite(x).all(), prefix + " undefined")
    l, h = np.quantile(x[1:], [0.025, 0.975])
    return {prefix: x[0], prefix + "_low": l, prefix + "_high": h}


def spatial():
    s, r = [binned_counts(side) for side in "SR"]
    bins = []
    stats = []
    for mode in s:
        c = np.stack((s[mode][1], r[mode][1]))
        totals = c[:, :, :, 1]
        target = c[:, :, :, 2:4]
        rates, weights, within, mix, delta = myeloid_mix.parts(totals, target)
        for k, gene in enumerate(MEASURES):
            observed = 1e4 * target[:, :, :, k].sum(axis=2) / totals.sum(axis=2)
            change = within[:, :, k].sum(axis=1)
            composition = mix[:, :, k].sum(axis=1)
            require(np.allclose(change + composition, delta[:, k], atol=1e-10), "Resampled rates")
            record = {
                "mode": mode,
                "gene": gene,
                "s": observed[0, 0],
                "r": observed[1, 0],
                "S_blocks": s[mode][0],
                "R_blocks": r[mode][0],
                "draws": DRAW,
            }
            for name, value in [
                ("difference", delta[:, k]),
                ("within", change),
                ("mix", composition),
                ("fold", observed[1] / observed[0]),
            ]:
                record.update(bounds(value, name))
            stats.append(record)
            for h in range(3):
                row = {"mode": mode, "gene": gene, "breadth": h}
                for j, side in enumerate("SR"):
                    values = c[j, 0, h]
                    row.update(
                        {
                            side + "_cells": int(values[0]),
                            side + "_total": int(values[1]),
                            side + "_count": int(values[2 + k]),
                            side + "_positive": int(values[4 + k]),
                            side + "_weight": weights[j, 0, h, 0],
                            side + "_rate": rates[j, 0, h, k],
                        }
                    )
                row.update(bounds(rates[1, :, h, k] / rates[0, :, h, k], "fold"))
                bins.append(row)
    return pd.DataFrame(bins), pd.DataFrame(stats)


def collect():
    deps = []
    files = []
    frames = [[], [], [], []]
    for i in range(10):
        proof = cc.FOLDER / f"{i}.json"
        r = readj(proof)
        sources = cc.sources(i)
        paths = cc.files(i)
        require(
            r["index"] == i and sign(sources) == r["inputs"] and sign(paths) == r["files"],
            "Stale cycle input",
        )
        deps.extend(sources)
        files.extend([proof, *paths])
        for j, p in enumerate(paths):
            frames[j].append(pd.read_parquet(p))
    return [pd.concat(v, ignore_index=True) for v in frames], deps, files


def summarize(data):
    indices = ["source", "population", "subset", "gene", "adjust"]
    rows = []
    for levels, x in data.groupby(indices, sort=True):
        require(x["sample"].is_unique, "Duplicated sample")
        r = x.target_r.dropna()
        percentile = x.percentile.dropna()
        raw = x.raw_r.dropna()
        rows.append(
            dict(zip(indices, levels, strict=True))
            | {
                "libraries": len(x),
                "cells": x.cells.sum(),
                "usable": len(r),
                "positive": int((r > 0).sum()),
                "negative": int((r < 0).sum()),
                "median": r.median(),
                "min": r.min(),
                "max": r.max(),
                "reference": x.control_r.median(),
                "percentile": percentile.median(),
                "lower_tenth": int((percentile <= 0.1).sum()),
                "raw_median": raw.median(),
                "raw_negative": int((raw < 0).sum()) if len(raw) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def main():
    require(
        sha(cc.RULES) == "ec70f376cbfb1ddb062b7fa88b0417d48a1074e90a32b2bb9e42e5de05e330be",
        "Check cycle analysis plan",
    )
    prior = before("metabolic", True)
    panels, deps, files = collect()
    control, details, refs, omitted = panels
    med = summarize(details)
    print(med[med.adjust == "complexity"].to_string(index=False))
    origin, verified = cultures()
    rates, stats = spatial()
    out = {
        "cycle_units": control,
        "cycle_links": details,
        "cycle_reference": refs,
        "cycle_omissions": omitted,
        "cycle_summary": med,
        "cycle_strata": rates,
        "cycle_mix": stats,
        **dict(
            zip(
                ["culture_origin", "culture_reporter", "culture_annotation", "culture_isoforms"],
                origin,
                strict=True,
            )
        ),
    }
    finish(
        "cycle",
        [tab(name, frame) for name, frame in out.items()],
        [
            Path(__file__),
            Path(cc.__file__),
            Path(myeloid_mix.__file__),
            Path(public.__file__),
            SOURCES,
            prior,
            *set(deps),
        ],
        files + verified,
        units="Exploratory matched-gene, detection and mixture checks. Mel-RM is one cultured line without independent mice.",
    )


if __name__ == "__main__":
    main()
