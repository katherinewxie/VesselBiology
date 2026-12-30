"""Read two public mouse melanoma RNA resources and GENCODE M39 loci."""

import gzip
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv, writej

from .common import CACHE_DIR, HERE, directories, relative

F = readj(HERE / "followup.json")


def source(name):
    url, expected = F["sources"][name]
    out = CACHE_DIR / name
    if not out.exists():
        ok = (
            "https://hgdownload.soe.ucsc.edu/goldenPath/mm39/database/",
            "https://ftp.ncbi.nlm.nih.gov/geo/series/",
        )
        require(url.startswith(ok) and Path(url).name == name and ".." not in url, "Public source URL")
        temp = out.with_suffix(f".{os.getpid()}.part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--connect-timeout",
                "25",
                "--max-time",
                "180",
                "--max-filesize",
                "125829120",
                url,
                "-o",
                str(temp),
            ],
            check=True,
        )
        require(sha(temp) == expected, "Updated file at public source")
        temp.replace(out)
    require(sha(out) == expected, f"Changed source {name}")
    return out


def positions():
    """Use chromosome coordinates for all transcripts mapped to each exact ENSMUSG panel ID."""
    catalog = readj(CACHE_DIR / "catalog.json")
    ids = catalog["panel"]
    tx = {}
    with gzip.open(source("wgEncodeGencodeAttrsVM39.txt.gz"), "rt") as f:
        for line in f:
            row = line.split("\t")
            gene = row[0].split(".")[0]
            if gene in ids:
                require(row[4] not in tx, "Ambiguous transcript")
                tx[row[4]] = gene
    bounds = {}
    ambiguous = set()
    with gzip.open(source("wgEncodeGencodeCompVM39.txt.gz"), "rt") as f:
        for line in f:
            _, key, chrom, _, start, end, *_ = line.split("\t")
            if key not in tx or not re.fullmatch("chr([1-9]|1[0-9]|X|Y|M)", chrom):
                continue
            gene = tx[key]
            start, end = int(start), int(end)
            if gene in bounds:
                prev, a, b = bounds[gene]
                if prev != chrom:
                    ambiguous.add(gene)
                start, end = min(start, a), max(end, b)
            bounds[gene] = chrom, start, end
    out = []
    for gene, symbol in ids.items():
        if gene not in bounds or gene in ambiguous:
            continue
        chrom, start, end = bounds[gene]
        out.append(
            {
                "ensembl": gene,
                "gene": symbol,
                "chrom": chrom,
                "start": start,
                "end": end,
                "mid": (start + end) // 2,
            }
        )
    result = pd.DataFrame(out).sort_values("gene")
    require(len(result) > 4900 and result.gene.is_unique, "Review panel coverage")
    return result


def read_soft(accession):
    labels = {}
    names = {}
    data = {}
    tables = {}
    with gzip.open(source(accession + "_family.soft.gz"), "rt") as f:
        for line in f:
            line = line.rstrip("\n\r")
            if line.startswith("^PLATFORM = "):
                platform = line.split(" = ")[1]
            if line == "!platform_table_begin":
                header = next(f).strip().split("\t")
                col = header.index("Gene Symbol")
                for line in f:
                    if line.startswith("!platform_table_end"):
                        break
                    row = line.rstrip("\n\r").split("\t")
                    symbol = row[col].strip()
                    if re.fullmatch("[A-Za-z0-9_.-]+", symbol) and symbol != "---":
                        require(row[0] not in labels, "Duplicated probe ID")
                        labels[row[0]] = symbol
            if line.startswith("^SAMPLE = "):
                sample = line.split(" = ")[1]
            if line.startswith("!Sample_title = "):
                names[sample] = line.split(" = ")[1]
            if line.startswith("!Sample_data_processing = "):
                tables[sample] = line.split(" = ")[1]
            if line == "!sample_table_begin":
                head = next(f).split()
                require(head[:2] == ["ID_REF", "VALUE"], "Unexpected GEO value fields")
                values = {}
                for line in f:
                    if line.startswith("!sample_table_end"):
                        break
                    k, v, *_ = line.split("\t")
                    if k in labels:
                        require(k not in values, "Duplicated sample probe")
                        values[k] = float(v)
                data[sample] = values
    frame = pd.DataFrame(data)
    require(np.isfinite(frame.values).all() and len(frame) == len(labels), "Incomplete array")
    frame = frame.groupby(pd.Series(labels)).median()
    return (
        frame,
        names,
        {
            "accession": accession,
            "platform": platform,
            "n_arrays": len(names),
            "n_probes": len(labels),
            "n_symbols": len(frame),
            "normalizations": sorted(set(tables.values())),
        },
    )


def b16_reference():
    """All low-oxygen arrays are grouped by experiment. No CoCl2 or reoxygenated samples."""
    a, names, one = read_soft("GSE33607")
    require(
        one["platform"] == "GPL81" and len(names) == 21 and "RMA" in str(one["normalizations"]),
        "Review GSE33607",
    )
    sets = {}
    experiments = {}
    for i in range(3):
        experiment = [
            k
            for k, v in names.items()
            if ((f"experiment {i}" in v) if i else ("experiment" not in v.replace("experimental", "")))
        ]
        ref = [k for k in experiment if "(21% oxygen)" in names[k]]
        low = [k for k in experiment if "(1% oxygen)" in names[k]]
        require((len(ref), len(low)) == (2, 3), "Changed experiment")
        experiments[i] = {"low": low, "controls": ref}
        sets[f"batch_{i}"] = a[low].mean(1) - a[ref].mean(1)
    one["experiments"] = experiments
    x = pd.DataFrame(sets)
    avg = x.mean(1)
    inc = (avg >= np.log2(1.5)) & (x.min(1) >= np.log2(1.2))
    dec = (avg <= -np.log2(1.5)) & (x.max(1) <= -np.log2(1.2))
    x["mean_log2"] = avg
    x["class"] = np.select([inc, dec], ["induced", "repressed"], default="other")
    one["genes"] = dict(Counter(x["class"]))
    b, titles, two = read_soft("GSE14727")
    require(
        two["platform"] == "GPL8321"
        and len(titles) == 6
        and two["normalizations"] == ["GCOS"]
        and b.min().min() >= 0,
        "Review GSE14727",
    )
    b = np.log2(1 + b.rename(columns=titles))
    b = b - b.median(0)
    x["chronic_log2"] = b["Chronic hypoxia"] - b["Normoxia"]
    x["cyclic_log2"] = b["Cyclic hypoxia"] - b["Normoxia"]
    x["both"] = (x.chronic_log2 * avg > 0) & (x.cyclic_log2 * avg > 0)
    two["included"] = {
        k: v for k, v in titles.items() if v in {"Chronic hypoxia", "Cyclic hypoxia", "Normoxia"}
    }
    two["check"] = {}
    for name in ["induced", "repressed"]:
        vals = x.loc[x["class"] == name].dropna()
        two["check"][name] = {
            "symbols": len(vals),
            "both": int(vals.both.sum()),
            "chronic_median": float(vals.chronic_log2.median()),
            "cyclic_median": float(vals.cyclic_log2.median()),
        }
    return x.rename_axis("gene").reset_index(), [one, two]


def run():
    directories()
    pos = positions()
    b, info = b16_reference()
    path = CACHE_DIR / "loci.tsv"
    expr = CACHE_DIR / "reference.tsv"
    tsv(pos, path)
    tsv(b, expr)
    sources = [source(k) for k in F["sources"]]
    record = {
        "inputs": relative(
            [Path(__file__), HERE / "followup.json", CACHE_DIR / "catalog.json", *sources]
        ),
        "files": relative([path, expr]),
        "n_loci": len(pos),
        "public": info,
    }
    writej(CACHE_DIR / "followup_sources.json", record)
    print(len(pos), info, flush=True)


if __name__ == "__main__":
    run()
