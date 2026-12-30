"""Mouse endothelial RNA in GSE110501, pooled xenograft and heart references."""

import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv, writej

from ..core import private, task
from . import public_files as public
from .base import HERE, TARGETS, WORK, div
from .multiplex import EC, MARKERS

PIN = HERE / "notch_sources.json"
PLAN = HERE / "notch_plan.json"
STORE = private(WORK / "notch")
GTF = "GSE110501_genes.gtf.gz"
SINGLE = "GSE110501_family.soft.gz"
PANEL = ["Hes1", "Hey1", "Hey2", "Nrarp"]
CUES = ["Notch1", "Notch4", "Dll4", "Jag1", "Efnb2", "Ephb4", "Foxc2"]
ALL = TARGETS + CUES + PANEL
MATRIX = MARKERS["matrix"].split()
LEUK = ["Lyz2", "Ptprc"]
KEEP = list(dict.fromkeys(ALL + EC + MATRIX + LEUK))
ARMS = ["hFc", "aflibercept", "anti-Dll4-Ab", "combo"]
RULES = ["main", "strict", "permissive"]
GSM = [f"GSM{k}" for k in range(2994872, 2994888)]


def source(i):
    gsm = GSM[i]
    pins = readj(PIN)
    paths, metadata = public.fetch({k: pins[k] for k in (SINGLE, GTF)})
    part = public.samples(paths[0])[gsm]
    url = public.field(part, "supplementary_file_1").replace("ftp://", "https://")
    fname = url.rsplit("/", 1)[-1]
    tissue = ["tumor", "heart"][(i // 4) % 2]
    arm = ARMS[i % 4]
    hour = [24, 72][i // 8]
    require(
        public.field(part, "source_name_ch1") == tissue
        and re.findall(r"treatment: (\S+)", part) == [arm + "." + str(hour) + "hr"]
        and "Mus musculus" in part
        and ".UMI.txt.gz" in fname
        and url.startswith(f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2994nnn/{gsm}/suppl/{gsm}_")
        and (("COLO205" in fname and "mm10" in fname) if tissue == "tumor" else "heart" in fname),
        "Pooled sample identity " + gsm,
    )
    more, extra = public.fetch({fname: pins[fname]}, {fname: url})
    return {"gsm": gsm, "arm": arm, "tissue": tissue, "hour": hour}, paths + more, metadata | extra


def annotation(gtf):
    markers = {}
    mt = set()
    pattern = re.compile(r'gene_id "([^"]+)".*gene_name "([^"]+)"')
    with gzip.open(gtf, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            g = pattern.search(line)
            if not g:
                continue
            key, sym = g.groups()
            if line.startswith("MT\t"):
                mt.add(key)
            if sym in KEEP:
                require(markers.setdefault(key, sym) == sym, "Gene collisions")
    require(len(mt) == 37 and set(markers.values()) == set(KEEP), "Missing mouse features")
    return mt, markers


def parse(path, mt, markers):
    features = set()
    chosen = {}
    with gzip.open(path, "rt") as f:
        keys = f.readline().rstrip().split("\t")
        n = len(keys) - 1
        require(keys[0] == "geneid" and n >= 20 and len(set(keys[1:])) == n, "Cell identifiers")
        total, detected, organelles = np.zeros((3, n), dtype="i8")
        for line in f:
            key, values = line.split("\t", 1)
            row = np.fromstring(values, dtype=np.int64, sep="\t")
            require(key not in features and len(row) == n and row.min() >= 0, "Feature rows")
            total += row
            detected += row > 0
            features.add(key)
            if key in mt:
                organelles += row
            if key in markers:
                gene = markers[key]
                chosen[gene] = chosen.get(gene, 0) + row
    require(mt <= features and set(chosen) == set(KEEP) and (total > 0).all(), "Omitted gene or cell")
    return pd.DataFrame(chosen), total, detected, organelles, len(features)


def gates(t, counts, genes, mt):
    e = t[EC].to_numpy()
    m = t[MATRIX].to_numpy()
    matrix = (m.sum(1) >= 5) & ((m > 0).sum(1) >= 2)
    immune = t[LEUK].sum(1).to_numpy() >= 2
    support = (e > 0).sum(1)
    qc = (genes >= 200) & (mt <= 0.15 * counts)
    any_ec = qc & (support >= 2) & (e.sum(1) >= 4) & (e[:, :4].sum(1) > 0)
    main = any_ec & ~immune & ~matrix
    return qc, {"main": main, "strict": main & (genes >= 500) & (support >= 3), "permissive": any_ec}


def calculate(i):
    info, sources, meta = source(i)
    mt, markers = annotation(sources[1])
    t, total, detected, org, m = parse(sources[2], mt, markers)
    qc, use = gates(t, total, detected, org)
    out = []
    h = t[ALL].copy()
    h["response"] = t[PANEL].sum(1)
    for key, keep in use.items():
        rows = h.loc[keep]
        sums = rows.sum()
        hits = (rows > 0).sum()
        den = total[keep].sum()
        for gene in h:
            out.append(
                info
                | {
                    "rule": key,
                    "gene": gene,
                    "features": m,
                    "barcodes": len(total),
                    "qc": qc.sum(),
                    "cells": keep.sum(),
                    "total": den,
                    "count": sums[gene],
                    "positive": hits[gene],
                    "cpm": div(sums[gene], den, 1e6).item(),
                }
            )
    frame = pd.DataFrame(out)
    dest = STORE / (GSM[i] + ".tsv")
    tsv(frame, dest)
    writej(
        dest.with_suffix(".json"),
        {
            "source": meta,
            "result": sha(dest),
            "code": sha(Path(__file__)),
            "plan": sha(PLAN),
            "pins": sha(PIN),
        },
    )
    print(info, len(total), qc.sum(), use["main"].sum(), m, flush=True)


if __name__ == "__main__":
    calculate(task())
