"""Post hoc external checks in published retinal and tumor-associated mouse endothelium."""

import gzip
import os
import re
import subprocess
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv, writej

from ...core import task
from .common import HERE, PROGRAMS, WORKDIR, mkdir, signed
from .robust import weights
from .tables import divide

CONFIG = HERE / "followup.json"
F = readj(CONFIG)


def source(name):
    url, digest = F["sources"][name]
    f = WORKDIR / name
    if not f.exists():
        require(
            url.startswith(
                ("https://ftp.ncbi.nlm.nih.gov/geo/", "https://ndownloader.figshare.com/files/")
            )
            and ".." not in url,
            "Unexpected public URL",
        )
        tmp = f.with_suffix(f".{os.getpid()}.partial")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--connect-timeout",
                "25",
                "--max-time",
                "120",
                "--max-filesize",
                "30000000",
                url,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        require(sha(tmp) == digest, "Published source changed")
        tmp.replace(f)
    require(sha(f) == digest, "Changed public source")
    return f


def retina_arrays(path):
    groups = {}
    data = {}
    labels = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("^PLATFORM"):
                require(line.strip() == "^PLATFORM = GPL7042", "Expected array platform")
            if line.startswith("!platform_table_begin"):
                h = next(fh).strip().split("\t")
                column = h.index("GENE_SYMBOL")
                for l in fh:
                    if l.startswith("!platform_table_end"):
                        break
                    row = l.rstrip("\n").split("\t")
                    name = row[column].strip()
                    if row[2] == "FALSE" and re.fullmatch("[A-Za-z0-9_.-]+", name) and name != "---":
                        require(row[0] not in labels, "Repeated probe")
                        labels[row[0]] = name
            if line.startswith("^SAMPLE = "):
                key = line.strip().split()[-1]
            if line.startswith("!Sample_title = "):
                name = line.split(" = ")[-1].strip().split(".")[0]
                groups[key] = {
                    "tip": "tip",
                    "stalk": "stalk",
                    "non_vasculature_retina_control": "other",
                }[name]
            if line.startswith("#VALUE ="):
                require("test/reference" in line and "non logged" in line, "Unexpected scale")
            if line.startswith("!sample_table_begin"):
                require(next(fh).strip().split() == ["ID_REF", "VALUE"], "Unexpected columns")
                values = {}
                for l in fh:
                    if l.startswith("!sample_table_end"):
                        break
                    probe, value = l.rstrip("\n").split("\t")[:2]
                    if probe in labels and value.strip().lower() not in ("", "null", "na", "nan"):
                        f = float(value)
                        if np.isfinite(f) and f > 0:
                            values[probe] = np.log2(f)
                data[key] = values
    ids = pd.Series(groups)
    counts = ids.value_counts()
    require(counts.to_dict() == {"tip": 6, "stalk": 4, "other": 3}, "Unknown study allocation")
    mat = pd.DataFrame(data).groupby(pd.Series(labels)).median()
    require(mat.index.is_unique and len(mat) > 5000, "Probe aggregation")
    return mat, ids


def retina_signature(mat, ids):
    a, b, c = [mat.loc[:, ids.index[ids == k]] for k in ["tip", "stalk", "other"]]
    good = (a.count(1) >= 4) & (b.count(1) >= 3) & (c.count(1) >= 2)
    t, s, o = a.median(1), b.median(1), c.median(1)
    dx = t - s
    deletions = pd.concat(
        [a.drop(columns=[k]).median(1) - s for k in a] + [t - b.drop(columns=[k]).median(1) for k in b],
        axis=1,
    )
    high, low = np.log2(1.5), np.log2(1.2)
    plus = good & (dx >= high) & (t - o >= high) & (deletions.min(1) >= low)
    minus = good & (dx <= -high) & (s - o >= high) & (deletions.max(1) <= -low)
    out = pd.DataFrame(
        {
            "gene": mat.index,
            "tip_n": a.count(1),
            "stalk_n": b.count(1),
            "other_n": c.count(1),
            "covered": good,
            "tip_stalk": dx,
            "tip_other": t - o,
            "stalk_other": s - o,
            "leave_lo": deletions.min(1),
            "leave_hi": deletions.max(1),
            "class": np.select([plus, minus], ["tip", "stalk"], default="other"),
        }
    )
    return out.reset_index(drop=True)


def supplement(path):
    # Zhao et al., Supplementary Table S3. It reports only shared heart and tumor markers.
    with ZipFile(path) as archive:
        root = ElementTree.fromstring(archive.read("ppt/slides/slide10.xml"))
    rows = []
    for row in root.findall(".//{*}tr"):
        rows.append(
            [
                "".join(t.text or "" for t in node.findall(".//{*}t")).strip()
                for node in row.findall("{*}tc")
            ]
        )
    require(rows[0][:2] == ["Gene", "Tumor EC Subpopulation"] and len(rows) == 20, "Supplement mismatch")
    table = pd.DataFrame(rows[1:], columns=["gene", "class", "heart"])
    require(table.gene.is_unique and set(table["class"]) == {"tip", "stalk"}, "Unknown source labels")
    return table


def public_cells(path):
    raw = pd.read_csv(path, sep="\t", index_col=0)
    require(raw.index.name == "geneid" and raw.columns.is_unique and raw.values.min() >= 0, "UMI layout")
    raw.index = raw.index.str.rsplit("_", n=3).str[0]
    raw = raw.groupby(level=0).sum()
    g = F["public_gate"].split()
    total = raw.sum(0)
    require(set(g) <= set(raw.index) and len(raw) > 13000, "Supplement coverage")
    good = (
        ((raw.loc[g] > 0).sum(0) >= 3)
        & (raw.loc[["Cdh5", "Tie1", "Cldn5"]].sum(0) > 0)
        & (raw.loc[["Prox1", "Ptprc"]].sum(0) == 0)
        & (total >= 250)
    )
    require(good.sum() >= 50, "Low EC support")
    counts = raw.loc[:, good].T
    return counts, len(good)


def receptor_contrasts(x, markers):
    targets = set().union(*markers.values()) | {"Aplnr"}
    require(targets <= set(x), "Reference marker coverage")
    depth = x.sum(1).to_numpy()
    bg = depth - x.loc[:, sorted(targets)].sum(1).to_numpy()
    group = (x["Aplnr"] > 0).to_numpy()
    bins = np.digitize(bg, F["public_depth_cuts"])[:, None]
    y = np.column_stack([x[v].sum(1) for v in markers.values()])
    rows = []
    for method in ["raw", "depth"]:
        use = [~group, group]
        if method == "depth":
            w, n, common = weights(*(bins[i] for i in use), minimum=2)
        else:
            w = [np.ones(i.sum()) / i.sum() for i in use]
            n = 1
            common = min(i.sum() for i in use)
        row = {"control": method, "marker": list(markers), "bins": n, "common": common}
        for g, i, v in zip(["negative", "positive"], use, w, strict=True):
            row[g + "_n"] = int(i.sum())
            row[g + "_included"] = int((v > 0).sum())
            row[g + "_depth"] = v @ depth[i]
            row[g + "_per10k"] = 1e4 * (v @ y[i]) / (v @ depth[i])
            row[g + "_pct"] = 100 * (v @ (y[i] > 0))
        row["rr"] = divide(row["positive_per10k"], row["negative_per10k"])
        rows.append(pd.DataFrame(row))
    return pd.concat(rows, ignore_index=True)


def run(i):
    mkdir()
    files = [
        CONFIG,
        Path(__file__),
        HERE / "robust.py",
        HERE / "common.py",
        HERE / "tables.py",
        HERE / "plan.json",
    ]
    paths = []
    summary = {}
    if i == 0:
        archive = source("GSE19284_family.soft.gz")
        pptx = source("ec_ref.pptx")
        files.extend([archive, pptx])
        data, labels = retina_arrays(archive)
        frame = retina_signature(data, labels)
        cohort = supplement(pptx)
        summary = {
            "retina": labels.to_dict(),
            "covered": int(frame.covered.sum()),
            "n_genes": len(data),
            "retina_counts": frame["class"].value_counts().to_dict(),
            "overlap": cohort["class"].value_counts().to_dict(),
        }
        for name, d in [("retinal", frame), ("overlap", cohort)]:
            path = WORKDIR / f"{name}.tsv"
            tsv(d, path)
            paths.append(path)
        print(frame[frame.gene.isin(F["leads"].split())].round(3).to_string(index=False))
    else:
        key = ["GSM2994872", "GSM2994880"][i - 1]
        series = source("GSE110501_family.soft.gz")
        path = source(key + ".txt.gz")
        files.extend([series, path])
        with gzip.open(series, "rt") as f:
            info = f.read().split("^SAMPLE = " + key)[1].split("^SAMPLE = ")[0]
        require(
            F["sources"][path.name][0].split("/")[-1] in info and "COLO205.xenograft.hFc" in info,
            "Control identity",
        )
        x, n = public_cells(path)
        markers = {
            k: [k]
            for k in [
                "Apln",
                "Angpt2",
                "Cxcr4",
                "Pgf",
                "Igfbp3",
                "Esm1",
                "Kcne3",
                "Mki67",
                "Rgcc",
                "Mest",
                "Cfb",
                "Gja4",
                "Vcam1",
                "Dll4",
            ]
        }
        markers.update({k: PROGRAMS[k] for k in ["division", "sprout"]})
        frame = receptor_contrasts(x, markers)
        frame.insert(0, "accession", key)
        dest = WORKDIR / (key + ".tsv")
        paths.append(dest)
        tsv(frame, dest)
        summary = {
            "sample": key,
            "control": info.split("!Sample_title = ")[1].split("\n")[0],
            "total": n,
            "ec": len(x),
            "positive": int((x.Aplnr > 0).sum()),
        }
        print(
            frame.loc[frame.control == "depth", ["marker", "negative_per10k", "positive_per10k", "rr"]]
            .round(3)
            .to_string(index=False)
        )
    print(summary)
    writej(
        WORKDIR / f"ref{i}.json",
        {
            "inputs": signed(files),
            "files": signed(paths),
            "summary": summary,
            "job": os.environ["SLURM_JOB_ID"],
        },
    )


if __name__ == "__main__":
    run(task())
