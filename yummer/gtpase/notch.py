"""RNA in the context of mouse DLL4 perturbations. No substitute for spatial Rhoq."""

import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv

from . import notch_cells as nc
from . import notch_nuclei, panel_map, references
from . import public_files as public
from .base import DRAW, HERE, SEED, WORK, before, div, finish, loadtab, tab
from .spatial import blocks, group_reduce

KEY = HERE / "notch_mapping.json"
BULK = "GSE231612_family.soft.gz"
SIGNALS = [*nc.ALL, "response"]
MODE = {1: "Dll4deletion", 2: "Rbpjdeletion", 3: "aDll4"}


def resolve():
    mapping = readj(KEY)
    uri = mapping["source"]
    require(
        uri.startswith("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=sra&id="),
        "Use the archived SRA experiments",
    )
    path = public.DIRECTORY / "GSE231612_SRA.xml"
    if not path.exists():
        temp = path.with_suffix(f".{os.getpid()}.part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "25",
                "--max-time",
                "120",
                "--retry",
                "2",
                "--max-filesize",
                "8388608",
                uri,
                "-o",
                str(temp),
            ],
            check=True,
        )
        temp.replace(path)
    link = {}
    for package in ET.parse(path).getroot():
        exp = package.find("EXPERIMENT").attrib["accession"]
        (run,) = package.findall(".//RUN")
        gsm = run.attrib["alias"].split("_")[0]
        names = {
            p.attrib["filename"].split("__")[0]
            for p in run.findall(".//SRAFile")
            if p.attrib["filename"].endswith(".fastq.gz")
        }
        (col,) = names
        require(gsm not in link and re.fullmatch(r"MF\d+|VC_RNA_\d+", col), "SRA library")
        link[gsm] = {"run": run.attrib["accession"], "experiment": exp, "column": col}
    require(
        link == mapping["mapping"]
        and len(link) == 30
        and len({a["column"] for a in link.values()}) == 30,
        "Published sample labels",
    )
    return link, path


def measurements(genes):
    """Do not treat genes filtered out of a count matrix as observed zeros."""
    v = genes.reindex(nc.ALL).astype("f8")
    v.loc["response"] = v[nc.PANEL].sum(min_count=len(nc.PANEL))
    return v


def contrast(x, y):
    """Library-level descriptive log contrast and full delete-one range."""
    if not np.isfinite(np.r_[x, y]).all():
        return [np.nan] * 4
    a, b = np.log2(1 + x), np.log2(1 + y)
    delta = b.mean() - a.mean()
    omit = [b.mean() - np.delete(a, j).mean() for j in range(len(a))] + [
        np.delete(b, j).mean() - a.mean() for j in range(len(b))
    ]
    return [delta, 2**delta, 2 ** min(omit), 2 ** max(omit)]


def mouse_bulk():
    pins = {k: v for k, v in readj(nc.PIN).items() if k.startswith("GSE231612")}
    sources, urls = public.fetch(pins)
    files = {p.name: p for p in sources}
    meta = public.samples(files[BULK])
    link, sra = resolve()
    require(set(meta) == set(link), "All GEO records linked to SRA")
    m = {}
    for ver in [76, 91]:
        q = pd.read_csv(
            files[f"GSE231612_NormCounts_GRCm38_{ver}.txt.gz"], sep="\t", keep_default_na=False
        )
        selected = q[q.Name.isin(nc.ALL)]
        require(selected.Name.is_unique and selected.ID.is_unique, "Ambiguous genes in sorted study")
        matrix = selected.drop(columns="ID").set_index("Name")
        require(
            matrix.ge(0).all().all()
            and np.isfinite(matrix.to_numpy()).all()
            and not set(m).intersection(matrix),
            "Normalized counts",
        )
        for col in matrix:
            m[col] = (ver, measurements(matrix[col]))
    require(set(m) == {q["column"] for q in link.values()}, "Unlinked counts")
    rows = []
    for gsm, part in meta.items():
        info = link[gsm]
        title = public.field(part, "title")
        tissue, arm, rep = re.fullmatch(
            r"(Heart|Lung|Brain|Liver)_ECs_([A-Za-z0-9]+)[_ ]Biol rep ?(\d+)", title
        ).groups()
        group = int(re.search(r"!Sample_characteristics_ch1 = group: (\d)", part)[1])
        ver, a = m[info["column"]]
        require(
            arm in ("Control", MODE[group])
            and ver == (91 if group == 2 else 76)
            and "tissue: " + tissue in part
            and info["experiment"] in part,
            "Column metadata " + gsm,
        )
        rows.append(
            info
            | dict(
                gsm=gsm,
                group=group,
                tissue=tissue,
                treatment=MODE[group],
                arm=arm,
                rep=rep,
                annotation=ver,
                **a.to_dict(),
            )
        )
    profiles = pd.DataFrame(rows)
    data = []
    for (tissue, drug), q in profiles.groupby(["tissue", "treatment"]):
        base = q[q.arm == "Control"]
        test = q[q.arm == drug]
        require(min(len(base), len(test)) >= 2 and len(q) == len(base) + len(test), "Unsupported group")
        for k in SIGNALS:
            a = base[k].to_numpy()
            b = test[k].to_numpy()
            change, ratio, low, high = contrast(a, b)
            data.append(
                {
                    "tissue": tissue,
                    "treatment": drug,
                    "gene": k,
                    "controls": len(a),
                    "interventions": len(b),
                    "control": a.mean(),
                    "treated": b.mean(),
                    "delta": change,
                    "fold": ratio,
                    "omit_min": low,
                    "omit_max": high,
                }
            )
    d = pd.DataFrame(data)
    test = d[(d.gene == "Rhoq") & (d.tissue == "Liver") & d.treatment.isin(["Dll4deletion", "aDll4"])]
    require(
        len(d) == 6 * len(SIGNALS) and len(test) == 2 and test.fold.notna().all(),
        "Primary liver comparison",
    )
    return profiles, d, bool((test.omit_max < 1).all() and (test.fold < 1).all()), [*sources, sra], urls


def pools():
    sources = set()
    meta = {}
    dfs = []
    for i, gsm in enumerate(nc.GSM):
        info, paths, origin = nc.source(i)
        dst = nc.STORE / (gsm + ".tsv")
        proof = dst.with_suffix(".json")
        r = readj(proof)
        require(
            r
            == {
                "source": origin,
                "result": sha(dst),
                "code": sha(Path(nc.__file__)),
                "plan": sha(nc.PLAN),
                "pins": sha(nc.PIN),
            },
            "Stale pooled inputs",
        )
        t = pd.read_csv(dst, sep="\t")
        require(
            all(t[k].eq(v).all() for k, v in info.items()) and len(t) == len(SIGNALS) * len(nc.RULES),
            "UMI sample metadata",
        )
        dfs.append(t)
        sources.update([*paths, dst, proof])
        meta.update(origin)
    f = pd.concat(dfs, ignore_index=True)
    data = []
    for (tissue, hour, rule, g), q in f.groupby(["tissue", "hour", "rule", "gene"]):
        x = q.set_index("arm", verify_integrity=True)
        for base, drug in zip(nc.ARMS[:2], nc.ARMS[2:], strict=True):
            a, b = x.loc[base], x.loc[drug]
            data.append(
                {
                    "tissue": tissue,
                    "hour": hour,
                    "rule": rule,
                    "gene": g,
                    "control": base,
                    "block": drug,
                    "base_cells": a.cells,
                    "block_cells": b.cells,
                    "base_count": a["count"],
                    "block_count": b["count"],
                    "base_cpm": a.cpm,
                    "block_cpm": b.cpm,
                    "delta": b.cpm - a.cpm,
                    "fold": div(b.cpm, a.cpm).item(),
                    "supported": bool(min(a.cells, b.cells) >= 20 and (a["count"] + b["count"]) >= 10),
                }
            )
    return f, pd.DataFrame(data), sorted(sources), meta


def context():
    data = []
    g = loadtab("skin_groups")
    with np.load(WORK / "skin_bulk.npz") as arc:
        p = pd.Index(arc["genes"])
        indices = p.get_indexer(nc.ALL)
        require(indices.min() >= 0 and arc["common"][indices].all(), "Missing atlas genes")
        x = arc["counts"][:, indices].astype("i8")
    for unit in ("sample", "sub_sample"):
        for label, v in g[g.lineage == "Endothelial"].groupby(unit):
            a = measurements(pd.Series(x[v.index].sum(0), index=nc.ALL))
            for k in SIGNALS:
                data.append(
                    {
                        "source": "skin",
                        "unit": unit,
                        "label": label,
                        "region": v["sample"].iloc[0],
                        "mouse": None,
                        "gene": k,
                        "cells": v.n.sum(),
                        "total": v.common.sum(),
                        "count": a[k],
                        "cpm": 1e6 * a[k] / v.common.sum(),
                    }
                )
    ec = pd.read_csv(references.BASE / references.EC, sep="\t", index_col=0, keep_default_na=False)
    origin = loadtab("sorted_ec").query("gene=='Rhoq'")
    for item in origin.itertuples():
        x = ec.loc[~ec.index.duplicated(keep=False), item.sample]
        a = measurements(x)
        require(
            a.Rhoq == item.count and np.isclose(item.total, ec[item.sample].sum()), "YUMMER EC profiles"
        )
        for k in SIGNALS:
            data.append(
                {
                    "source": "GSE319704",
                    "unit": "library",
                    "label": item.sample,
                    "region": item.site,
                    "mouse": int(item.mouse),
                    "gene": k,
                    "cells": None,
                    "total": item.total,
                    "count": a[k],
                    "cpm": 1e6 * a[k] / item.total,
                }
            )
    return pd.DataFrame(data)


def section(side):
    c, _, _, x, p = panel_map.read(side)
    require("Rhoq" not in p and all(gene in p for gene in nc.ALL if gene != "Rhoq"), "Panel identity")
    records = []
    samples = {}
    fg = [gene for gene in nc.ALL if gene != "Rhoq"]
    raw = x[:, p.get_indexer(fg)].toarray()
    for q in ["Q20", "nuclear"]:
        keys = fg
        require(notch_nuclei.GENES.tolist() == fg, "Target order")
        y = raw if q == "Q20" else notch_nuclei.read(side)
        t = pd.DataFrame(y, columns=keys, dtype="i8")
        if set(nc.PANEL) <= set(t):
            t["response"] = t[nc.PANEL].sum(1)
            for gene in nc.PANEL:
                t["without_" + gene] = t["response"] - t[gene]
        den = c[q].to_numpy()
        for rule in ["group", "tight", "guard"] if q == "Q20" else ["group"]:
            for lineage in ["tumor", "endothelial"]:
                keep = (c[rule].eq(lineage) & c.region).to_numpy()
                if keep.sum() < 20:
                    continue
                f = t[keep]
                use = den[keep]
                idx, s = group_reduce(blocks(c)[keep], np.column_stack([use, f]))
                n = len(idx)
                rng = np.random.default_rng(SEED + 921 + ord(side))
                draws = rng.multinomial(n, np.full(n, 1 / n), size=DRAW)
                v = np.vstack([s.sum(0), draws @ s])
                values = div(v[:, 1:], v[:, :1], 1e4)
                for j, k in enumerate(f.columns):
                    base = {
                        "side": side,
                        "rule": rule,
                        "group": lineage,
                        "mode": q,
                        "gene": k,
                        "cells": len(f),
                        "blocks": n,
                        "total": int(v[0, 0]),
                        "count": int(v[0, j + 1]),
                        "positive": int((f[k] > 0).sum()),
                        "rate": values[0, j],
                    }
                    records.append(base)
                    samples[(rule, lineage, q, k)] = values[:, j]
    return pd.DataFrame(records), samples


def local():
    s, u = section("S")
    r, v = section("R")
    data = []
    for (rule, group, mode, k), a in u.items():
        if (rule, group, mode, k) not in v:
            continue
        b = v[rule, group, mode, k]
        row = {"rule": rule, "group": group, "mode": mode, "gene": k, "S": a[0], "R": b[0]}
        for name, vals in [("delta", b - a), ("fold", div(b, a))]:
            y = vals[1:][np.isfinite(vals[1:])]
            row[name] = vals[0]
            row[name + "_finite"] = len(y)
            row[name + "_low"], row[name + "_high"] = (
                np.quantile(y, [0.025, 0.975]) if len(y) else [np.nan, np.nan]
            )
        data.append(row)
    return pd.concat([s, r], ignore_index=True), pd.DataFrame(data)


def main():
    a, b, success, p, urls = mouse_bulk()
    c, d = local()
    e = context()
    u, v, src, meta = pools()
    tables = {
        "notch_samples": a,
        "notch_interventions": b,
        "notch_local": c,
        "notch_spatial": d,
        "notch_endothelium": e,
        "notch_pools": u,
        "notch_blockade": v,
    }
    print(b.query("gene=='Rhoq'").round(3).to_string(index=False))
    print(
        d.query("rule=='group' and mode=='Q20'")[
            ["group", "gene", "S", "R", "fold", "fold_low", "fold_high"]
        ]
        .round(2)
        .to_string(index=False)
    )
    print(v.query("rule=='main' and gene=='Rhoq'").round(2).to_string(index=False))
    if sys.argv[1:] == ["preview"]:
        for k, t in tables.items():
            tsv(t, nc.STORE / (k + ".tsv"))
        return
    require(not sys.argv[1:], "Unexpected argument")
    deps = [before(i) for i in ("spatial", "references", "native_S", "native_R", "skin_intake")]
    finish(
        "notch",
        [tab(k, t) for k, t in tables.items()],
        [
            Path(__file__),
            KEY,
            nc.PLAN,
            nc.PIN,
            Path(nc.__file__),
            Path(panel_map.__file__),
            Path(notch_nuclei.__file__),
            HERE.parent / "molecules.py",
            Path(public.__file__),
            HERE / "multiplex.py",
            HERE / "spatial.py",
            HERE / "references.py",
            HERE.parent / "response/refcheck/plan.json",
            *deps,
        ],
        [*p, *src, *notch_nuclei.paths("S"), *notch_nuclei.paths("R")],
        success=success,
        public_sources=urls | meta,
        scope="Conditional spatial associations and mouse endothelial perturbation contexts. No imputation.",
    )


if __name__ == "__main__":
    main()
