"""Post hoc tests of cell cycle overlap, B16 expression direction and genomic context."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv, writej

from ...core import ROOT, SAMPLES, task
from ..base import load_cells, matrix
from .common import BASE, CACHE_DIR, HERE, PARENT, P, directories, relative
from .references import F
from .screen import calibration, centered_ranks, contrast, get_data, membership, reductions


def inputs(group):
    names = [group] if group != "difference" else ["tumor", "myeloid"]
    paths = [
        Path(__file__),
        HERE / "followup.json",
        HERE / "references.py",
        HERE / "screen.py",
        HERE / "common.py",
        HERE / "plan.json",
        PARENT,
        CACHE_DIR / "followup_sources.json",
        CACHE_DIR / "loci.tsv",
        CACHE_DIR / "reference.tsv",
    ]
    for name in names:
        paths.extend(
            [CACHE_DIR / f"{name}_{tag}" for tag in ("genes.tsv", "catalog.tsv", "screen.json")]
        )
    for sample in SAMPLES:
        paths.extend([BASE / sample / "cells.parquet", BASE / sample / "cells.json"])
    for path in paths:
        if path.suffix == ".json" and (
            path.name.endswith("_screen.json") or path.name == "followup_sources.json"
        ):
            r = readj(path)
            for key, digest in {**r["inputs"], **r["files"]}.items():
                require(sha(ROOT / key) == digest, f"Changed source {key}")
    return paths


def read(name):
    return pd.read_csv(CACHE_DIR / (name + ".tsv"), sep="\t", float_precision="round_trip")


def chromosome_table(group, seq):
    """A chromosome or 25 Mb span needs support before inspecting the direction."""
    if group == "difference":
        a, b = [read(k + "_genes") for k in ["tumor", "myeloid"]]
        require(np.array_equal(a.gene, b.gene), "Inconsistent columns")
        g = a.copy()
        g["supported"] &= b.supported
        g["targeted"] |= b.targeted
        for k in [k for k in g if k.endswith("_log2")]:
            g[k] -= b[k]
        mean = (a.s_per10k + a.r_per10k + b.s_per10k + b.r_per10k) / 4
    else:
        g = read(group + "_genes")
        mean = (g.s_per10k + g.r_per10k) / 2
    catalog = read("bulk_catalog").set_index("id")
    cycle = set(catalog.loc["R-MMU-1640170", "panel_genes"].split())
    positions = read("loci").set_index("ensembl")
    loc = positions.reindex(g.ensembl).reset_index(drop=True)
    require((g.gene[loc.gene.notna()] == loc.gene.dropna()).all(), "Gene locus mismatch")
    use = (g.supported & loc.chrom.notna()).to_numpy()
    strict = (use & ~g.targeted & ~g.gene.isin(F["triggers"] + list(cycle))).to_numpy()
    require(set(loc.loc[g.gene.isin(F["triggers"]), "chrom"]) == {"chrX"}, "X locus check")
    x = g.main_log2.to_numpy()
    score, _, bins = centered_ranks(mean.to_numpy(), x, use)
    rows = []
    for scale in ["chromosome", "band"]:
        d = loc[use].copy()
        if scale == "band":
            d["id"] = d.chrom + ":" + ((d.mid // F["band_bp"]).astype(int) * 25).astype(str) + "Mb"
        else:
            d["id"] = d.chrom
        eligible = {k: q.index.to_numpy() for k, q in d.groupby("id") if len(q) >= F[scale + "_minimum"]}
        matrix = membership(eligible, len(x))
        cal = calibration(matrix, score, bins, P["seed"] + 100 + 2 * seq + (scale == "band"))
        for i, (key, ix) in enumerate(eligible.items()):
            clean = ix[strict[ix]]
            rows.append(
                {
                    "stratum": group,
                    "scale": scale,
                    "region": key,
                    "n": len(ix),
                    "median": np.median(x[ix]),
                    "up": int((x[ix] > 0).sum()),
                    "strict_n": len(clean),
                    "strict_median": float(np.median(x[clean])) if len(clean) >= 8 else None,
                    "equal": np.median(g.equal_log2.to_numpy()[ix]),
                    **cal.iloc[i].to_dict(),
                }
            )
    return pd.DataFrame(rows)


def weights(a, b, minimum):
    """Exact overlap on prespecified coarsened bins. Each section has unit total weight."""
    labels = np.vstack([a, b])
    _, levels = np.unique(labels, axis=0, return_inverse=True)
    ix = np.split(levels.ravel(), [len(a)])
    size = levels.max() + 1
    n, m = [np.bincount(l, minlength=size) for l in ix]
    shared = np.minimum(n, m)
    shared[shared < minimum] = 0
    require(shared.sum() > 0, "No joint support")
    w = [shared[idx] / counts[idx] / shared.sum() for idx, counts in zip(ix, [n, m], strict=True)]
    for z, idx in zip(w, ix, strict=True):
        require(
            np.allclose(np.bincount(idx, weights=z, minlength=size), shared / shared.sum()),
            "Weight mismatch",
        )
    return w, int(shared.sum()), int((shared > 0).sum())


def features(x, g):
    p = readj(PARENT)["modules"]
    cl = [p[k].split() for k in ["division", "synthesis"]]
    total = np.asarray(x.sum(1)).ravel()
    require((total >= 50).all(), "Low depth")
    sets = []
    for genes in cl:
        cols = g.get_indexer(genes)
        require(min(cols) >= 0, "Missing matching gene")
        sets.append(x[:, cols].toarray())
    a, b = [m.sum(axis=1) * 1e4 / total for m in sets]
    d = np.digitize(total, F["depth_cuts"])
    q, r, s = [np.digitize(v, F["cycle_rate_cuts"]) for v in [a + b, a, b]]
    j, k = [np.digitize((v > 0).sum(1), F["cycle_positive_genes"]) for v in sets]
    labels = {
        "none": np.ones((len(d), 1), int),
        "depth": d[:, None],
        "combined": np.column_stack([d, q]),
        "separate": np.column_stack([d, r, s]),
        "unique": np.column_stack([d, j, k]),
    }
    return labels, np.column_stack([total, a, b])


def balance(group):
    data = []
    for name in SAMPLES:
        x, _, g = matrix(name)
        cells = load_cells(name)
        use = cells.region & (cells.depth >= 50)
        if group != "bulk":
            use &= cells.group == group
        x = x[use.to_numpy()]
        labels, values = features(x, g)
        data.append((x, labels, values))
    stats = {}
    contrasts = {}
    for key in data[0][1]:
        w, overlap, strata = weights(data[0][1][key], data[1][1][key], F["min_stratum"])
        obs = []
        scaled = []
        for weight, (x, _, v) in zip(w, data, strict=True):
            obs.append(
                {
                    "n": x.shape[0],
                    "included": int((weight > 0).sum()),
                    "ess": float(1 / np.sum(weight**2)),
                    "depth": float(weight @ v[:, 0]),
                    "division": float(weight @ v[:, 1]),
                    "synthesis": float(weight @ v[:, 2]),
                }
            )
            scaled.append(x.T @ (1e4 * weight / v[:, 0]))
            require(np.isclose(scaled[-1].sum(), 1e4), "Normalization")
        stats[key] = {"common": overlap, "strata": strata, "s": obs[0], "r": obs[1]}
        contrasts[key] = np.stack(scaled)
    return stats, contrasts, g


def markers(group, genes):
    c = read(group + "_catalog").fillna("").set_index("id")
    table = read("reference").set_index("gene").reindex(genes.gene)
    supported = set(genes.gene[genes.supported])
    targeted = set(genes.gene[genes.targeted])
    p = readj(PARENT)["modules"]
    masked = set((p["division"] + " " + p["synthesis"]).split())
    full_cycle = set(c.loc["R-MMU-1640170", "panel_genes"].split())
    sets = {}
    for key, id_ in [
        ("mitosis", "2555396"),
        ("repair", "5693538"),
        ("IFN", "909733"),
        ("hypoxia", "1234174"),
        ("glycolysis", "70171"),
        ("collagen", "1442490"),
    ]:
        members = set(c.loc["R-MMU-" + id_, "genes"].split())
        sets[key] = members - masked
    sets["repair_noncycle"] = sets["repair"] - full_cycle
    sets["repair_overlap"] = sets["repair"] & full_cycle
    sets["cell_cycle"] = full_cycle & supported - masked
    for cls in ["induced", "repressed"]:
        both = (table["both"] == True).to_numpy()
        available = set(table.index[table["class"] == cls]) & supported - masked
        sets[cls] = available
        sets[cls + "_both"] = available & set(table.index[both])
        sets[cls + "_novel"] = available - targeted
        sets[cls + "_strict"] = sets[cls + "_both"] - full_cycle - targeted
    return sets


def checks(group):
    _, g, data, _, _ = get_data(group)
    stats, balanced, symbols = balance(group)
    genes = read(group + "_genes")
    require(np.array_equal(g, genes.gene) and np.array_equal(g, symbols), "Symbol order")
    rows = []
    z = genes.main_log2.to_numpy()
    grids, _ = reductions(data)
    for key, names in markers(group, genes).items():
        if len(names) < 5:
            continue
        ix = g.get_indexer(sorted(names))
        require(min(ix) >= 0, "Unknown marker")
        row = {
            "stratum": group,
            "set": key,
            "n": len(ix),
            "up": int((z[ix] > 0).sum()),
            "down": int((z[ix] < 0).sum()),
            "genes": " ".join(sorted(names)),
            "s_per10k": float(genes.s_per10k.iloc[ix].sum()),
            "r_per10k": float(genes.r_per10k.iloc[ix].sum()),
        }
        for k in [s for s in genes.columns if s.endswith("_log2")]:
            row[k] = np.median(genes[k].to_numpy()[ix])
        for k, values in balanced.items():
            row[k + "_weighted"] = np.median(contrast(*values[:, ix]))
            row[k + "_s"] = values[0, ix].sum()
            row[k + "_r"] = values[1, ix].sum()
        for width, shifts in grids.items():
            vals = np.median(shifts[:, ix], axis=1)
            row[f"lo_{width}"] = vals.min()
            row[f"hi_{width}"] = vals.max()
        rows.append(row)
    ledger = pd.DataFrame(
        {
            "gene": g,
            **{
                k + "_" + side: arr[i, :]
                for k, arr in balanced.items()
                for i, side in enumerate(["s", "r"])
            },
        }
    )
    return pd.DataFrame(rows), stats, ledger


def run(i):
    directories()
    group = [*P["strata"], "difference"][i]
    sources = inputs(group)
    chrom = chromosome_table(group, i)
    paths = [CACHE_DIR / (group + "_chrom.tsv")]
    tsv(chrom, paths[0])
    print(
        chrom[chrom.scale == "chromosome"]
        .sort_values("median")
        .iloc[[0, 1, -2, -1]]
        .round(3)
        .to_string(index=False)
    )
    stats = {}
    if group != "difference":
        frame, stats, rates = checks(group)
        paths.extend([CACHE_DIR / (group + "_" + k + ".tsv") for k in ["checks", "rates"]])
        tsv(frame, paths[1])
        tsv(rates, paths[2])
        print(
            frame[
                [
                    "set",
                    "n",
                    "up",
                    "down",
                    "main_log2",
                    "none_weighted",
                    "depth_weighted",
                    "combined_weighted",
                    "separate_weighted",
                    "unique_weighted",
                    "lo_1200",
                    "hi_1200",
                ]
            ]
            .round(3)
            .to_string(index=False)
        )
        print(stats["separate"])
    writej(
        CACHE_DIR / f"{group}_followup.json",
        {
            "inputs": relative(sources),
            "files": relative(paths),
            "stratum": group,
            "balance": stats,
            "job": os.getenv("SLURM_JOB_ID", "cpu"),
        },
    )


if __name__ == "__main__":
    run(task())
