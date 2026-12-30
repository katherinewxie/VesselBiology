"""Reconcile independent panel ledgers and signed screens, then release aggregate summaries."""

import os
import statistics
from collections import defaultdict

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv, writej

from ...core import ROOT, SAMPLES
from .common import (
    BASE,
    CACHE_DIR,
    DEST,
    HERE,
    PARENT,
    SOURCE,
    TUMOR,
    P,
    check_upstream,
    directories,
    exclusions,
    relative,
)
from .context import read
from .locus_controls import origin_diagnostic, panel_controls, parent
from .references import F

# Include mixed-direction and weaker families as well as the automatic shortlist.
FOCUS = {
    "R-MMU-" + k
    for k in [
        "2555396",
        "69481",
        "5693538",
        "909733",
        "1234174",
        "70171",
        "1442490",
        "70268",
        "74752",
        "202433",
        "73893",
        "1234176",
        "69473",
        "2500257",
    ]
}


def verify_sources():
    check_upstream()
    records = [CACHE_DIR / (s + ".json") for s in SAMPLES]
    records.extend(CACHE_DIR / (s + "_screen.json") for s in P["strata"])
    records.extend(CACHE_DIR / (s + "_followup.json") for s in [*P["strata"], "difference"])
    records.append(CACHE_DIR / "followup_sources.json")
    locked = {str(SOURCE.relative_to(ROOT)): P["source_sha256"]}
    for path in records:
        info = readj(path)
        for k, v in {**info["inputs"], **info.get("files", {})}.items():
            require(k not in locked or locked[k] == v, "Conflicting snapshots")
            locked[k] = v
    for k, v in locked.items():
        require(sha(ROOT / k) == v, f"Stale source {k}")
    return records


def check_genes(group, genes, sets, catalog, parents):
    """Replay all 5,006 columns from the parent's independent fine-grained expression ledger."""
    tag = "all" if group == "bulk" else group
    a, b = [d.loc[tag].loc[genes.gene] for d in parents]
    for letter, x in [("s", a), ("r", b)]:
        require(np.array_equal(genes[letter], x["count"]), "Matrix count mismatch")
        require(
            np.allclose(genes[letter + "_per10k"], x.rate, rtol=1e-10, atol=1e-10), "RNA normalization"
        )
    prior = P["prior_per10k"]
    log = np.log2((b.rate + prior) / (a.rate + prior))
    equal = np.log2((b.equal_cell + prior) / (a.equal_cell + prior))
    require(np.allclose(log, genes.main_log2) and np.allclose(equal, genes.equal_log2), "Gene changes")
    omit, targeted = exclusions()
    members = {}
    panel = catalog["panel"]
    symbols = set(genes.gene)
    support = set(genes.gene[genes.s + genes.r >= P["min_pooled"]]) - omit
    mapped = set()
    reported = sets.set_index("id")
    require(len(reported) == len(catalog["sets"]) and reported.index.is_unique, "Incomplete catalog")
    for key, rec in catalog["sets"].items():
        actual = {panel[x] for x in rec["ids"] if x in panel}
        mapped |= actual
        full = len(set(rec["ids"]))
        n = actual & support
        row = reported.loc[key]
        yes = P["min_members"] <= len(n) <= P["max_members"] and len(n) >= full * P["min_coverage"]
        require(
            row.n_mouse == full
            and row.n_panel == len(actual)
            and row.n_member == len(n)
            and row.name == key
            and row["name"] == rec["name"]
            and bool(row.eligible) == yes
            and set(row.genes.split()) == n,
            "Catalog support mismatch",
        )
        if yes:
            members[key] = n
    require(
        symbols == set(panel.values())
        and set(genes.gene[genes.eligible]) == mapped & support
        and set(genes.gene[genes.targeted]) == targeted & symbols
        and set(genes.gene[genes.omitted]) == omit & symbols,
        "Gene exclusion mismatch",
    )
    return members


def audit_rank(genes, pathways, members):
    """Reconstruct centered percentiles in pandas, and compare the analytic finite-bin variance."""
    g = genes.set_index("gene")
    mean = (g.s_per10k + g.r_per10k) / 2
    use = mean[g.eligible].sort_values(kind="stable").index
    stats = {}
    for i, subset in enumerate(np.array_split(use.to_numpy(), P["bins"])):
        selected = g.loc[subset]
        r = selected.main_log2.rank(method="average")
        centered = ((r - 0.5) / len(r) - 0.5) * 100
        require(
            (selected.bin == i).all() and np.allclose(centered, selected["rank"], atol=1e-10),
            "Rank calibration",
        )
        stats[i] = (len(r), centered.var(ddof=1))
    require(set(pathways.id) == set(members) and len(pathways) == len(members), "Missing pathway")
    require(
        pathways.rank_order.tolist() == list(range(1, len(pathways) + 1))
        and pathways.standardized.abs().is_monotonic_decreasing,
        "Ranking changed",
    )
    require(
        (
            (pathways.matched_exceed >= 0)
            & (pathways.matched_exceed <= pathways.screen_exceed)
            & (pathways.screen_exceed <= P["permutations"])
        ).all(),
        "Reference range",
    )
    score_columns = [k for k in g if k.endswith("_log2")]
    for record in pathways.itertuples():
        names = sorted(members[record.id])
        hit = g.loc[names]
        change = hit.main_log2.to_numpy()
        drop = [statistics.median(np.delete(change, i)) for i in range(len(change))]
        expected = [float(hit[k].median()) for k in score_columns]
        require(
            np.allclose(expected, [getattr(record, k) for k in score_columns])
            and np.allclose([record.leave_gene_lo, record.leave_gene_hi], [min(drop), max(drop)]),
            "Median inconsistency",
        )
        require(
            np.allclose([record.s_per10k, record.r_per10k], [hit.s_per10k.sum(), hit.r_per10k.sum()])
            and (record.up, record.down) == (sum(change > 0), sum(change < 0)),
            "Rate mismatch",
        )
        variance = 0
        for i, k in hit.bin.value_counts().items():
            n, s2 = stats[i]
            variance += k * (1 - k / n) * s2
        z = hit["rank"].sum() / np.sqrt(variance)
        require(
            np.allclose([record.standardized, record.rank_shift], [z, hit["rank"].mean()]), "SD check"
        )
        direction = np.sign(z)
        check = record.up if direction > 0 else record.down
        require(
            check == record.aligned
            and record.n_member == len(change)
            and set(record.genes.split()) == set(names),
            "Directional coverage",
        )
        rest = hit[~hit.targeted]
        require(
            len(rest) == record.other_n
            and (len(rest) < 5 or np.isclose(rest.main_log2.median(), record.other_log2)),
            "Targeted exclusions",
        )
        if record.selected:
            require(
                direction * record.main_log2 > 0 and check * 3 >= 2 * len(names) and record.stable,
                "Invalid shortlist",
            )
    for s in [1, -1]:
        shortlist = []
        for entry in pathways.itertuples():
            if np.sign(entry.standardized) != s or not entry.stable:
                continue
            names = members[entry.id]
            if all(
                len(names & members[prev]) < min(len(names), len(members[prev])) / 2
                for prev in shortlist
            ):
                shortlist.append(entry.id)
                if len(shortlist) == 3:
                    break
        require(
            shortlist
            == pathways.loc[pathways.selected & (pathways.standardized * s > 0), "id"].tolist(),
            "Wrong shortlist overlap filter",
        )


def audit_omissions(group, rows, genes):
    """Replay focused block deletions by within-grid keys, using a separate pandas aggregation."""
    cols = sorted({g for r in rows for g in r["genes"].split()})
    ind = genes.set_index("gene").index.get_indexer(cols)
    require(min(ind) >= 0, "Missing gene for deletion")
    prior = P["prior_per10k"]
    full = [genes.loc[ind, letter + "_per10k"].to_numpy() for letter in ["s", "r"]]
    ranges = defaultdict(list)
    for side, name in enumerate(SAMPLES):
        with np.load(CACHE_DIR / (name + ".npz"), allow_pickle=False) as f:
            xy = f[group + "_tile"]
            a = f[group + "_counts"]
        counts = pd.DataFrame(a[:, ind], columns=cols)
        counts["all"] = a.sum(1)
        total = counts.sum(0)
        for width in P["block_um"]:
            for x, y in P["origin_fractions"]:
                xbin = (xy[:, 0] - int(width * x)) // width
                ybin = (xy[:, 1] - int(width * y)) // width
                kept = total - counts.groupby([xbin, ybin]).sum()
                vals = kept[cols].div(kept["all"], axis=0) * 1e4
                if side == 1:
                    change = np.log2((vals + prior) / (full[0] + prior))
                else:
                    change = np.log2((full[1] + prior) / (vals + prior))
                ranges[width].append(change)
    for w, frames in ranges.items():
        all_change = pd.concat(frames, ignore_index=True)
        for r in rows:
            m = all_change[r["genes"].split()].median(1)
            require(
                np.allclose([m.min(), m.max()], [r[f"lo_{w}"], r[f"hi_{w}"]]), f"Block omission at {w}"
            )
    return {str(k): sum(len(d) for d in v) for k, v in ranges.items()}


def validate_balance(group, checks, stats):
    """Every matched-rate median from the signed, full panel ledger. Check public marker labels."""
    ref = read("reference").set_index("gene")
    rates = read(group + "_rates").set_index("gene")
    p = readj(PARENT)["modules"]
    mask = set((p["division"] + " " + p["synthesis"]).split())
    for row in checks.itertuples():
        names = row.genes.split()
        require(len(names) == row.n and not set(names) & mask, "Cycle leakage")
        if row.set.startswith(("induced", "repressed")):
            z = ref.loc[names]
            require((z["class"] == row.set.split("_")[0]).all(), "Public marker mismatch")
            if row.set.endswith(("both", "strict")):
                require(z.both.all(), "Inconsistent external sign")
        for key, info in stats.items():
            x = rates.loc[names, key + "_s"]
            y = rates.loc[names, key + "_r"]
            val = statistics.median(np.log2((y + 0.05) / (x + 0.05)))
            require(
                np.allclose(
                    [val, x.sum(), y.sum()],
                    [getattr(row, key + "_" + tag) for tag in ["weighted", "s", "r"]],
                ),
                "Matched rate replay",
            )
            for side in ["s", "r"]:
                entry = info[side]
                require(
                    0 < info["common"] <= entry["included"] <= entry["n"]
                    and 0 < entry["ess"] <= entry["included"] + 1e-5,
                    "Invalid balance support",
                )


def clean(row):
    return {k: (v if pd.notna(v) else None) for k, v in row.items() if k not in {"genes", "panel_genes"}}


def verify():
    directories()
    records = verify_sources()
    parents = [parent(k) for k in SAMPLES]
    catalog = readj(CACHE_DIR / "catalog.json")
    tables = defaultdict(list)
    summary = {
        "id": P["id"],
        "order": SAMPLES,
        "source": {
            k: catalog[k]
            for k in [
                "source",
                "source_sha256",
                "n_mapped",
                "n_mouse",
                "n_pathways",
                "n_panel",
                "release",
                "retrieved_utc",
                "evidence",
            ]
        },
        "n_permutations": P["permutations"],
        "public": readj(CACHE_DIR / "followup_sources.json")["public"],
        "strata": {},
        "chromosomes": {},
        "loci_mapped": len(read("loci")),
    }
    audits = {}
    for group in P["strata"]:
        print("Reconciling", group, flush=True)
        screen = readj(CACHE_DIR / f"{group}_screen.json")
        follow = readj(CACHE_DIR / f"{group}_followup.json")
        genes = read(group + "_genes")
        sets = read(group + "_catalog").fillna("")
        pathways = read(group + "_pathways")
        checks = read(group + "_checks")
        pools = screen["pools"]
        members = check_genes(group, genes, sets, catalog, parents)
        audit_rank(genes, pathways, members)
        validate_balance(group, checks, follow["balance"])
        focus = pathways[pathways.id.isin(FOCUS) | pathways.selected]
        n_omit = audit_omissions(group, focus.to_dict("records") + checks.to_dict("records"), genes)
        audits[group] = {
            "all_rows": len(pathways),
            "focused_rows": len(focus) + len(checks),
            "block_deletions": n_omit,
        }
        marker_map = {r["id"]: r["genes"].split() for r in focus.to_dict("records")}
        marker_map.update({r["set"]: r["genes"].split() for r in checks.to_dict("records")})
        centered = origin_diagnostic(genes, marker_map)
        centered.insert(0, "stratum", group)
        tables["locus_sensitivity"].append(centered)
        for table, df in [("genes", genes), ("coverage", sets), ("all", pathways), ("followup", checks)]:
            tables[table].append(df)
        tables["matched_rates"].append(read(group + "_rates").assign(stratum=group))
        require(screen["n_sets"] == len(members), "Set count mismatch")
        summary["strata"][group] = {
            **{
                k: screen[k]
                for k in [
                    "n_sets",
                    "n_eligible_genes",
                    "n_supported_genes",
                    "n_omitted",
                    "stable",
                    "selected",
                ]
            },
            "samples": {sample: pools[sample]["domains"]["main"] for sample in SAMPLES},
            "focus": {row["id"]: clean(row) for row in focus.to_dict("records")},
            "checks": {row["set"]: clean(row) for row in checks.to_dict("records")},
            "balance": follow["balance"],
            "centered": {r["set"]: r["centered"] for r in centered.to_dict("records")},
            "omissions": n_omit,
        }
    for group in [*P["strata"], "difference"]:
        ch = read(group + "_chrom")
        tables["loci"].append(ch)
        item = ch[ch.scale == "chromosome"]
        summary["chromosomes"][group] = {
            r["region"]: clean(r)
            for r in item.to_dict("records")
            if r["region"] in ["chr8", "chr15", "chr18", "chr13", "chrX"]
        }
    host = panel_controls(parents)
    tables["controls"].append(host)
    summary["controls"] = [
        r
        for r in host.to_dict("records")
        if r["chromosome"] in ["chr8", "chr15", "chr18", "chr13", "chrX"]
    ]
    files = []
    for name, frames in tables.items():
        path = DEST / (name + ".tsv")
        tsv(pd.concat(frames, ignore_index=True), path)
        files.append(path)
    for name in ["reference", "loci"]:
        path = DEST / ("b16.tsv" if name == "reference" else "genome.tsv")
        tsv(read(name), path)
        files.append(path)
    writej(DEST / "summary.json", summary)
    files.append(DEST / "summary.json")
    inputs = [PARENT, TUMOR / "verification.json", TUMOR / "reference.json", TUMOR / "boundary.json"]
    for sample in SAMPLES:
        inputs.extend(
            [
                DEST.parent / sample / "genes.tsv",
                BASE / sample / "cells.parquet",
                BASE / sample / "cells.json",
            ]
        )
    code = sorted(HERE.glob("*.py")) + [HERE / "plan.json", HERE / "followup.json"]
    receipt = {
        "id": P["id"],
        "status": "verified",
        "job": os.getenv("SLURM_JOB_ID", "cpu"),
        "inputs": relative(inputs + code + records),
        "files": relative(files),
        "sources": {P["source"]: P["source_sha256"], **{v[0]: v[1] for v in F["sources"].values()}},
        "checks": audits,
        "order": SAMPLES,
    }
    writej(DEST / "verification.json", receipt)
    print("Verified", receipt["checks"], flush=True)


if __name__ == "__main__":
    verify()
