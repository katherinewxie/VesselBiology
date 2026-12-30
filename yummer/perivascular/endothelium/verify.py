"""Reconstruct the regional ledger, replay primary arithmetic and verify all dependencies."""

import os

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv, writej

from ...core import OUT, ROOT, SAMPLES
from .common import DEST, DIAG, HERE, MARKERS, STATE, WORKDIR, P, exclude, signed
from .origin import FEATURES
from .reference import F
from .tables import load

SAMPLE_KEYS = ["S", "R"]
FOCUS = list(P["programs"]) + [
    "Cxcl9",
    "Cxcl10",
    "Cxcr4",
    "Apln",
    "Angpt2",
    "Aplnr",
    "Pgf",
    "Mki67",
    "Vcam1",
    "Icam1",
    "Sele",
    "Selp",
    "Ackr1",
    "Cd274",
    "Pdgfb",
    "IFN_receptors",
    "old_sprouting",
    "identity",
    "held",
    "Ptprc",
    "Vegfa",
    "Dll4",
    "Sox18",
    "Gja4",
]


def read(path):
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def metadata():
    stages = SAMPLES + [n + "_native" for n in SAMPLES] + ["tables"]
    for prefix, n in [("robust", 4), ("ref", 3), ("challenge", 4), ("origin", 2), ("ring", 4)]:
        stages.extend(prefix + str(i) for i in range(n))
    ledger = {}
    jobs = {}
    for key in stages:
        path = WORKDIR / f"{key}.json"
        info = readj(path)
        jobs[key] = info["job"]
        for name, h in {**info["inputs"], **info["files"], **signed([path])}.items():
            require(ledger.get(name, h) == h, f"Changed between stages {name}")
            ledger[name] = h
    for name, h in ledger.items():
        require(sha(ROOT / name) == h, f"Stale source {name}")
    raw = {}
    for i, sample in enumerate(SAMPLES):
        native = readj(WORKDIR / f"{sample}_native.json")
        require(
            native["raw"]["transcripts.parquet"] == readj(WORKDIR / f"origin{i}.json")["raw"],
            "Molecular source",
        )
        raw[sample] = native["raw"]
    files = [HERE / k for k in ["plan.json", "followup.json", "local_plan.json"]] + sorted(
        HERE.glob("*.py")
    )
    files.extend(
        ROOT / "yummer" / k
        for k in [
            "core.py",
            "plan.json",
            "alternative.py",
            "molecules.py",
            "native.py",
            "tumor/matrices.py",
            "response/base.py",
            "response/plan.json",
            "response/cells.py",
        ]
    )
    for path in [
        OUT / "verification.json",
        OUT / "tumor/verification.json",
        OUT / "response/verification.json",
    ]:
        require(readj(path)["status"] == "verified", "Previous analysis verification")
        files.append(path)
    inputs = signed(files)
    generated = {}
    cache = {}
    for key, h in ledger.items():
        if key in inputs:
            require(inputs[key] == h, "Code changed")
        elif (ROOT / key).is_relative_to(DEST):
            generated[key] = h
        else:
            cache[key] = h
    return jobs, inputs, generated, cache, raw


def fold(a, b):
    a, b = np.broadcast_arrays(a, b)
    r = np.full(a.shape, np.nan)
    k = b > 0
    r[k] = a[k] / b[k]
    return r


def close(a, b, msg):
    require(np.allclose(a, b, rtol=1e-9, atol=1e-10, equal_nan=True), msg)


def independent(x, g, sets):
    return np.column_stack([x[:, g.get_indexer(v)].sum(1) for v in sets.values()])


def check_state(data, g, table, sets):
    view = table.set_index(["subset", "marker"])
    require(view.index.is_unique, "Duplicate state row")
    for d, side in zip(data, ["s", "r"], strict=True):
        m = d["m"]
        z = independent(d["x"], g, sets)
        native = {k: (independent(a, g, sets), a.sum(1)) for k, a in d["native"].items()}
        levels = view.index.get_level_values(0).unique()
        for tag in levels:
            if "is_" + tag in m:
                use = m["is_" + tag].to_numpy()
                y = z[use]
                n = m.depth.to_numpy()[use]
            else:
                y, n = native[tag.removeprefix("clean_")]
                if tag.startswith("clean_"):
                    use = m.loc[m.is_base, "is_clean"].to_numpy()
                    y, n = y[use], n[use]
            r = view.loc[tag].loc[list(sets)]
            close(r[side + "_n"], y.sum(0), "Per-marker count")
            close(r[side + "_library"], n.sum(), "Per-marker library")
            close(r[side + "_positive"], np.count_nonzero(y, axis=0), "Detection counts")
            close(r[side + "_percell"], y.mean(0), "Cell means")
            close(r[side + "_pct"], 100 * (y > 0).mean(0), "Detection fraction")
            close(r[side + "_per10k"], 1e4 * y.sum(0) / n.sum(), "Pooled RNA fraction")
            close(
                r[side + "_equal"], 1e4 * np.nanmean(fold(y, n[:, None]), axis=0), "Equal cell fraction"
            )
    close(table.rr, fold(table.r_per10k, table.s_per10k), "State ratio")
    return len(table)


def check_screen(data, g, screen):
    require(len(screen) == 5006 and set(screen.gene) == set(g), "Complete gene screen")
    f = screen.set_index("gene").loc[g]
    common = np.ones(len(g), bool)
    for k in ["base", "disjoint", "multi", "clean", "nuclear", "interior"]:
        rates = []
        for d, side in zip(data, ["s", "r"], strict=True):
            if k in d["native"]:
                x = d["native"][k]
            else:
                x = d["x"][d["m"]["is_" + k].to_numpy()]
            n = x.sum(0, dtype=np.int64)
            positive = (x > 0).sum(0)
            close(f[f"{k}_{side}_n"], n, "Gene totals")
            close(f[f"{k}_{side}_positive"], positive, "Gene positive cells")
            if k in ["base", "disjoint"]:
                common &= (positive >= 10) & (n >= 20)
            rates.append(1e4 * n / n.sum())
        close(f[k + "_rr"], fold(rates[1], rates[0]), "Gene fold")
    no = g.isin(exclude() | set().union(*DIAG.values()))
    require(np.array_equal(common, f.support) and np.array_equal(no, f.excluded), "Screen support")
    shared = f[common & ~no]
    a, b = np.log2(shared.base_rr), np.log2(shared.disjoint_rr)
    score = (np.sign(a) * np.minimum(abs(a), abs(b))).where(np.sign(a) == np.sign(b)).replace(0, np.nan)
    close(shared.score, score, "Score disagreement")
    require(f.loc[~common | no, "rank"].isna().all(), "Ineligible gene ranked")
    close(shared["rank"], score.abs().rank(ascending=False, method="first"), "Rank disagreement")
    return {"supported_nonmarker": len(shared), "ranked": int(score.count())}


def check_spatial(data, g, block):
    focus = block[block.subset == "base"]
    for side, d in zip(["s", "r"], data, strict=True):
        b = d["m"].is_base.to_numpy()
        xy = d["m"].loc[b, ["x_um", "y_um"]].to_numpy()
        y = d["x"][b]
        freqs = pd.DataFrame(independent(y, g, FEATURES), columns=list(FEATURES))
        freqs["den"] = y.sum(1)
        totals = freqs.sum()
        for w in P["widths_um"]:
            current = focus[focus.width == w].set_index("marker").loc[list(FEATURES)]
            series = []
            for x_shift in [0, w // 2]:
                for y_shift in [0, w // 2]:
                    ix = np.floor_divide(xy + [x_shift, y_shift], w)
                    agg = freqs.groupby([ix[:, 0], ix[:, 1]]).sum()
                    if x_shift + y_shift == 0:
                        close(current[side + "_blocks"], len(agg), "Occupied squares")
                        close(
                            current[side + "_detected_blocks"],
                            (agg[list(FEATURES)] > 0).sum(),
                            "Detection geography",
                        )
                    reduced = totals - agg
                    series.append(reduced[list(FEATURES)].div(reduced.den, axis=0) * 1e4)
            all_rows = pd.concat(series)
            close(current[side + "_lo"], all_rows.min(0), "Lower deletion bound")
            close(current[side + "_hi"], all_rows.max(0), "Upper deletion bound")
    close(block.delete_lo, fold(block.r_lo, block.s_hi), "Paired lower")
    close(block.delete_hi, fold(block.r_hi, block.s_lo), "Paired upper")
    require(
        ((block.valid >= 0) & (block.valid <= P["draws"])).all()
        and not (block.boot_lo > block.boot_hi).any(),
        "Bootstrap ordering",
    )


def balance_replay(data, g, table):
    original = []
    for d in data:
        b = d["m"].is_base.to_numpy()
        m = d["m"].loc[b]
        x = d["x"][b]
        bg = x[:, ~g.isin(STATE)].sum(1)
        close(m.background, bg, "Matching background includes outcomes")
        ix = pd.DataFrame(
            {
                "depth": np.searchsorted(P["depth_cuts"], bg, side="right"),
                "area": np.searchsorted(P["area_cuts"], m.area_um2, side="right"),
                "edge": np.searchsorted(P["edge_cuts"], m.edge, side="right"),
                "multi": (m["size"].to_numpy() >= 2).astype(int),
            }
        )
        y = pd.DataFrame(independent(x, g, FEATURES), columns=list(FEATURES))
        y["library"] = x.sum(1)
        y["sites"] = 1
        original.append(pd.concat([ix, y], axis=1))
    for key, n in [("depth", 1), ("area", 2), ("joint", 4)]:
        keys = ["depth", "area", "edge", "multi"][:n]
        a, b = [d.groupby(keys)[list(FEATURES) + ["library", "sites"]].sum() for d in original]
        shared = pd.concat([a.sites, b.sites], axis=1, join="inner").min(1)
        h = shared[shared >= P["min_joint"]]
        current = (
            table[(table["mode"] == key) & table.subset.eq("base")]
            .set_index("marker")
            .loc[list(FEATURES)]
        )
        close(current.common, h.sum(), "Common support")
        for j, tab in zip(["s", "r"], [a, b], strict=True):
            weighted = tab.loc[h.index].div(tab.sites.loc[h.index], axis=0).mul(h, axis=0)
            close(
                current[j + "_per10k"],
                1e4 * weighted[list(FEATURES)].sum(0) / weighted.library.sum(),
                "Weighted rate",
            )
            close(
                current[j + "_percell"], weighted[list(FEATURES)].sum(0) / h.sum(), "Weighted cell count"
            )


def molecular_checks(owner, prev, states, co):
    require(
        not (prev.fixed_pct > prev.detected_pct + 1e-9).any(), "Subsampling produces extra detections"
    )
    require(
        (co.both <= co[["a", "b"]].min(1)).all() and (co.fixed_joint_pct >= -1e-9).all(),
        "Co-detection support",
    )
    for sample, side in zip(SAMPLE_KEYS, ["s", "r"], strict=True):
        p = states[states.subset == "base"].set_index("marker")
        t = owner[owner["sample"] == sample]
        for level, df in t.groupby("mode"):
            z = df[df.family == "partition"]
            close(
                z.groupby("marker").n.sum(), z.groupby("marker").region.first(), "Transcript ownership"
            )
            for cohort, w in df[df.family == "distance"].groupby("group"):
                observed = w[w.band.isin(["le10", "10_30", "30_100", "gt100"])].groupby("marker").n.sum()
                close(
                    observed, w[w.band == "all"].set_index("marker").sort_index().n, "Spatial partition"
                )
            if level == "Q20":
                blood = z[z.group == "blood"].set_index("marker")
                close(p.loc[blood.index, side + "_n"], blood.n, "Native blood molecules")
                close(p.loc[blood.index, side + "_region"], blood.region, "Native regional molecules")
                close(p.loc[blood.index, side + "_share_pct"], blood.share_pct, "Blood share")


def merged():
    items = {}
    for key, files in {
        "spatial": [f"spatial_{w}" for w in P["widths_um"]],
        "within": ["within_S", "within_R"],
        "within_support": ["support_S", "support_R"],
        "rings": [f"ring_{i}" for i in range(4)],
        **{k: [f"{k}_{i}" for i in range(2)] for k in ["ownership", "prevalence", "coexpression"]},
    }.items():
        df = pd.concat([read(WORKDIR / (k + ".tsv")) for k in files], ignore_index=True)
        tsv(df, DEST / (key + ".tsv"))
        items[key] = df
    return items


def row(r, keys=None):
    fields = r if keys is None else r[keys.split()]
    return {k: v if not pd.isna(v) else None for k, v in fields.items()}


def summarize(data, states, local, matching, block, prev, leader, screen):
    meta = {}
    for name, side, d in zip(SAMPLES, SAMPLE_KEYS, data, strict=True):
        m = d["m"]
        q = m.is_base
        native = readj(WORKDIR / f"{name}_native.json")
        meta[side] = {
            "sample": name,
            "gates": readj(WORKDIR / f"{name}.json")["cells"],
            "raw": native["counts"],
            "owned_center": native["owned_center"],
            "area_error_um2": native["area_error_um2"],
            "median_area": m.loc[q, "area_um2"].median(),
            "median_depth": m.loc[q, "depth"].median(),
            "profiles_250": row(
                prev[(prev["sample"] == side) & (prev.subset == "base")].iloc[0],
                "total supported profiles members draw",
            ),
        }
    markers = {}
    for k in dict.fromkeys(FOCUS + list(leader)):
        r = states[states.marker == k].set_index("subset")
        h = block[(block.marker == k) & block.subset.eq("base")]
        near = local[(local.marker == k) & local.subset.eq("base")].iloc[0]
        p = prev[(prev.marker == k) & prev.subset.eq("base")]
        m = matching[(matching.marker == k) & matching.subset.eq("base")]
        markers[k] = {
            "base": row(r.loc["base"]),
            "rr_checks": row(r.rr),
            "spatial": {
                str(v["width"]): row(
                    v,
                    "s_blocks r_blocks s_detected_blocks r_detected_blocks valid boot_lo boot_hi delete_lo delete_hi delete_defined",
                )
                for _, v in h.iterrows()
            },
            "local": row(near, "s_local_fold r_local_fold s_local r_local local_rr relative_rr"),
            "matched": {v["mode"]: v["rr"] if np.isfinite(v["rr"]) else None for _, v in m.iterrows()},
            "fixed": {
                v["sample"]: row(v, "fixed_pct profile_per10k profile_pct") for _, v in p.iterrows()
            },
        }
    return {
        "study": P["study"],
        "unit": P["scope"],
        "samples": meta,
        "screen": screen,
        "markers": markers,
        "references": [readj(WORKDIR / f"ref{i}.json")["summary"] for i in range(3)],
    }


def combine():
    jobs, inputs, files, cache, raw = metadata()
    data, g, _ = load()
    combined = merged()
    out = {
        k: read(DEST / (k + ".tsv"))
        for k in [
            "states",
            "spatial",
            "matching",
            "local",
            "screen",
            "leads",
            "leads_spatial",
            "leads_local",
            "conditional",
        ]
    }
    lead = {k: [k] for k in F["leads"].split() if k not in MARKERS}
    n = check_state(data, g, out["states"], MARKERS) + check_state(data, g, out["leads"], lead)
    q = check_screen(data, g, out["screen"])
    check_spatial(data, g, out["spatial"])
    balance_replay(data, g, out["matching"])
    molecular_checks(
        combined["ownership"], combined["prevalence"], out["states"], combined["coexpression"]
    )
    for t in [out["local"], out["matching"], out["conditional"], combined["rings"]]:
        close(t.rr, fold(t.r_per10k, t.s_per10k), "Contrast arithmetic")
    within = combined["within"]
    close(within.rr, fold(within.positive_per10k, within.negative_per10k), "Within-section contrast")
    lookup = out["conditional"].query("condition=='near_IFN'").set_index(["subset", "marker"])
    near = combined["rings"].query("scope=='local' and rule=='match'").set_index(["subset", "marker"])
    close(near.rr, lookup.loc[near.index, "rr"], "Spatial context")
    summary = summarize(
        data,
        pd.concat([out["states"], out["leads"]]),
        pd.concat([out["local"], out["leads_local"]]),
        out["matching"],
        pd.concat([out["spatial"], out["leads_spatial"]]),
        combined["prevalence"],
        lead,
        q,
    )
    save = DEST / "summary.json"
    writej(save, summary)
    files.update(signed([save] + [DEST / (k + ".tsv") for k in combined]))
    require(
        set(files)
        == {str(f.relative_to(ROOT)) for f in DEST.glob("*.tsv")} | {str(save.relative_to(ROOT))},
        "Unaccounted result",
    )
    proof = {
        "status": "verified",
        "study": P["study"],
        "job": os.environ["SLURM_JOB_ID"],
        "jobs": jobs,
        "inputs": inputs,
        "files": files,
        "cache": cache,
        "native": raw,
        "sources": F["sources"],
        "checks": {
            "state_rows": n,
            "all_genes": len(g),
            "deletion_markers": len(FEATURES),
            "matching_markers": len(FEATURES),
            "within_rows": len(within),
            "spatial_rows": len(out["spatial"]),
            "ownership_rows": len(combined["ownership"]),
        },
    }
    writej(DEST / "verification.json", proof)
    print("Verified", proof["checks"], len(files), "outputs")
    for key in ["CXCL", "IFN", "division", "sprout", "Aplnr", "Apln", "Angpt2", "Cd274"]:
        print(key, summary["markers"][key]["base"]["rr"], summary["markers"][key]["matched"])


if __name__ == "__main__":
    combine()
