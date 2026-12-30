"""Post hoc spatial controls for the receptor, ligands and endothelial inflammatory response."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, readtsv, require, tsv, writej

from ...core import ROOT, check, task
from ...response.base import MODULES
from .common import DEST, HERE, MARKERS, PROGRAMS, STATE, WORKDIR, P, signed
from .reference import CONFIG, F
from .robust import spatial, weights
from .tables import design, divide, load, local_table, paired, states, transform

LEADS = {k: [k] for k in F["leads"].split()}
CHECKS = {
    k: MARKERS[k]
    for k in [
        "CXCL",
        "Cxcl9",
        "Cxcl10",
        "IFN",
        "processing",
        "adhesion",
        "Vcam1",
        "Icam1",
        "Selp",
        "Sele",
        "Ackr1",
        "sprout",
        "division",
        "Mki67",
        "Pdgfb",
        "arterial",
        "venous",
        "stability",
        "hypoxia",
        "Cd274",
        "old_sprouting",
        "Ptprc",
    ]
}
OUTCOMES = {**CHECKS, **LEADS}
TARGETS = STATE | set(LEADS) | set().union(*OUTCOMES.values())
WIDE = ["CXCL", "IFN", "division", "sprout", "Aplnr", "Apln", "Angpt2", "Pgf", "Cxcr4", "Cd274", "Vcam1"]
WITHIN = {
    "Aplnr": ["Aplnr"],
    "CXCL": PROGRAMS["CXCL"],
    "IFN": PROGRAMS["IFN"],
    "division": PROGRAMS["division"],
    "near_Ifng": [],
    "near_T": [],
}
MODES = {
    "depth": [],
    "division": PROGRAMS["division"],
    "Aplnr": ["Aplnr"],
    "IFN": PROGRAMS["IFN"],
    "near_IFN": [],
    "near_T_Ifng": [],
}


def ok_count(x, minimum=3, features=2):
    return (x.sum(1) >= minimum) & ((x > 0).sum(1) >= features)


def make_frame(d, g):
    m = d["m"]
    keep = m.is_base.to_numpy()
    x = d["x"][keep]
    m = m.loc[keep].reset_index(drop=True)
    feats = g.get_indexer(sorted(TARGETS))
    require(min(feats) >= 0, "Marker support")
    bg = m.depth.to_numpy() - x[:, feats].sum(1)
    labels = {}
    for k in ["Aplnr", "CXCL", "IFN", "division"]:
        v = x[:, g.get_indexer(WITHIN[k])]
        labels[k] = ok_count(v) if k in ("IFN", "division") else v.sum(1) > 0
    t = d["near"]
    require(min(g.get_indexer(["Ifng", *MODULES["T_core"]])) >= 0, "Neighbor variable")
    labels["near_Ifng"] = t[:, g.get_loc("Ifng")] > 0
    labels["near_T"] = ok_count(t[:, g.get_indexer(MODULES["T_core"])])
    yy = t[:, g.get_indexer(PROGRAMS["IFN"])].sum(1)
    near_n = t.sum(1)
    near_rate = divide(1e4 * yy, near_n)
    valid = (d["n"] >= 3) & (near_n > 0)
    a = x[:, g.get_indexer(PROGRAMS["IFN"])].sum(1)
    rate = 1e4 * a / m.depth.to_numpy()
    bins = {"depth": np.digitize(bg, P["depth_cuts"])[:, None]}
    encode = {
        "IFN": np.digitize(rate, F["ifn_rate_bins"]),
        "division": labels["division"],
        "Aplnr": labels["Aplnr"],
        "near_IFN": np.digitize(near_rate, F["near_rate_bins"]),
        "near_T_Ifng": np.column_stack([labels["near_T"], labels["near_Ifng"]]),
    }
    for key, vec in encode.items():
        bins[key] = np.column_stack([bins["depth"], vec])
    z = design(g, OUTCOMES)
    views = {}
    for key in ["base", "clean", "interior"]:
        raw = d["native"]["interior"] if key == "interior" else x
        n = raw.sum(1)
        subset = (n > 0) & (m.is_clean.to_numpy() if key == "clean" else True)
        views[key] = (transform(raw, z), n, subset)
    return {
        "labels": labels,
        "valid": valid,
        "m": m,
        "bins": bins,
        "views": views,
        "near_rate": near_rate,
        "rate": rate,
        "bg": bg,
    }


def observed(frame, mode, use, v):
    y, depth, _ = frame["views"][mode]
    yy, n = y[use], depth[use]
    w = v @ yy
    d = v @ n
    obs = {
        "n": int(use.sum()),
        "included": int((v > 0).sum()),
        "ess": 1 / (v @ v),
        "library": d,
        "background": v @ frame["bg"][use],
        "percell": w,
        "per10k": 1e4 * w / d,
        "pct": 100 * (v @ (yy > 0)),
        "own_IFN": v @ frame["rate"][use],
        "near_IFN": v @ frame["near_rate"][use],
        "Aplnr_pct": 100 * (v @ frame["labels"]["Aplnr"][use]),
        "division_pct": 100 * (v @ frame["labels"]["division"][use]),
    }
    return obs


def comparison(frames, masks, bins, minimum, mode, blocked, details):
    key = [f["bins"]["depth"][u] for f, u in zip(frames, masks, strict=True)]
    require(all(len(k) == len(b) for k, b in zip(key, bins, strict=True)), "Bin length")
    try:
        vectors, n, overlap = weights(*bins, minimum=minimum)
    except ValueError as e:
        if str(e) != "No shared bins":
            raise
        return pd.DataFrame()
    obs = [observed(f, mode, u, w) for f, u, w in zip(frames, masks, vectors, strict=True)]
    result = pd.DataFrame(
        {**details, "bins": n, "common": overlap, "marker": list(OUTCOMES), **paired(obs)}
    )
    omit = {k for k, v in OUTCOMES.items() if set(v) & set(blocked)}
    return result.loc[~result.marker.isin(omit)].copy()


def across(data, g):
    frames = [make_frame(d, g) for d in data]
    rows = []
    for mode in ["base", "clean", "interior"]:
        for key, blocked in MODES.items():
            use = [f["views"][mode][-1] & f["valid"] for f in frames]
            bins = [f["bins"][key][u] for f, u in zip(frames, use, strict=True)]
            rows.append(
                comparison(
                    frames, use, bins, P["min_joint"], mode, blocked, {"subset": mode, "condition": key}
                )
            )
    return pd.concat(rows, ignore_index=True)


def within(d, g, side):
    f = make_frame(d, g)
    xy = f["m"][["x_um", "y_um"]].to_numpy()
    rows = []
    counts = []
    for mode in ["base", "clean", "interior"]:
        pool = f["views"][mode][-1] & f["valid"]
        for key, blocked in WITHIN.items():
            high = f["labels"][key]
            use = [pool & ~high, pool & high]
            for width in [400, 200, 800]:
                code = np.column_stack([np.floor(xy / width).astype(int), f["bins"]["depth"]])
                bins = [code[u] for u in use]
                item = comparison(
                    [f, f],
                    use,
                    bins,
                    F["local_min"],
                    mode,
                    blocked,
                    {"sample": side, "subset": mode, "condition": key, "width": width},
                )
                rows.append(item)
                counts.append(
                    {
                        "sample": side,
                        "subset": mode,
                        "condition": key,
                        "width": width,
                        "negative": int(use[0].sum()),
                        "positive": int(use[1].sum()),
                        "common": int(item.common.iloc[0]) if len(item) else 0,
                    }
                )
    raw = pd.concat(rows, ignore_index=True)
    raw = raw.rename(
        columns={
            k: ("negative_" if k.startswith("s_") else "positive_") + k[2:]
            for k in raw.columns
            if k[:2] in ("s_", "r_")
        }
    )
    return raw, pd.DataFrame(counts)


def compare_external(screen):
    cohorts = {}
    files = []
    for name in ["retinal", "overlap"]:
        f = WORKDIR / f"{name}.tsv"
        files.append(f)
        df = readtsv(f)
        for cls in ["tip", "stalk"]:
            cohorts[(name, cls)] = set(df.loc[df["class"] == cls, "gene"])
    summary = []
    members = []
    for (name, cls), ref in cohorts.items():
        panel = screen[screen.gene.isin(ref)]
        use = panel[~panel.excluded & (panel.base_s_n >= 20) & (panel.base_r_n >= 20)]
        for detail in ["all", "disjoint"]:
            z = use if detail == "all" else use[~use.gene.isin(STATE | set(LEADS))]
            if not len(z):
                continue
            record = {
                "reference": name,
                "set": cls,
                "scope": detail,
                "n_reference": len(ref),
                "on_panel": len(panel),
                "n": len(z),
                "higher": int((z.base_rr > 1).sum()),
                "lower": int((z.base_rr < 1).sum()),
            }
            for k in ["base", "multi", "clean", "disjoint", "interior"]:
                rr = z[k + "_rr"]
                good = (rr > 0) & rr.notna()
                record[k + "_n"] = int(good.sum())
                record[k + "_log2"] = float(np.median(np.log2(rr[good]))) if good.any() else np.nan
            summary.append(record)
        for r in panel.itertuples():
            members.append(
                {
                    "reference": name,
                    "set": cls,
                    "gene": r.gene,
                    "support": r.gene in set(use.gene),
                    "prior": r.gene in (STATE | set(LEADS)),
                    "rr": r.base_rr,
                }
            )
    return pd.DataFrame(summary), pd.DataFrame(members), files


def reference(data, g):
    files = [DEST / "screen.tsv", WORKDIR / "tables.json"]
    for i in range(3):
        record = WORKDIR / f"ref{i}.json"
        files.append(record)
        r = readj(record)
        check(ROOT, r["inputs"])
        check(ROOT, r["files"])
    cohorts, details, sources = compare_external(readtsv(DEST / "screen.tsv"))
    files.extend(sources)
    tumor = pd.concat(
        [readtsv(WORKDIR / (key + ".tsv")) for key in ["GSM2994872", "GSM2994880"]], ignore_index=True
    )
    retina = readtsv(WORKDIR / "retinal.tsv")
    retina = retina[retina.gene.isin(g) & ((retina["class"] != "other") | retina.gene.isin(LEADS))]
    extra = {k: v for k, v in LEADS.items() if k not in MARKERS}
    extra_states = states(data, g, extra)
    extra_loc = local_table(data, g, extra)
    extra_blocks = pd.concat([spatial(data, g, w, extra) for w in P["widths_um"]], ignore_index=True)
    print(cohorts.round(3).to_string(index=False))
    return {
        "reference": cohorts,
        "reference_members": details,
        "retina": retina,
        "tumor_reference": tumor,
        "leads": extra_states,
        "leads_local": extra_loc,
        "leads_spatial": extra_blocks,
    }, files


def run(i):
    data, g, files = load()
    files.extend(
        [
            Path(__file__),
            CONFIG,
            HERE / "reference.py",
            HERE / "robust.py",
            HERE / "tables.py",
            HERE / "plan.json",
            ROOT / "yummer/response/plan.json",
        ]
    )
    paths = []
    if i == 0:
        frames, extra = reference(data, g)
        files.extend(extra)
    elif i < 3:
        side = ["S", "R"][i - 1]
        obs, counts = within(data[i - 1], g, side)
        print(
            obs[(obs["subset"] == "base") & (obs.width == 400) & obs.marker.isin(WIDE)]
            .pivot(index="condition", columns="marker", values="rr")
            .round(3)
            .to_string()
        )
        frames = {"within_" + side: obs, "support_" + side: counts}
    else:
        obs = across(data, g)
        print(
            obs[(obs["subset"] == "base") & obs.marker.isin(WIDE)]
            .pivot(index="condition", columns="marker", values="rr")
            .round(3)
            .to_string()
        )
        frames = {"conditional": obs}
    for name, frame in frames.items():
        target = (WORKDIR if i in (1, 2) else DEST) / (name + ".tsv")
        tsv(frame, target)
        paths.append(target)
    writej(
        WORKDIR / f"challenge{i}.json",
        {"files": signed(paths), "inputs": signed(files), "job": os.environ["SLURM_JOB_ID"]},
    )


if __name__ == "__main__":
    run(task())
