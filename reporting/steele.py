"""Human skin evidence, drawn only from the archived, coded Stage II outputs.

The V1 atlas review and the two wall studies have different inclusion rules.
Never join their rosters or use technical counts to produce patient estimates.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import math
from html import escape
from pathlib import Path

import numpy as np

if __package__:
    from .findings import finding, plot
    from .findings import table as _table
else:
    from findings import finding, plot
    from findings import table as _table

GENES = {
    "ADRA2B": "ADRA2B in mural cells",
    "CCL26": "CCL26 in mural cells",
    "SELE": "SELE in endothelium",
    "LEPR": "LEPR in F1 fibroblasts",
    "panel": "Six endothelial genes",
}
TESTS = {
    "radial_t_if": "T cells / (immune + fibroblasts)",
    "radial_immune_if": "Immune / (immune + fibroblasts)",
    "radial_t_immune": "T cells / immune cells",
    "radial_f3_f": "F3 / fibroblasts",
    "radial_ccl19_rna": "CCL19+ / RNA-defined fibroblasts",
    "radial_dc_immune": "Dendritic cells / immune cells",
    "radial_mac_immune": "Macrophages / immune cells",
    "radial_mast_immune": "Mast cells / immune cells",
    "type_t_if": "T cells / (immune + fibroblasts)",
    "type_immune_if": "Immune / (immune + fibroblasts)",
    "type_t_immune": "T cells / immune cells",
    "type_f3_f": "F3 / fibroblasts",
    "adhesion_t_if": "T cells / (immune + fibroblasts)",
    "adhesion_immune_if": "Immune / (immune + fibroblasts)",
    "focal_t_immune": "T-cell concentration",
    "focal_immune_if": "Immune-cell concentration",
    "ccl19_local": "T-cell neighbor, local match",
    "ccl19_same": "T-cell neighbor, same profile",
}
ARMS = {
    "radial": "Near vs far",
    "type": "VE3 vs VE4",
    "adhesion": "Adhesion RNA present vs absent",
    "focal": "Top fifth vs shuffled",
    "ccl19": "CCL19+ vs CCL19−",
}
REVIEW = "results/stage2_review/"
WALLS = "results/discovery/"
MORPH = "outputs/vessel_biology/"
ENSEMBLE = "outputs/vessel_ensembles/"
PREVIOUS = {
    MORPH: "runs/illustrated/vessel_page/report.json",
    ENSEMBLE: "runs/illustrated/ensembles_page/report.json",
}
FILES = (
    "configs/biology.yaml",
    "results/decision.json",
    "runs/biology/admissibility.json",
    "results/biology/direction1/decision.json",
    "results/biology/direction2/decision.json",
    "runs/stage2_review/v1/audit.json",
    "stage2_review/plan.json",
    "discovery/plan.json",
    "runs/phase2_design/v1/evidence.json",
    "results/phase2_design/diagnostic.json",
    *(
        REVIEW + name
        for name in (
            "evidence.json",
            "transfer.json",
            "markers.json",
            "local.json",
            "checks.tsv",
            "donors.tsv",
        )
    ),
    *(
        WALLS + name
        for name in ("summary.json", "verify.json", "views.json", "views.npz", "effects.tsv", "donors.tsv")
    ),
    *PREVIOUS.values(),
    *(
        MORPH + name
        for name in (
            "atlas/summary.json",
            "ssc/summary.json",
            "density.json",
            "figures/windows.json",
            "figures/windows.webp",
            "concord.json",
            "atlas/followup_q4.json",
            "ssc/programs.json",
        )
    ),
    *(ENSEMBLE + name for name in ("atlas/claims_main.json", "ssc/claims_main.json", "scle/audit.json")),
    "reporting/steele.py",
    "reporting/steele.js",
    "reporting/steele_probe.js",
)


def inputs(root: Path) -> list[Path]:
    return [root / name for name in FILES]


def require(condition, message):
    if not condition:
        raise ValueError("Steele report — " + message)


def _records(root):
    """Check upstream audit hashes and the seal on the older geometry records."""
    files = {name: (root / name).read_bytes() for name in FILES}
    data = {k: json.loads(v) for k, v in files.items() if k.endswith(".json")}
    audit = data["runs/stage2_review/v1/audit.json"]
    clinical = data["runs/biology/admissibility.json"]
    require(
        audit["status"] == clinical["status"] == "verified"
        and audit["counts_checked"] == 70
        and not audit["patient_inference"],
        "unexpected review status",
    )
    for name, d in data.items():
        if "digest" in d and (name.startswith((WALLS, "results/biology/")) or d is clinical):
            body = {k: v for k, v in d.items() if k != "digest"}
            require(
                hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() == d["digest"],
                f"broken record seal for {name}",
            )
        if "clinical_estimate" in d:
            require(d["clinical_estimate"] is False, f"new patient evidence in {name}")
    proofs = [
        audit["inputs"],
        audit["outputs"],
        clinical["outputs"],
        data["runs/phase2_design/v1/evidence.json"]["inputs"],
        data[WALLS + "summary.json"]["outputs"],
        data[WALLS + "views.json"]["outputs"],
        data[WALLS + "summary.json"]["sources"],
    ]
    for prefix, path in PREVIOUS.items():
        require(data[path]["status"] == "verified", f"missing verification for {prefix}")
        proof = data[path]["files"]
        require(all(k in proof for k in files if k.startswith(prefix)), f"incomplete {prefix} receipt")
        proofs.append(proof)
    for proof in proofs:
        for k in proof.keys() & files.keys():
            require(hashlib.sha256(files[k]).hexdigest() == proof[k], f"hash mismatch in {k}")
    for key in (WALLS + "donors.tsv", WALLS + "effects.tsv", REVIEW + "checks.tsv", REVIEW + "donors.tsv"):
        data[key] = list(csv.DictReader(files[key].decode().splitlines(), delimiter="\t"))
    data["montage"] = base64.b64encode(files[MORPH + "figures/windows.webp"]).decode()
    return data


def _replay(values, seed):
    """Independent donor mean, percentile interval, and exact sign test without ties."""
    x = np.asarray(values, dtype=float)
    boot = np.random.default_rng(seed).choice(x, (20_000, len(x))).mean(axis=1)
    pos, neg = int((x > 1e-12).sum()), int((x < -1e-12).sum())
    n = pos + neg
    p = min(1, 2 * sum(math.comb(n, i) for i in range(min(pos, neg) + 1)) / 2**n)
    return [x.mean(), *np.percentile(boot, [2.5, 97.5]), p, pos, neg]


def _check_family(rows, bh=False):
    # Reserve an unavailable test's place while keeping its estimate and P value absent.
    ordered = sorted(rows, key=lambda x: x["p"] if x["p"] is not None else 1)
    high, low, n = 0, 1, len(rows)
    for i, (r, s) in enumerate(zip(ordered, reversed(ordered))):
        if r["p"] is not None:
            high = min(1, max(high, r["p"] * (n - i)))
            require(math.isclose(high, r["holm"]), "Holm correction")
        if bh:
            low = min(low, s["p"] * n / (n - i))
            require(math.isclose(low, s["bh"]), "Benjamini–Hochberg correction")


def _gene_results(d):
    primary = d[REVIEW + "evidence.json"]["checks"]
    external = d[REVIEW + "transfer.json"]["arms"]["revised"]["tests"]
    source = {r["key"]: r for r in d[REVIEW + "checks.tsv"]}
    seed = d["stage2_review/plan.json"]["statistics"]["seed"]
    # Original summaries kept this permutation of the coded donors for the bootstrap.
    codes = np.random.default_rng(seed).permutation([f"V{i:02}" for i in range(1, 20)])
    atlas, transfer = {}, {}
    for key in GENES:
        r = primary[key]["rosters"]["filtered"]
        compare = primary[key]["comparison"]
        donors = {
            x["donor"]: float(x["log2"])
            for x in d[REVIEW + "donors.tsv"]
            if x["roster"] == "filtered" and [x["target"], x["analysis"], x["feature"]] == compare
        }
        require(donors == r["values"], f"donor mismatch in {key}")
        atlas[key] = {**r, "values": [donors[v] for v in codes if v in donors], "holm": primary[key]["holm"]}
        transfer[key] = t = external[key]
        require(
            all(
                math.isclose(float(source[key][i]), atlas[key][i])
                for i in ("mean", "lo", "hi", "n", "positive", "negative", "p_sign", "holm")
            ),
            key,
        )
        for result in (atlas[key], t):
            x = result["values"]
            if not x:
                require(
                    key == "LEPR"
                    and result is t
                    and not t["estimable"]
                    and t["mean"] is None
                    and t["p_sign"] is t["holm"] is None
                    and t["totals"]["events_high"] == t["totals"]["events_low"] == 0,
                    "missing transfer events",
                )
                continue
            target = [result[k] for k in ("mean", "lo", "hi", "p_sign", "positive", "negative")]
            require(
                len(x) == result["n"] and np.allclose(_replay(x, seed), target, rtol=0, atol=1e-10),
                f"donor replay for {key}",
            )
    for group in (atlas, transfer):
        _check_family([{"p": r["p_sign"], "holm": r["holm"]} for r in group.values()])
    require(
        [
            k
            for k in GENES
            if atlas[k]["holm"] < 0.05 and transfer[k]["estimable"] and transfer[k]["holm"] < 0.05
        ]
        == ["ADRA2B"],
        "review the cross-cohort conclusion",
    )
    for group, n in ((atlas, 15), (transfer, 10)):
        require(group["ADRA2B"]["positive"] == group["ADRA2B"]["n"] == n, "changed ADRA2B signs")
    markers = [d[REVIEW + "markers.json"]["studies"][cohort]["all"] for cohort in ("atlas", "GSE312932")]
    for m in markers:
        require(
            np.allclose(_replay(m["values"], seed)[:3], [m["mean"], m["lo"], m["hi"]])
            and m["positive"] == m["n"],
            "marker check",
        )
    return atlas, transfer, markers


def _wall_results(d):
    study, audit = d[WALLS + "summary.json"], d[WALLS + "verify.json"]
    plan = d["discovery/plan.json"]
    require(
        study["status"] == audit["status"] == "verified"
        and study["scope"] == "exploratory_associations_only"
        and not study["gate_modified"]
        and audit["primary_tests"] == 18
        and audit["max_statistic_error"] < 1e-8
        and study["family"] == plan["tests"] == list(TESTS),
        "geometry study scope",
    )
    rows = {r["id"]: r for r in d[WALLS + "effects.tsv"] if r["family"] == "exploratory"}
    results = {}
    for key in TESTS:
        row = rows[key]
        donors = [r for r in d[WALLS + "donors.tsv"] if r["id"] == key]
        x = [float(r["left"]) - float(r["right"]) for r in donors]
        target = [float(row[k]) for k in ("mean", "ci_0", "ci_1", "sign", "pos", "neg")]
        require(
            len({r["donor"] for r in donors}) == len(donors) == int(row["n"]) == study["donors"] == 8
            and np.allclose(_replay(x, plan["seed"]), target, rtol=0, atol=1e-10),
            f"effect replay for {key}",
        )
        results[key] = {
            "mean": target[0],
            "lo": target[1],
            "hi": target[2],
            "p": target[3],
            "pos": int(target[4]),
            "bh": float(row["bh"]),
            "holm": float(row["holm"]),
            "sections": int(row["sections"]),
        }
        if key.startswith("radial_"):
            require([r["donor"] for r in donors] == [f"D{i}" for i in range(1, 9)], "field order")
            pairs = [[float(r["left"]), float(r["right"])] for r in donors]
            require(np.allclose(np.mean(pairs, axis=0), [float(row[k]) for k in ("left", "right")])
                    and all(0 <= value <= 1 for pair in pairs for value in pair), "near and far fractions")
            results[key].update(pairs=pairs, near=float(row["left"]), far=float(row["right"]))
    _check_family(list(results.values()), bh=True)
    require(
        all(results[k]["pos"] == 8 for k in ("radial_t_if", "radial_f3_f", "radial_ccl19_rna"))
        and results["radial_t_if"]["bh"] == results["radial_f3_f"]["bh"] < 0.05
        and results["radial_t_if"]["holm"] == results["radial_f3_f"]["holm"]
        and all(x["holm"] > 0.05 for x in results.values()),
        "review the near-wall interpretation",
    )
    return results


def _images(root, d):
    view = d[WALLS + "views.json"]
    with np.load(root / WALLS / "views.npz", allow_pickle=False) as archive:
        planes = archive["planes"]
    require(
        view["status"] == "verified"
        and view["side"] == 224
        and view["pitch_um"] == 1
        and view["channels"] == ["dapi", "cd31", "cd3e", "cd45", "distance_bin"]
        and planes.shape == (len(view["fields"]), 5, 224, 224)
        and len(planes) == 16
        and planes.dtype == np.uint8
        and planes[:, 4].max() <= 5,
        "unexpected tissue arrays",
    )
    fields = []
    for i, (field, plane) in enumerate(zip(view["fields"], planes)):
        require(
            field["donor"] == f"D{i // 2 + 1}"
            and field["selection"] == ("median", "enriched")[i % 2]
            and field["assigned"] == len(field["cells"])
            and field["outlines"]
            and np.ptp(plane[:4], axis=(1, 2)).min() > 0,
            "example selection",
        )
        fields.append(
            {
                "cells": [c[:4] for c in field["cells"]],
                "lines": [line for p in field["outlines"] for line in p["lines"]],
                "planes": base64.b64encode(plane.tobytes()).decode(),
            }
        )
    return fields


def _ratio(r):
    if r["mean"] is None:
        return "Unavailable · no events"
    return f"{2 ** r['mean']:.2f}× ({2 ** r['lo']:.2f}–{2 ** r['hi']:.2f})"


def _pct(x):
    return f"{100 * x:+.1f}".replace("-", "−")


def _gene_section(d, atlas, transfer, markers):
    a, b = atlas["ADRA2B"], transfer["ADRA2B"]
    totals = a["totals"]
    choices = "".join(f'<option value="{key}">{title}</option>' for key, title in GENES.items())
    local = next(
        r["matched"]
        for r in d[REVIEW + "local.json"]["rows"]
        if r["rule"] == "250" and r["feature"] == "SELE" and r["selection"] == "all"
    )
    require(local["lo"] < 0 < local["hi"], "local SELE sensitivity")
    table = _table(
        [
            "Outcome",
            "Steele ratio (95% interval)",
            "Donors",
            "Holm P",
            "SSc ratio (95% interval)",
            "Donors",
            "Holm P",
        ],
        [
            (
                title,
                _ratio(atlas[k]),
                atlas[k]["n"],
                f"{atlas[k]['holm']:.3g}",
                _ratio(transfer[k]),
                transfer[k]["n"],
                f"{transfer[k]['holm']:.3g}" if transfer[k]["estimable"] else "—",
            )
            for k, title in GENES.items()
        ],
        narrow=["Steele (95% interval)", "Steele donors", "Steele Holm P",
                "SSc (95% interval)", "SSc donors", "SSc Holm P"],
    )
    figure = f"""
<figure id="steele-genes">
<div class="figure-head"><h3>RNA ratios by donor</h3>
<label>Compare <select id="st-gene">{choices}</select></label></div>
<div id="st-gene-readout" class="st-values" aria-live="polite"></div>
{plot("st-gene-chart", "Individual donor ratios and 95% intervals in two cohorts")}
<figcaption id="st-gene-note"></figcaption>
</figure>"""
    details = f"""
<details id="st-evidence"><summary>All five comparisons, donor intervals and sensitivity checks</summary>
<p>The atlas analysis used {a["samples"]} sample–acquisition pairs across {a["slides"]} slides from
S-BIAD3788, pooling visits and diagnoses. The mural group combined the atlas labels
<code>Pericyte1</code> and <code>Pericyte2_VSMC</code>. GSE312932 used RNA-based labels with outcome genes
masked during classification. The cohorts share the assay and a related labeling scheme.</p>
{table}
<p>For ADRA2B and CCL26, the expected count in each sample equals its gene count times its mural share of all RNA.
Sum observed and expected counts within donor, then average log₂[(observed + 0.5) / (expected + 0.5)]
equally across donors. The pooled transcript shares above have different weights. A later check matched cells
on total RNA yield and used at least two mural markers without the classifier. The corresponding ADRA2B
ratios were {_ratio(markers[0])} and {_ratio(markers[1])}.</p>
<p>The remaining tests compare RNA rates near T-cell-rich and T-cell-free endothelial groups.
Atlas groups join endothelial cell outlines within 4 µm. A rich group has at least one nearby T cell
per endothelial cell within 10 µm. The atlas analysis matched group size and distance from the keratinocyte
sheet. It used venular endothelium for SELE and the six genes, and nearby superficial F1 fibroblasts for LEPR.
SSc transfer used broader endothelial labels. Matching atlas groups within 250 µm reduced SELE to
{_ratio(local)}. The {transfer["LEPR"]["n"]} SSc donors with matched groups had no LEPR events in either arm.</p>
<p>Intervals use 20,000 donor bootstrap draws. Two-sided exact sign tests exclude ties. Holm correction
reserves five slots per cohort, including the unsupported test. The earlier screen influenced outcome selection.
These exploratory intervals and P values omit that uncertainty.</p>
<p><a href="../stage2_review/README.md">Studies and cell definitions</a> ·
<a href="../stage2_review/plan.json">Review plan</a> · <a href="../results/stage2_review/checks.tsv">Atlas estimates</a>
· <a href="../results/stage2_review/transfer.json">Transfer results</a> ·
<a href="../results/stage2_review/local.json">Local comparisons</a> ·
<a href="../results/stage2_review/markers.json">Marker check</a> · <a href="../runs/stage2_review/v1/audit.json">Recount audit</a></p>
</details>"""
    return finding(
        "steele", "Steele et al. and systemic sclerosis · Xenium",
        "ADRA2B RNA is enriched in mural cells",
        f"""Pericyte and vascular smooth muscle labels accounted for <strong>{totals["observed"] / totals["gene"]:.1%}
        of ADRA2B transcripts</strong> ({totals["observed"]:,} of {totals["gene"]:,}) but only
        <strong>{totals["assigned"] / totals["rna"]:.1%} of all RNA</strong> in the non-epithelial atlas cells.
        Every eligible donor in both cohorts showed enrichment.""",
        figure,
        f"""ADRA2B was the only one of five signals to pass Holm correction in both cohorts.
        The donor geometric means were {2 ** a["mean"]:.2f}× expected in the Steele atlas and
        {2 ** b["mean"]:.2f}× in independent systemic sclerosis (SSc) samples.""",
        f"""Mural cells are a promising place to look for ADRA2B protein. A separate marker-based
        analysis also found enrichment ({2 ** markers[0]["mean"]:.2f}× and {2 ** markers[1]["mean"]:.2f}×).
        RNA assignments alone leave receptor activity unresolved.""",
        details,
    )


def _anatomy_section(d, results):
    s = d[WALLS + "summary.json"]
    audit = d["results/phase2_design/diagnostic.json"]
    counts = audit["masks"]
    table = _table(
        ["Comparison", "Measurement", "Sections", "Difference (95% interval), pp", "BH q", "Holm P"],
        [
            (
                ARMS[k.split("_")[0]],
                TESTS[k],
                r["sections"],
                f"{_pct(r['mean'])} ({_pct(r['lo'])} to {_pct(r['hi'])})",
                f"{r['bh']:.3g}",
                f"{r['holm']:.3g}",
            )
            for k, r in results.items()
        ],
    )
    donors = "".join(f'<option value="{i}" {"selected" if i == 5 else ""}>D{i}</option>' for i in range(1, 9))
    t, f3 = (results[k] for k in ("radial_t_if", "radial_f3_f"))
    short = {
        "radial_t_if": "T cells / pooled cells",
        "radial_immune_if": "Immune cells / pooled cells",
        "radial_ccl19_rna": "CCL19+ / fibroblasts (RNA)",
    }
    choices = "".join(
        f'<option value="{key}">{escape(short.get(key, label))}</option>'
        for key, label in TESTS.items() if key.startswith("radial_")
    )
    figure = f"""
<figure>
<div class="figure-head"><h3>Near and far cell shares</h3>
<label>Cell fraction <select id="st-fraction">{choices}</select></label></div>
{plot("st-pairs", "Matched near and far shares by donor, select a point to inspect that donor’s tissue")}
<p id="st-share" aria-live="polite"></p>
<figcaption>Each line joins two measurements from one donor. Near is 0–20 µm outside a mapped wall.
Far is 40–80 µm. The pooled cells comprise immune cells and fibroblasts. Differences use unrounded shares.
Select a point to see that donor’s example fields below.</figcaption>
</figure>"""
    details = f"""
<figure id="st-fields">
<h3>Inside a Steele tissue section</h3>
<div class="controls">
<label>Donor <select id="st-donor">{donors}</select></label>
<label>Field <select id="st-field"><option>Median cell count</option><option>Enriched example</option></select></label>
<label>Stain with DAPI <select id="st-stain"><option>CD31</option><option>CD3ε</option><option>CD45</option><option>DAPI alone</option></select></label>
<label><input type="checkbox" id="st-bands" checked> Distance bands</label>
<label><input type="checkbox" id="st-cells" checked> Cell labels</label>
</div>
<div class="st-tissue">
<div><h4 id="st-stain-name">Registered fluorescence</h4>
<canvas width="672" height="672" id="st-left" aria-label="Registered stain with DAPI"></canvas></div>
<div><h4>Method A · exterior profiles</h4>
<canvas width="672" height="672" id="st-right" tabindex="0" aria-label="Wall contours, exterior distance bands and selected cells. Left and right arrows move through cell markers. Escape clears the selection."></canvas></div>
</div>
<div class="st-legend" id="st-cell-key"><span><i class="st-t"></i>T cell</span><span><i class="st-f"></i>F3 fibroblast</span>
<span><i class="st-m"></i>Macrophage</span><span><i class="st-w"></i>Wall contour</span></div>
<div class="st-legend" id="st-band-key"><span><i class="st-near"></i>0–20 µm</span>
<span><i class="st-far"></i>40–80 µm</span></div>
<p id="st-counts" aria-live="polite"></p>
<figcaption>Matched 224 µm fields with 50 µm bars. DAPI appears blue and the selected protein appears cyan.
Choose a donor and compare a field near the median assigned cell count with a separate field selected for
nearby T cells and CCL19-positive fibroblast candidates. White lines trace the estimated blood profile exteriors.
Select a map marker or use the left and right arrow keys on the map to read cell distances. These unblinded examples illustrate the measurement.</figcaption>
</figure>
<details id="st-anatomy"><summary>All 18 comparisons, multiplicity and CCL19 assignment checks</summary>
<p>Method A provided {s["profile_support"]["profiles"]:,} profile fragments in {s["sections"]} held-out sections,
with {s["totals"]["cells"]:,} assigned non-input cells across {s["totals"]["area"] / 1e6:.2f} mm².
The near and far comparisons matched tissue within 250 µm squares, connected regions and epithelial distance bands.
Sections contributed equally within donors and donors contributed equally to the mean.
Intervals use 20,000 donor resamples conditional on the geometry. Two scans limit assessment of batch effects.</p>
<p>The atlas supplied T-cell and fibroblast identities through <code>lvl5_annotation</code>.
F3 denotes the atlas group labeled “F3: FRC-like”. The analysis excluded cells without a matched label
from atlas fractions. Cells with little RNA were less likely to have labels, which may bias the measured shares.</p>
<p>Of 18 exact two-sided sign tests, {sum(r["bh"] < 0.05 for r in results.values())} passed Benjamini–Hochberg
at 5% and none passed Holm at 5%. Differences are in percentage points (pp), first group minus second.
The top-fifth rows compare spatial concentration across pooled visits with locally shuffled labels.</p>
{table}
<p>In the wall analysis, CCL19 detection in fibroblasts identified independently of CCL19 rose by
{_pct(results["radial_ccl19_rna"]["mean"])} points near the wall. A separate technical audit asked about
CCL19 assignment on both sides of a venular neighborhood. Among {audit["groups"]:,} eligible groups,
{counts["assigned"]["observed"]} had at least two positive endothelial cells and two positive fibroblasts.
Requiring nuclear overlap and a 1 µm interior margin left {counts["nuclear_interior1"]["observed"]}.
The counts depend on molecule assignment and cannot establish cell-to-cell signaling.</p>
<p><a href="../discovery/LABELS.md">Label coverage and uncertainty</a> ·
<a href="../discovery/plan.json">Anatomy plan</a> · <a href="../results/discovery/effects.tsv">Contrasts</a>
· <a href="../discovery/gallery.py">Field selection and scaling</a> ·
<a href="../results/phase2_design/diagnostic.json">CCL19 audit</a></p></details>"""
    return finding(
        "steele-walls", f"Steele et al. · {s['donors']} donors · {s['sections']} sections · Method A",
        "T cells and F3 fibroblasts are more common near walls",
        f"""Across all {s["donors"]} donors, T cells made up a larger share of immune cells and fibroblasts
        within 20 µm of a wall than at 40–80 µm (<strong>{t["near"]:.1%} vs {t["far"]:.1%}</strong>).
        The F3 share of fibroblasts also rose near walls (<strong>{f3["near"]:.1%} vs {f3["far"]:.1%}</strong>).""",
        figure,
        f"""The mean differences were {_pct(t["mean"])} percentage points for T cells and
        {_pct(f3["mean"])} for F3 cells. Both passed the 5% false discovery rate threshold
        (BH q = {t["bh"]:.3g}). None of the 18 comparisons passed Holm correction
        (both adjusted P = {t["holm"]:.3g}).""",
        """These measurements quantify a pattern reported by Steele et al. The shared location makes
        F3 fibroblasts candidates for studies of T-cell positioning. Tissue structure could bring both
        populations close to walls without direct interaction.""",
        details + _limits(d),
    )


def _width_section(d):
    a, b = (d[MORPH + label + "/summary.json"] for label in ("atlas", "ssc"))
    density = d[MORPH + "density.json"]
    x, y = (density[c]["walls"]["T"] for c in ("atlas", "ssc"))
    long = density["ssc"]["long outlines"]["T"]
    require(
        x["donors"] == a["donors"] == 17
        and y["donors"] == b["donors"] == 10
        and min(x["lo"], y["lo"]) > 0
        and long["lo"] < 0 < long["hi"],
        "width effects",
    )
    require(a["holm"]["Q2"] > 0.05, "planned venular width analysis")
    widths = [w["width"] for w in d[MORPH + "figures/windows.json"]["windows"]]
    require(len(widths) == 4 and widths == sorted(widths), "width examples")
    # The original montage contains four equal squares with equal gutters. A
    # square viewport at each third of the excess width shows one full field.
    tiles = "".join(
        f'<div><img src="data:image/webp;base64,{d["montage"]}" alt="Method H field {i+1}" '
        f'style="object-position:{i/3:.6%} center"><b>{width:.1f} µm</b></div>'
        for i, width in enumerate(widths)
    )
    figure = f"""
<figure>
<div class="figure-head"><h3>Density change per doubling of width</h3>
<label>Geometry <select id="st-width">
<option value="walls">All Method H outlines</option><option value="long outlines">At least four arcs</option>
<option value="centers">Endothelial centers</option></select></label></div>
{plot("st-density", "Density change per doubling of outline width, by cohort and cell group")}
<figcaption id="st-width-note" aria-live="polite"></figcaption>
</figure>"""
    details = f"""
<figure id="st-widths">
<h3>Four widths in a single atlas region</h3>
<div class="st-montage">{tiles}</div>
<figcaption>Each label gives the width of the central outline. One example was drawn at random
from each width quartile in this region. Red marks blood predictions, yellow T cells,
blue macrophages and gray fibroblasts. Each field spans 250 µm and the bar represents 50 µm.</figcaption>
</figure>
<details id="st-followup"><summary>Width definition, controls and hypotheses that remain open</summary>
<p>Width is the shorter side of the minimum-area rectangle around a smoothed profile. A donor-specific Poisson
model estimates change per doubling within region and epithelial distance strata. Its exposure is the area
outside all profiles within 15 µm assigned to the nearest outline. The chart shows 100 × (2<sup>β</sup> − 1)
for the mean log₂ rate change β and its 95% donor bootstrap interval. The endothelial-center comparison uses
shapes built from cell positions. The “Other cells” group excludes T cells, blood endothelial cells, pericytes, smooth muscle and low-yield cells.</p>
<p>The atlas analysis included {a["vessels"]:,} outlines in {a["regions"]} maps and the SSc analysis
included {b["vessels"]:,} outlines in {b["regions"]} maps. These studies overlap with the earlier analyses
but used their own inclusion criteria. The prespecified width test counted T cells per unit wall length
on venular outlines. Its Holm-adjusted P was {a["holm"]["Q2"]:.3g}.</p>
<p><a href="../vessel_biology/PLAN.md">Wall study plan</a> · <a href="../vessel_biology/density.py">Area calculation</a>
· <a href="../vessel_biology/figures.py">Field selection</a>
· <a href="../outputs/vessel_biology/density.json">Density estimates</a> ·
<a href="../outputs/vessel_biology/atlas/summary.json">Planned tests</a></p>
</details>"""
    return finding(
        "steele-width", "Steele et al. and systemic sclerosis · Method H",
        "Wider outlines have denser T-cell neighborhoods",
        f"""Within 15 µm of a mapped wall, each doubling of outline width was associated with
        <strong>{100 * (2 ** x["mean"] - 1):.1f}% higher T-cell density</strong> in the atlas
        ({x["donors"]} donors) and <strong>{100 * (2 ** y["mean"] - 1):.1f}% higher density</strong>
        in systemic sclerosis (SSc, {y["donors"]} donors).""",
        figure,
        f"""Both donor intervals exclude zero in this post hoc analysis per unit area.
        The planned test per unit wall length was inconclusive. For longer SSc outlines, the
        density interval spans zero ({_pct(2 ** long["lo"] - 1)}% to {_pct(2 ** long["hi"] - 1)}%).""",
        """Macrophage and dendritic cell densities also rose with width. Wider profiles may mark
        neighborhoods rich in several immune cell types. A two-dimensional outline cannot establish
        vessel caliber or distinguish active recruitment from shared tissue context.""",
        details,
    )


def _limits(d):
    gate = d["runs/biology/admissibility.json"]
    baseline, paired = [d[f"results/biology/direction{i}/decision.json"] for i in (1, 2)]
    require(
        not d["results/decision.json"]["stage_ii_allowed"]
        and not gate["stage_ii_allowed"]
        and not gate["patient_inference"]
        and gate["reader"]["verified_reads"] == 0
        and all(
            r["status"] == "unavailable"
            and r["effect"] is None
            and not r["primary"]["tested"]
            and r["primary"]["adjusted"] is None
            and not r["patient_inference"]
            for r in (baseline, paired)
        ),
        "clinical qualification needs review",
    )
    x, y = baseline["coverage"], paired["coverage"]
    return f"""
<details id="steele-limits"><summary>Why the two clinical questions remain untested</summary>
<div class="note" id="stage2"><strong>Both planned clinical questions remain untested.</strong>
The baseline atopic dermatitis study asks whether the busiest fifth of profiles contains an excess share of T cells.
Only {x["baseline_lesion_donors"]} donors have maps and {x["baseline_lesion_donors_without_donor_hold"]} clear the metadata checks. The minimum is {x["minimum_donors"]}.
The week-12 dupilumab study asks how T cells per millimeter of wall change from baseline.
{y["verified_exposure_site_time_pairs"]} of {y["minimum_pairs"]} required pairs have verified exposure, site and timing. Both need independent blinded readings and qualified measurement rules.
<a href="../configs/biology.yaml">Fixed plan</a> · <a href="../runs/biology/admissibility.json">Eligibility</a>
· <a href="../runs/biology/status.md">Clinical status</a></div></details>"""


def _residency(d):
    """Compare the prespecified gradient with post hoc epithelial controls."""
    atlas, ssc = (d[MORPH + label + "/summary.json"] for label in ("atlas", "ssc"))
    study = d[MORPH + "atlas/followup_q4.json"]
    rows = study["rows"]
    main, outside = rows["as planned"], rows["over 30 um from epithelium"]
    other = ssc["Q4"]["slope"]
    programs = d[MORPH + "ssc/programs.json"]
    f1 = d[MORPH + "concord.json"]["F1"]
    tests = [atlas["Q1"]["Mac_log2_cells"], atlas["Q2"], atlas["Q3"]["wall"], main]
    _check_family([{"p": r.get("p", 1), "holm": atlas["holm"][f"Q{i}"]} for i, r in enumerate(tests, 1)])
    require(
        main == atlas["Q4"]["slope"]
        and [k for k, p in atlas["holm"].items() if p < 0.05] == ["Q4"]
        and main["lo"] > 0 and outside["lo"] < 0 < outside["hi"]
        and other["lo"] < 0 < other["hi"]
        and not programs["Mac scavenger"]["replicated"]
        and not programs["Mac antigen presentation"]["replicated"],
        "residency and replication outcomes",
    )
    contrasts = [
        ("Steele", "Eligible atlas T cells", main),
        (">30 µm", "Atlas, >30 µm from epithelium", outside),
        (">100 µm", "Atlas, >100 µm from epithelium", rows["over 100 um from epithelium"]),
        ("By depth", "Atlas, within epithelial distance bands", rows["within bands of distance to epithelium"]),
        ("SSc", "Eligible SSc T cells", other),
    ]
    estimates = [
        dict(label=label, color=int(row is other),
             **{k: math.exp(row[k]) for k in ("mean", "lo", "hi")})
        for label, _, row in contrasts
    ]
    table = _table(
        ["Analysis", "Donors", "Odds ratio (95% interval)", "Unadjusted P"],
        [(name, r["donors"], f"{e['mean']:.3f} ({e['lo']:.3f}–{e['hi']:.3f})", f"{r['p']:.3g}")
         for (_, name, r), e in zip(contrasts, estimates, strict=True)],
    )
    panel = finding(
        "steele-residency", "Steele et al. and systemic sclerosis · Method H",
        "The T-cell residency gradient weakens away from epithelium",
        f"""Across {main["donors"]} atlas donors, the odds of a T-cell marker transcript belonging to
        the resident set rose <strong>{math.exp(main["mean"]) - 1:.1%} per 10 µm</strong> farther from a wall.
        After excluding cells within 30 µm of epithelium, the estimate was close to zero change.""",
        f"""<figure><h3>Resident versus recirculating RNA</h3>
        {plot("st-resident", "Odds ratios per 10 µm from a wall with 95% donor intervals")}
        <figcaption>Odds ratios per 10 µm with 95% donor intervals. The 1× line marks no gradient.
        The middle rows exclude cells close to epithelium or compare cells within bands of epithelial distance.
        The last row shows the independent systemic sclerosis (SSc) cohort.</figcaption></figure>""",
        f"""The planned atlas test passed Holm correction across four questions (P = {atlas["holm"]["Q4"]:.3g}).
        The 95% interval included 1 after the 30 µm exclusion ({estimates[1]["lo"]:.2f}–{estimates[1]["hi"]:.2f}×)
        and in the {other["donors"]} eligible SSc donors.""",
        """Epithelial position may account for the apparent relationship with wall distance.
        A test of vessel-specific organization should compare cells at similar epithelial distances.
        These RNA markers cannot establish how long a T cell stays in tissue.""",
        f"""<details><summary>Marker sets, epithelial controls and estimates</summary>
        <p>Among {study["cells"]:,} eligible atlas T cells up to 60 µm outside a wall,
        {study["cells_over_30um"]:,} were more than 30 µm from epithelial cells. The retained resident markers were
        {", ".join(study["resident"])}. The recirculating set comprised {", ".join(study["recirculating"])}.</p>
        <p>Within each donor, the analysis modeled log odds of resident versus recirculating transcripts
        against distance from the wall in 10 µm units, with a separate intercept per region. The figure
        exponentiates the mean slope and the endpoints of its 95% donor bootstrap interval. P values
        use two-sided sign flips. The epithelial checks were added after the atlas results.</p>
        {table}
        <p>Other follow-ups tested different cell types. Neither prespecified macrophage program
        replicated. In a separate screen, {f1["same_direction"]} of {f1["atlas_hits"]} atlas F1 fibroblast
        gradients agreed in direction across cohorts.</p>
        <p><a href="../vessel_biology/PLAN.md">Study plan</a> · <a href="../vessel_biology/followup.py">Follow-up model</a>
        · <a href="../outputs/vessel_biology/atlas/followup_q4.json">Epithelial checks</a>
        · <a href="../outputs/vessel_biology/ssc/summary.json">SSc results</a> ·
        <a href="../outputs/vessel_biology/ssc/programs.json">Macrophage programs</a> ·
        <a href="../outputs/vessel_biology/concord.json">Gene screen</a></p></details>""",
    )
    return panel, estimates


def _veins(d):
    atlas, ssc = (d[ENSEMBLE + label + "/claims_main.json"] for label in ("atlas", "ssc"))
    audit = d[ENSEMBLE + "scle/audit.json"]
    c = atlas["C"]
    values = list(c["by_donor"].values())
    replay = _replay(values, 23917)
    # The venous screen uses one-sided sign flips of magnitudes, unlike the atlas sign counts.
    require(len(values) == 14, "CDH23 donor set")
    sums = np.zeros(1)
    for value in values:
        sums = np.concatenate((sums + value, sums - value))
    require(np.mean(sums >= sum(values) - 1e-9) == atlas["p"]["C"], "CDH23 sign flips")
    _check_family([{"p": atlas["p"][k], "holm": atlas["holm"][k]} for k in ("A", "B", "C")])
    require(
        len(values) == c["donors"] and replay[4] == c["positive"]
        and np.allclose(replay[:3], [c[k] for k in ("mean", "lo", "hi")], rtol=0, atol=1e-10)
        and c["lo"] > 0 and atlas["holm"]["C"] < 0.05
        and ssc["holm"]["A"] > 0.05
        and all(ssc[k]["donors"] < 5 and not math.isfinite(ssc["p"][k]) for k in ("B", "C"))
        and not audit["passed"] and audit["share"] < 0.8,
        "vein screen or replication status changed",
    )
    panel = finding(
        "steele-veins", "Steele et al. · Matched venous profiles · Method H",
        "CDH23 RNA is higher on venous profiles near smooth muscle",
        f"""In <strong>{c["positive"]} of {c["donors"]} atlas donors</strong>, endothelial cells on venous
        profiles with nearby smooth muscle had more CDH23 RNA than those on profiles without nearby
        muscle. The comparison matched profiles by tissue section and depth.""",
        f"""<figure><h3>Endothelial CDH23 by donor</h3>
        {plot("st-veins", "Ranked donor contrasts in endothelial CDH23 RNA, muscular versus other venous outlines")}
        <figcaption>Each bar represents one donor, ordered by the estimated log rate contrast.
        Positive values favor the profiles with smooth muscle. The mean was {c["mean"]:.2f}
        (95% donor interval {c["lo"]:.2f}–{c["hi"]:.2f}).</figcaption></figure>""",
        f"""The atlas comparison passed correction across three tests (Holm P = {atlas["holm"]["C"]:.3g}),
        but the atlas itself informed gene selection. Only {ssc["C"]["donors"]} systemic sclerosis donors could
        contribute to this comparison. Five were required, so replication remains untested.""",
        """CDH23 is a candidate marker for endothelial differences among venous profiles.
        Independent tissue with enough deep veins could test whether the signal tracks smooth muscle
        proximity or another feature such as valves.""",
        f"""<details><summary>Profile selection, donor contrasts and replication limits</summary>
        <p>Venous profiles had at least three endothelial cells and a venous RNA score.
        The muscular group had at least three smooth muscle labels within 10 µm.
        The comparison group had none within 30 µm. The plotted score approximates the natural
        log rate ratio as the observed minus expected CDH23 count divided by the information under
        equal rates. A one-sided exact sign-flip test used donors as the units.</p>
        <p>In systemic sclerosis, the separate 13-gene program had only {ssc["B"]["donors"]} eligible donors,
        also below five. The comparison of vessel identity and interferon signals was testable and missed its
        threshold. In GSE347614 only {audit["supported"]} of {audit["outlines"]} sampled outlines passed
        a technical review, below the required 80%. No gene outcome was tested in that cohort.</p>
        <p><a href="../vessel_ensembles/CLAIMS.md">Replication rules</a> ·
        <a href="../vessel_ensembles/claims.py">Contrast code</a> ·
        <a href="../outputs/vessel_ensembles/atlas/claims_main.json">Atlas screen</a> ·
        <a href="../outputs/vessel_ensembles/ssc/claims_main.json">SSc screen</a> ·
        <a href="../outputs/vessel_ensembles/scle/audit.json">Outline audit</a></p></details>""",
    )
    # Never pass donor identifiers or a cross-analysis ordering to the chart.
    return panel, sorted(values)


def render(root: Path) -> str:
    d = _records(root)
    atlas, transfer, markers = _gene_results(d)
    walls = _wall_results(d)
    resident, gradients = _residency(d)
    veins, scores = _veins(d)
    samples = ("values", "mean", "lo", "hi", "n", "holm")
    payload = {
        "genes": {key: [{k: group[key][k] for k in samples} for group in (atlas, transfer)] for key in GENES},
        "fields": _images(root, d),
        "radial": {key: r for key, r in walls.items() if "pairs" in r},
        "residency": gradients,
        "cdh23": scores,
        "density": {
            name: [
                [
                    {
                        k: d[MORPH + "density.json"][study][name][cell][k]
                        for k in ("mean", "lo", "hi", "donors")
                    }
                    for cell in ("T", "Mac", "DC", "all but T and vessel cells")
                ]
                for study in ("atlas", "ssc")
            ]
            for name in ("walls", "long outlines", "centers")
        },
    }
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return f"""
{_gene_section(d, atlas, transfer, markers)}
{_anatomy_section(d, walls)}
{_width_section(d)}
{resident}
{veins}
<script type="application/json" id="st-data">{encoded}</script>
<script>{(root / "reporting/steele.js").read_text(encoding="utf-8")}</script>"""
