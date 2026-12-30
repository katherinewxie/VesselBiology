"""One offline comparison for the focused, combined and 15-section reports.

Read only the verified aggregate data. A single set of tables and a single interactive
payload are used on all three pages. Historical results remain in their original commits.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import serve
else:
    import serve

SOURCES = serve.TUMOR_SOURCES
HERE = Path(__file__).resolve().parent
DIR = Path("results/gtpase_skin_tumor")
STANDALONE = serve.TUMOR_INDEX
RECEIPT = "runs/gtpase_skin_tumor_browser.json"
ATLAS_FILES = [
    "reporting/" + k
    for k in (
        "reconciliation.py",
        "reconciliation.html",
        "reconciliation.css",
        "reconciliation.js",
        "reconciliation_probe.js",
        "serve.py",
        "browser_check.py",
        "vendor/plotly-basic-2.35.2.min.js",
        "vendor/LICENSE.plotly",
    )
]
ATLAS_FILES += [
    "gtpase_skin_tumor/" + k
    for k in ("report.py", "page.html", "plots.js", "style.css", "browser_check.py", "browser_probe.js")
]
GENES = ("Rhoj", "Cdc42", "Cdc42ep4", "Pak1", "Foxc2", "Igf2bp1")
PANELS = [
    [
        ("all_q20", "All Q20"),
        ("assigned", "In cells"),
        ("region", "Tumor region"),
        ("profile", "Profile"),
        ("gate", "Markers"),
        ("intersection", "Both calls"),
    ],
    [
        ("eligible", "At least 50"),
        ("region50", "Region ≥50"),
        ("profile_region", "Profile ∩ region"),
        ("gate50", "Markers ≥50"),
        ("profile_only", "Profile only"),
        ("gate_only", "Markers only"),
        ("far_intersection", "Both, >50 µm"),
    ],
    [
        ("stromal_profile", "Fibroblast"),
        ("stromal_profile_region", "Fib. in region"),
        ("stromal_gate", "Stromal"),
        ("stromal_both", "Both stromal"),
        ("endothelial_profile", "EC profile"),
        ("endothelial_gate", "EC markers"),
        ("myeloid_profile", "Myel. profile"),
        ("myeloid_gate", "Myel. markers"),
    ],
]
FILES = {
    "scopes": "Cells, counts and denominators",
    "block_sensitivity": "Spatial ranges and block omissions",
    "agreement": "Overlap by lineage and region",
    "cross_labels": "Cell labels inside and outside the region",
    "state_decomposition": "Tumor states · profile calls",
    "shared_states": "Tumor states · joint calls",
    "landmarks": "Blood wall and centroid sensitivity",
    "programs": "Tumor RNA programs by cell rule",
    "scale_check": "Hypoxia RNA within cells and across fields",
    "skin_labels": "Skin fibroblasts and epidermis",
    "skin_reference": "1,000 alternative denominators",
    "sections": "15 sections and quality flags",
    "extraction": "Q20 assignment and controls",
    "recount": "Independent matrix recount",
    "lineages": "Cell-type concentrations",
    "within": "Cell-type ratios in each section",
    "states": "All marker states and parent counts",
    "depth": "Depth bands",
    "contrasts": "Gene contrasts and panel ranks",
    "decomposition": "Cell-type mixture and rate components",
    "module_levels": "Module concentrations",
    "module_contrasts": "Module screen and empirical tails",
    "module_association": "Within-cell screen and empirical tails",
    "quality_correlation": "Seven-section depth ranking",
    "background": "B16 genomic controls",
    "typing_validation": "Classifier checks",
    "codetection": "Cdc42 and Rhoj joint detection",
    "map_bins": "100 µm squares, all Q20 molecules",
    "vessel_distance": "Endothelial centroid bands",
    "robustness": "Location, depth and nuclear checks",
}
MODS = [
    ("IFN", "Interferon markers"),
    ("Hallmark: Interferon gamma response", "Hallmark IFN-γ"),
    ("division", "Division"),
    ("synthesis", "DNA synthesis"),
    ("Cell cycle", "Cell cycle"),
    ("glycolysis_hypoxia", "Glycolysis / hypoxia"),
    ("Hallmark: Hypoxia", "Hallmark hypoxia"),
    ("mTORC1 / S6 output", "Custom mTORC1 / S6"),
    ("mTOR list, hypoxic state overlap", "Four overlapping genes"),
    ("mTOR list, remainder", "Twelve remaining genes"),
    ("Hallmark: mTORC1 signaling", "Hallmark mTORC1"),
    ("Reactome: mTORC1 mediated signalling", "Reactome mTORC1"),
    ("Reactome: mTOR signalling", "Reactome mTOR"),
    ("Mtor", "Mtor"),
    ("Rptor", "Rptor"),
    ("Akt1", "Akt1"),
    ("Reactome: RHOJ GTPase cycle", "Reactome RHOJ cycle"),
    ("Reactome: CDC42 GTPase cycle", "Reactome CDC42 cycle"),
]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(value, why):
    if not value:
        raise ValueError("Report comparison · " + why)


def read(p):
    return json.loads(p.read_bytes())


def checked(root):
    proof = read(root / DIR / "verify.json")
    old = read(root / DIR / "history.json")
    inputs = read(root / DIR / "inputs.json")
    check(
        proof["status"] == old["status"] == inputs["status"] == "verified" and proof["schema"] == 1,
        "unsigned input",
    )
    check(
        proof["genes"] == inputs["panel"]["genes"] == 5006
        and proof["paired_sections"] == 2
        and proof["aligned_cells"] == 164220
        and len(inputs["sections"]) == 15
        and not inputs["panel"]["targets"]["Rhoq"]["measured"],
        "changed panel or sections",
    )
    check(
        proof["detection"]
        == {"draw_size": 50, "section_rates": 30, "lineage_rates": 262, "zero_lineage_rates": 58},
        "incomplete detection checks",
    )
    check(
        len(old["reproduced"]) == 17
        and old["reports"][STANDALONE]["source"] == old["worktree"]
        and old["reports"]["reports/yummer.html"]["source"] == old["mouse"],
        "missing historical record",
    )
    sources = proof["files"].copy()
    sources["gtpase_skin_tumor/history.py"] = old["generator_sha256"]
    cpu = read(root / DIR / "portability.json")
    check(
        cpu["status"] == "verified"
        and cpu["worktree"] == old["worktree"]
        and cpu["current"] == sources[(DIR / "contrasts.tsv").as_posix()]
        and cpu["original"]["avx512"] == old["reproduced"][(DIR / "contrasts.tsv").as_posix()]
        and cpu["implementation_sha256"] == sources["gtpase_skin_tumor/stats.py"]
        and cpu["contrasts"] == 52
        and cpu["tied_sets_changed"] == 11
        and len(cpu["changed_rows"]) == 7
        and cpu["stable_only_mad_gap"] == 1e-6
        and not any("Yummer" in x["contrast"] for x in cpu["changed_rows"]),
        "missing or stale CPU comparison",
    )
    sources["gtpase_skin_tumor/portability.py"] = cpu["generator_sha256"]
    for f in ("history", "verify", "portability"):
        p = DIR / (f + ".json")
        sources[p.as_posix()] = sha(root / p)
    for key, h in sources.items():
        check(
            key.startswith(("gtpase_skin_tumor/", "results/gtpase_skin_tumor/"))
            and (root / key).resolve().is_relative_to(root.resolve())
            and sha(root / key) == h,
            "stale " + key,
        )
    for label, record in old["modules"].items():
        check(record["current_sha256"] == sources[(DIR / (label + ".tsv")).as_posix()], "stale history")
    check({Path(p).stem for p in sources if p.endswith(".tsv")} == set(FILES), "incomplete export")
    return proof, old, inputs, sources


def display(root, name):
    return pd.read_csv(root / DIR / (name + ".tsv"), sep="\t", keep_default_na=False, na_values=[""])


def fmt(x, n=2, sign=False):
    return (f"{float(x):+,.{n}f}" if sign else f"{float(x):,.{n}f}").replace("-", "−")


def table(caption, labels, rows):
    header = "".join(f'<th scope="col">{escape(k)}</th>' for k in labels)

    def row(values):
        return (
            '<tr><th scope="row">'
            + escape(str(values[0]))
            + "</th>"
            + "".join("<td>" + escape(str(v)) + "</td>" for v in values[1:])
            + "</tr>"
        )

    return (
        '<div class="xr-scroll" tabindex="0" role="region" aria-label="'
        + escape(caption)
        + '"><table><caption>'
        + escape(caption)
        + "</caption><thead><tr>"
        + header
        + "</tr></thead><tbody>"
        + "".join(row(v) for v in rows)
        + "</tbody></table></div>"
    )


def pack(d):
    return json.dumps(d, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )


def records(x):
    return json.loads(x.to_json(orient="records", double_precision=10))


def make_downloads(root, sources):
    docs = []
    for name, title in FILES.items():
        p = DIR / (name + ".tsv")
        raw = (root / p).read_bytes()
        digest = sources[p.as_posix()]
        check(
            hashlib.sha256(raw).hexdigest() == digest
            and b"cell_id" not in raw
            and b"/data/home" not in raw
            and b"/share/crsp" not in raw
            and b"barcode" not in raw,
            "invalid download " + name,
        )
        docs.append(
            {
                "name": name,
                "title": title,
                "sha": digest,
                "rows": len(raw.splitlines()) - 1,
                "data": base64.b64encode(raw).decode(),
            }
        )
    return docs


def agreement_tables(a, b, raw):
    rows, summaries = [], []
    for g in GENES:
        s, r = [a.loc[side, "intersection", g] for side in "SR"]
        q = b.loc["intersection", g]
        check(np.isclose(r.cpm / s.cpm, q.fold) and q.finite == q.draws == 5000, "intersection fold")
        summaries.append(
            [
                g,
                f"{s.molecules:,.0f} / {s.cpm:.2f}",
                f"{r.molecules:,.0f} / {r.cpm:.2f}",
                fmt(q.fold, 3),
                f"{q.low:.3f}–{q.high:.3f}",
                f"{q.omit_low:.3f}–{q.omit_high:.3f}",
            ]
        )
    for name, scope in (("Whole section", "whole"), ("Region, ≥50", "region")):
        for side in "SR":
            f = raw[
                (raw.side == side)
                & (raw.marker == "tumor")
                & (raw.scope == scope)
                & (raw.min_tx == (0 if scope == "whole" else 50))
            ].iloc[0]
            check(
                f.intersection == a.loc[side, "intersection", "Rhoj"].cells
                and f.n_marker + f.n_profile == f.intersection + f.union,
                "cell overlap",
            )
            rows.append(
                [
                    name + " · " + side,
                    *(fmt(f[k], 0) for k in ("n_marker", "n_profile", "intersection", "union")),
                    f"{f.jaccard:.1%}",
                ]
            )
    return table(
        "How often do the tumor calls agree?",
        ["Support", "Marker", "Profile", "Both", "Either", "Both / either"],
        rows,
    ) + table(
        "Among cells both methods call tumor-like, each section shows target molecules and CPM.",
        ["RNA", "S · n / CPM", "R · n / CPM", "R / S", "Spatial 95%", "Omit one block"],
        summaries,
    )


def detection_table(root, a):
    t = display(root, "lineages").set_index(["region", "type", "gene"], verify_integrity=True)
    check(t.det50.between(0, 1).all() and (t.det50.eq(0) == t.n.eq(0)).all(), "detection bounds")
    rows, differences = [], {}
    for gene in ("Rhoj", "Cdc42"):
        observed, expected, counts = [], [], []
        for side, region in zip("SR", ("yummer_tumor", "yummer_resistance"), strict=True):
            group = t.loc[region, "Tumor", gene]
            scope = a.loc[side, "profile", gene]
            check(
                (scope.cells, scope.molecules, scope.denominator)
                == (group.cells, group.n, group.exposure)
                and 0 < group.det50 <= scope.detected / scope.cells <= 1,
                "profile detection",
            )
            observed.append(f"{scope.detected / scope.cells:.2%}")
            expected.append(group.det50)
            counts.append(f"{scope.detected:,.0f} / {scope.cells:,.0f}")
        differences[gene] = (expected[0] - expected[1]) * 100
        rows.append(
            [
                gene,
                *counts,
                " → ".join(observed),
                " → ".join(f"{v:.3%}" for v in expected),
                fmt(expected[1] / expected[0], 3),
            ]
        )
    check(differences["Rhoj"] > differences["Cdc42"] > 0, "fixed-depth ordering")
    result = table(
        "Whole-section tumor profiles · fraction of cells with any detected target RNA",
        [
            "RNA",
            "S · positive / cells",
            "R · positive / cells",
            "Observed S → R",
            "At 50 S → R",
            "R / S at 50",
        ],
        rows,
    )
    return {
        "DETECTION": result,
        "D_RHOJ": fmt(differences["Rhoj"], 3),
        "D_CDC42": fmt(differences["Cdc42"], 3),
    }


def state_tables(root):
    tables, totals = [], {}
    for key, scope, label in (
        ("state_decomposition", "profile", "All tumor profile calls"),
        ("shared_states", "intersection", "Tumor calls shared by both methods"),
    ):
        t = display(root, key)
        rows = []
        for gene in ("Rhoj", "Cdc42"):
            v = t[t.gene == gene]
            check(
                len(v) == 6
                and np.isclose(v.within.sum() + v.composition.sum(), v.total.sum())
                and all(np.isclose(v[f"rna_share_{s}"].sum(), 1) for s in "sr"),
                "state accounting",
            )
            if gene == "Rhoj":
                check((v.cpm_r < v.cpm_s).all(), "state direction")
            totals[scope, gene] = (v.within.sum(), v.composition.sum(), v.total.sum())
            for x in v.itertuples():
                rows.append(
                    [
                        gene + " · " + x.state,
                        f"{x.cells_s:,} / {x.cells_r:,}",
                        f"{x.n_s:,} / {x.n_r:,}",
                        f"{x.rna_share_s:.1%} / {x.rna_share_r:.1%}",
                        f"{x.cpm_s:.1f} → {x.cpm_r:.1f}",
                        fmt(x.within, 1, True),
                        fmt(x.composition, 1, True),
                    ]
                )
            rows.append(
                [
                    gene + " · total",
                    f"{v.cells_s.sum():,} / {v.cells_r.sum():,}",
                    f"{v.n_s.sum():,} / {v.n_r.sum():,}",
                    "100% / 100%",
                    f"{v.parent_cpm_s.iloc[0]:.1f} → {v.parent_cpm_r.iloc[0]:.1f}",
                    fmt(v.within.sum(), 1, True),
                    fmt(v.composition.sum(), 1, True),
                ]
            )
        tables.append(
            table(
                label,
                [
                    "RNA and marker state",
                    "Cells S / R",
                    "Counts S / R",
                    "RNA share S / R",
                    "CPM S → R",
                    "Within",
                    "Mix",
                ],
                rows,
            )
        )
    return "".join(tables), totals


def molecular_tables(root):
    p = display(root, "programs").set_index(["side", "scope", "program"], verify_integrity=True)

    def ratio(k, scope="intersection"):
        return p.loc["R", scope, k].cpm / p.loc["S", scope, k].cpm

    def delta(k):
        return p.loc["R", "intersection", k].cpm - p.loc["S", "intersection", k].cpm

    rows = []
    for k, label in MODS:
        rows.append(
            [
                label,
                str(int(p.loc["S", "intersection", k].genes)),
                *[fmt(ratio(k, scope), 3) for scope in ("gate", "profile", "intersection")],
            ]
        )
    return {
        "PROGRAMS": table(
            "Resistant / sensitive RNA share with three cell definitions",
            ["Transcript set", "Genes", "Markers", "Profile", "Both"],
            rows,
        ),
        "IFN": fmt(ratio("IFN")),
        "DIV": fmt(ratio("division")),
        "SIXTEEN": fmt(ratio("mTORC1 / S6 output")),
        "HALL": fmt(ratio("Hallmark: mTORC1 signaling")),
        "REACT": fmt(ratio("Reactome: mTORC1 mediated signalling")),
        "MIXED": f"{delta('mTOR list, hypoxic state overlap') / delta('mTORC1 / S6 output'):.0%}",
        "OTHER": fmt(ratio("mTOR list, remainder")),
    }


def spatial_tables(root):
    s = display(root, "scale_check").set_index(["side", "scope", "program"], verify_integrity=True)
    l = display(root, "landmarks").set_index(
        ["side", "cohort", "landmark", "gene"], verify_integrity=True
    )
    rows = []
    for p, title in (
        ("glycolysis_hypoxia", "Glycolysis / hypoxia"),
        ("Hallmark: Hypoxia", "Hallmark"),
        ("Hallmark excluding eight-gene set", "Hallmark, overlap removed"),
    ):
        for side in "SR":
            q = s.loc[side, "intersection", p]
            rows.append(
                [
                    title + " · " + side,
                    str(int(q.genes)),
                    f"{int(q.cells_positive):,} / {int(q.cells_negative):,}",
                    fmt(q.cell_log2, 3, True),
                    int(q.fields),
                    fmt(q.split_rho, 3, True),
                    fmt(q.low, 2) + " to " + fmt(q.high, 2),
                ]
            )

    def pair(program):
        return " and ".join(fmt(s.loc[k, "intersection", program].split_rho, 2, True) for k in "SR")

    names = {
        "wall": "Predicted wall",
        "multicell_wall": "Multicell wall",
        "marker_center": "Marker-defined EC centers",
        "profile_center": "Profile-defined EC centers",
    }
    landmarks = []
    for key, label in names.items():
        for g in ("Rhoj", "Cdc42"):
            values = []
            for side in "SR":
                x = l.loc[side, "intersection", key, g]
                values.extend(
                    [
                        f"{int(x.near_used):,} / {int(x.far_used):,}",
                        f"{x.fold:.2f} ({x.low:.2f}–{x.high:.2f})",
                    ]
                )
            landmarks.append([label + " · " + g, *values])
    return {
        "SCALE": table(
            "Hypoxia RNA on identical tumor calls. Cellular shifts are log₂ ratios and field associations are rank correlations.",
            [
                "Set · section",
                "Genes",
                "Rhoj+ / − cells",
                "Cell log₂",
                "Fields",
                "Field ρ",
                "Spatial 95%",
            ],
            rows,
        ),
        "LANDMARKS": table(
            "Near / far expression in shared tumor calls. Each landmark selects its own matched subset.",
            ["Landmark and RNA", "S cells", "S ratio (95%)", "R cells", "R ratio (95%)"],
            landmarks,
        ),
        "SPLIT": pair("glycolysis_hypoxia"),
        "NOOVER": pair("Hallmark excluding eight-gene set"),
        "WALL": fmt(l.loc["R", "intersection", "wall", "Rhoj"].fold),
        "CENTER": fmt(l.loc["R", "intersection", "profile_center", "Rhoj"].fold),
    }


def skin_context(root):
    original = display(root, "skin_labels")
    d = original[original.eligible]
    ref = display(root, "skin_reference")
    ratios, rows = [], []
    for source, description in (("atlas", "10x atlas"), ("Xenium", "Skin Xenium")):
        for gene in ("Rhoj", "Cdc42", "Rhoq"):
            group = d[(d.assay == source) & (d.gene == gene)]
            if source == "Xenium" and gene == "Rhoq":
                check(group.empty, "Rhoq unavailable by design")
                rows.append([description + " · Rhoq", "No probe", "—", "—"])
                continue
            check(len(group) == (13 if source == "atlas" else 4), "skin support")
            higher = []
            for key in ("cpm", "shared_cpm", "without_pair_cpm"):
                a, b = group["fib_" + key], group["epi_" + key]
                if gene == "Rhoq" and key != "cpm":
                    check(a.isna().all() and b.isna().all(), "Rhoq overlap should be empty")
                    higher.append("—")
                else:
                    check(a.notna().all() and b.notna().all(), "incomplete skin pair")
                    higher.append(f"{(a > b).sum()} / {len(a)}")
            rows.append([description + " · " + gene, *higher])
            ratios.append(higher)
    check(
        ratios
        == [
            ["13 / 13"] * 3,
            ["8 / 13", "0 / 13", "8 / 13"],
            ["13 / 13", "—", "—"],
            ["4 / 4"] * 3,
            ["0 / 4"] * 3,
        ],
        "Recheck skin interpretation",
    )
    f = d[(d.assay == "atlas") & (d.gene == "Cdc42")]
    check((ref.groupby("gene").panels.sum() == 1000).all(), "Reference sets")
    return {
        "SKIN": table(
            "Units with a higher RNA concentration in fibroblast than epidermal labels",
            ["Assay and gene", "Source genes", "Shared genes", "Without Col1a1/2"],
            rows,
        ),
        "FIBF": f"{(f.fib_shared / f.fib_total).median():.1%}",
        "EPIF": f"{(f.epi_shared / f.epi_total).median():.1%}",
        "DRAWS": str(ref.loc[(ref.gene == "Cdc42") & (ref.higher == 0), "panels"].sum()),
    }, records(d)


def contributions(a):
    """Use one section-wide denominator for every pool, including unassigned RNA."""
    totals = {}
    for gene in GENES:
        for side in "SR":
            d = a.loc[side].xs(gene, level="gene")
            for col in ("molecules", "denominator"):
                check(
                    0 <= d.loc["intersection", col] <= d.loc["region", col]
                    and d.loc[["region", "outside", "unassigned"], col].sum() == d.loc["all_q20", col],
                    "RNA not partitioned " + side + gene,
                )
            totals[side, gene] = d.molecules * 1e6 / d.loc["all_q20", "denominator"]
        delta = totals["R", gene] - totals["S", gene]
        check(
            np.isclose(delta[["region", "outside", "unassigned"]].sum(), delta["all_q20"]),
            "Contribution sum",
        )
    diff = totals["R", "Rhoj"] - totals["S", "Rhoj"]
    change = -(diff["outside"] + diff["unassigned"]) / diff["region"]
    check(
        diff["region"] < diff["all_q20"] < 0
        and 0 < change < 1
        and diff["outside"] > 0
        and diff["unassigned"] > 0,
        "Whole-section offset",
    )
    return {
        "PORTION_IN": fmt(diff["region"], 1, True),
        "PORTION_OUT": fmt(diff["outside"], 1, True),
        "PORTION_NONE": fmt(diff["unassigned"], 1, True),
        "PORTION_ALL": fmt(diff["all_q20"], 1, True),
        "OFFSET": f"{change:.0%}",
    }


def render(root, standalone=False):
    proof, old, inputs, sources = checked(root)
    a = display(root, "scopes").set_index(["side", "scope", "gene"], verify_integrity=True)
    b = display(root, "block_sensitivity").set_index(["scope", "gene"], verify_integrity=True)
    meta = display(root, "agreement")
    skin, chart = skin_context(root)
    states, totals = state_tables(root)
    for v in a.itertuples():
        if v.denominator > 0:
            check(
                np.isclose(v.cpm, v.molecules * 1e6 / v.denominator)
                and np.isclose(v.cpm, 100 * v.per10k),
                "RNA units",
            )
    for side in "SR":
        for g in GENES:
            for key in ("denominator", "molecules"):
                check(
                    a.loc[side, "assigned", g][key] + a.loc[side, "unassigned", g][key]
                    == a.loc[side, "all_q20", g][key],
                    "Q20 reconciliation",
                )

    def count(k, side="R", field="molecules", g="Rhoj"):
        return a.loc[side, k, g][field]

    def share(k, d, side="R"):
        return f"{count(k, side) / count(d, side):.1%}"

    def pair(k, field="cpm", g="Rhoj", decimals=0):
        return " → ".join(fmt(count(k, s, field, g), decimals) for s in "SR")

    def interval(g):
        v = b.loc["intersection", g]
        return f"{v.low:.3f}–{v.high:.3f}"

    def stats(scope):
        return [fmt(z, 1, True) for z in totals[scope, "Rhoj"]]

    main, matched = stats("profile"), stats("intersection")
    q = old["modules"]
    profile = q["module_contrasts"]
    assoc = q["module_association"]
    check(
        not profile["empirical_below_05"]
        and not assoc["empirical_below_05"]
        and not profile["old_decisions_changed"]
        and not assoc["old_decisions_changed"],
        "Changed module benchmark",
    )
    payload = {
        "genes": GENES,
        "panels": PANELS,
        "version": sources[(DIR / "verify.json").as_posix()],
        "history": sources[(DIR / "history.json").as_posix()],
        "portability": sources[(DIR / "portability.json").as_posix()],
        "scopes": records(a.reset_index()),
        "intervals": records(b.reset_index()),
        "skin": chart,
        "files": make_downloads(root, sources),
    }
    data = pack(payload)
    # Keep all embedded measurement bytes identical even when navigation links differ.
    digest = hashlib.sha256(data.encode()).hexdigest()
    nav = (
        '<a href="yummer.html#gt">Tumor and wound study ↗</a><a href="yummer.html#gt-skin">Single-cell atlas ↗</a>'
        if standalone
        else '<a href="cdc42_rhoj.html">All 15 Xenium sections ↗</a><a href="#gt">GTPase study ↓</a>'
        '<a href="#gt-skin">Single-cell atlas ↓</a>'
    )
    name = "h2" if standalone else "h3"
    values = {
        "NAV": nav,
        "HEADING": name,
        "VERSION": digest,
        "DATA": data,
        "FILES": str(len(FILES)),
        "WORKTREE": old["worktree"][:7],
        "FOCUSED": old["mouse"][:7],
        "MERGE": old["merge"][:7],
        "FIRST": fmt(proof["aligned_cells"], 0),
        "TIGHT": pair("intersection", "cells"),
        "NCELLS": fmt(count("intersection", "S", "cells"), 0),
        "RCELLS": fmt(count("intersection", "R", "cells"), 0),
        "RHOJ": pair("intersection"),
        "CDC42": pair("intersection", g="Cdc42", decimals=1),
        "R_FOLD": fmt(b.loc["intersection", "Rhoj"].fold, 3),
        "C_FOLD": fmt(b.loc["intersection", "Cdc42"].fold, 3),
        "R_CI": interval("Rhoj"),
        "C_CI": interval("Cdc42"),
        "EFFECT": fmt(b.loc["intersection", "Cdc42ep4"].fold),
        "PAK": fmt(b.loc["intersection", "Pak1"].fold),
        "DISTAL": fmt(b.loc["far_intersection", "Cdc42"].fold, 3),
        "GATE": pair("gate"),
        "PROFILE": pair("profile"),
        "P_S": share("unassigned", "all_q20", "S"),
        "P_R": share("unassigned", "all_q20"),
        "WHOLE": fmt(count("all_q20", "R", "cpm") / count("all_q20", "S", "cpm")),
        "ASSIGNED": fmt(b.loc["assigned", "Rhoj"].fold),
        "REGION": fmt(b.loc["region", "Rhoj"].fold),
        "MASS_T": share("profile", "eligible"),
        "MASS_F": share("stromal_profile", "eligible"),
        "MASS_E": share("endothelial_gate", "region"),
        "MASS_G": share("gate", "region"),
        "FB": pair("stromal_profile"),
        "FB_REGION": pair("stromal_profile_region"),
        "FB_BOTH": pair("stromal_both"),
        "FB_GATE": pair("stromal_gate"),
        "FB_MASS": fmt(count("stromal_profile"), 0),
        "FB_OUT": fmt(count("stromal_profile_outside"), 0),
        "FB_PCT": share("stromal_profile_outside", "stromal_profile"),
        "FB_FULL": fmt(b.loc["stromal_profile", "Rhoj"].fold),
        "FB_IN": fmt(b.loc["stromal_profile_region", "Rhoj"].fold),
        "FB_RANGE": f"{b.loc['stromal_profile_region', 'Rhoj'].low:.2f}–{b.loc['stromal_profile_region', 'Rhoj'].high:.2f}",
        **contributions(a),
        "OMITTED": fmt(count("outside"), 0),
        "SUPPORTED": fmt(count("outside_supported"), 0),
        "STATE": states,
        "PROFILE_WITHIN": main[0],
        "PROFILE_MIX": main[1],
        "PROFILE_TOTAL": main[2],
        "WITHIN": matched[0],
        "MIX": matched[1],
        "TOTAL": matched[2],
        "MATCH": agreement_tables(a, b, meta),
        **detection_table(root, a),
        "FOXC2": fmt(b.loc["intersection", "Foxc2"].fold),
        "IGF": pair("intersection", g="Igf2bp1", decimals=2),
        "IGF_N": pair("intersection", field="molecules", g="Igf2bp1"),
        "IGF_OMIT": "–".join(
            fmt(b.loc["intersection", "Igf2bp1"][v], 1) for v in ("omit_low", "omit_high")
        ),
        **molecular_tables(root),
        **spatial_tables(root),
        **skin,
        "OLD_N": fmt(profile["original"], 0),
        "OLD_A": fmt(assoc["original"], 0),
        "NEW_A": fmt(assoc["retained"], 0),
        "BAD_N": str(profile["old_above_one"]),
        "BAD_A": str(assoc["old_above_one"]),
        "MIN_N": fmt(profile["min_adjusted_empirical"], 6),
        "MIN_A": fmt(assoc["min_adjusted_empirical"], 6),
        "RUN": escape(inputs["run_name"]),
        "SOURCE": " ".join(f'<a href="../{k}">{escape(v)}</a>' for k, v in SOURCES.items()),
    }
    template = (HERE / "reconciliation.html").read_text()
    result = re.sub(r"@@XR_([A-Z0-9_]+)@@", lambda m: values[m[1]], template)
    check("@@XR_" not in result, "unexpanded token")
    # Include the atlas template, assets and browser probe in an isolated rebuild.
    # Both render paths must agree on the entire list of deterministic inputs.
    for key in (*ATLAS_FILES, *SOURCES):
        value = sha(root / key)
        check(sources.setdefault(key, value) == value, "changed atlas source " + key)
    return result, sources, digest


def include(root, signatures, labels):
    html, sources, digest = render(root)
    proof = read(root / RECEIPT)
    check(
        proof["status"] == "verified"
        and proof["sources"] == sources
        and proof["payload_sha256"] == digest
        and proof["report_sha256"] == sha(root / STANDALONE)
        and read(root / DIR / "verify.json")["prior_sha256"]
        == sha(root / "results/yummer/gtpase/verify.json"),
        "rebuild the 15-section report or check GTPase release",
    )
    for path, checksum in sources.items():
        check(signatures.setdefault(path, checksum) == checksum, "source collision")
    # As with yummer_report.json, the browser receipt is regenerated on replay.
    # Its retry log and PNG hashes are checked separately from the HTML source hashes.
    signatures[STANDALONE] = proof["report_sha256"]
    labels["XR_BODY"] = html
