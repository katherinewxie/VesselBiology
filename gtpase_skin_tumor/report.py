"""Build the 15-section HTML from signed aggregate tables, then test before installation."""

from __future__ import annotations

import argparse
import os
import re
import tempfile
from html import escape
from pathlib import Path

import numpy as np

from reporting import reconciliation as xr

if __package__:
    from . import browser_check
else:
    import browser_check

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEST = ROOT / xr.STANDALONE
PLOTLY = ROOT / "reporting/vendor/plotly-basic-2.35.2.min.js"
S, R = "yummer_tumor", "yummer_resistance"
TYPES = [
    "Tumor",
    "Endothelial",
    "Mural",
    "Fibroblast",
    "Myeloid",
    "T / NK",
    "Mast",
    "Epidermis",
    "Keratinocyte",
    "Hair follicle",
    "Sebocyte",
    "Adipocyte",
    "Muscle",
]
PAIR = "Yummer1.7 resistant / sensitive"


def read(name):
    return xr.display(ROOT, name)


def limits(v, d=0):
    return xr.fmt(min(v), d) + "–" + xr.fmt(max(v), d)


def map_tiles(q):
    bins = read("map_bins")
    maps = {}
    for row in q.itertuples():
        m = bins[bins.region == row.region]
        xr.check(m.bx.min() == m.by.min() == 0 and m.total.sum() > 0, "Map origin")
        maps[row.region] = {
            name: m[k].astype(int).tolist()
            for name, k in zip("xytcr", ("bx", "by", "total", "Cdc42", "Rhoj"), strict=True)
        }
    return maps


def robust_rows():
    t = read("robustness").set_index(["check", "region", "gene"], verify_integrity=True)
    out = []
    for label, key, col in (
        ("All tumor profile calls", "tumor cells", "cpm"),
        ("Nuclear transcripts only", "tumor cells", "nuc_cpm"),
        ("Posterior ≥0.999", "tumor cells, posterior >= 0.999", "cpm"),
        (
            ">30 µm from stromal and EC centers",
            "tumor cells > 30 um from stromal/endothelial centroids",
            "cpm",
        ),
        ("Omit vendor clusters 7 and 9 in S only", "tumor cells without vendor clusters 7 and 9", "cpm"),
        ("Range over nine tiles per section", "tumor cells, range over 9 equal-count tiles", "note"),
    ):
        row = [label]
        for g in ("Rhoj", "Cdc42"):
            for region in (S, R):
                k = "tumor cells" if region == R and key.endswith("7 and 9") else key
                value = t.loc[(k, region, g), col]
                row.append(value.replace("-", "–") if col == "note" else xr.fmt(value, 1))
        out.append(row)
    return out


def paired_z(frame, keys, label, suffix):
    # Keep the unrestricted and restricted scores from the same molecular comparison.
    other = frame[frame.variant == label].set_index(keys, verify_integrity=True)
    main = frame[frame.variant == "all cells"].copy()
    xr.check(not main.duplicated(keys).any(), "Duplicate comparison")
    return main.join(other[["z", "log2fc"]].add_suffix(suffix), on=keys, validate="one_to_one")


def evidence():
    q = read("sections")
    t = q.set_index("region", verify_integrity=True)
    a = t[t.tier == "A"]
    skin = t[t.tier == "B"].index
    xr.check(
        q.tier.value_counts().to_dict() == {"A": 7, "B": 4, "C": 4}
        and a.group.ne("Skin").all()
        and t.loc[skin, "group"].eq("Skin").all(),
        "Quality tiers",
    )
    lab = t.label.to_dict()
    lineages = read("lineages")
    l = lineages.set_index(["region", "type", "gene"], verify_integrity=True)
    within = read("within")
    ec = within[(within.gene == "Rhoj") & (within.num == "Endothelial") & (within.den == "Tumor")]
    my = within[(within.gene == "Cdc42") & (within.num == "Myeloid") & (within.den == "Tumor")]
    fb = within[(within.gene == "Rhoj") & (within.num == "Fibroblast") & (within.den == "Epidermis")]
    xr.check(
        len(ec) == 7
        and ec.lo.gt(1).all()
        and my.lo.gt(1).sum() == 6
        and len(fb) == 4
        and fb.lo.gt(1).all(),
        "Lineage contrasts",
    )
    states = read("states")
    st = states[
        states.tier.eq("A")
        & states.type.isin(TYPES)
        & states.state.ne("Unassigned")
        & states.parent_n.gt(0)
    ]
    art = st[(st.gene == "Cdc42") & (st.state == "Arterial / Notch-high")]
    xr.check(
        sorted(art.n) == [1, 3, 10] and art.vs_type_lo.lt(0).all() and art.vs_type_hi.gt(0).all(),
        "Arterial counting support",
    )
    crest = st[(st.gene == "Rhoj") & (st.type == "Tumor") & (st.state == "Neural crest-like")].set_index(
        "region"
    )
    m = paired_z(read("module_contrasts"), ["contrast", "type", "module"], "depth matched", "_depth")
    assoc = paired_z(
        read("module_association"), ["region", "type", "gene", "module"], "away from stroma", "_far"
    )
    contrast = read("contrasts")
    ct = contrast[contrast.type == "Tumor"].set_index(["contrast", "gene"], verify_integrity=True)
    hyp = assoc[
        (assoc.type == "Tumor") & (assoc.gene == "Rhoj") & (assoc.module == "Hallmark: Hypoxia")
    ].set_index("region")
    xr.check(
        len(hyp) == len(crest) == 7
        and (hyp.log2fc > 0).sum() == 4
        and (hyp.loc[S, "log2fc"] < 0 < hyp.loc[R, "log2fc"]),
        "Show all seven directions",
    )
    hrows = []
    for name in a.index:
        e = crest.loc[name]
        d = hyp.loc[name]
        hrows.append(
            [
                lab[name],
                f"{e.n:,} / {e.parent_n:,}",
                f"{e.vs_type:+.2f} ({e.vs_type_lo:+.2f} to {e.vs_type_hi:+.2f})",
                f"{int(d.cells_pos):,} / {int(d.cells_neg):,}",
                f"{d.log2fc:+.3f}",
                xr.fmt(d.log2fc_far, 3, True) if np.isfinite(d.log2fc_far) else "—",
            ]
        )
    yard = m[(m.contrast == "B16 control A / control B") & (m.type == "Tumor")].z.abs()
    xr.check(len(yard) == m.module.nunique() == 43, "B16 comparison set")
    m1 = m[m.type == "Tumor"]
    large = m1.assign(large=m1.z.abs() > 3).groupby("contrast").large.sum()
    ifn = m[(m.contrast == PAIR) & (m.module == "Hallmark: Interferon gamma response")]
    tip = assoc[
        (assoc.region == R)
        & (assoc.type == "Tumor")
        & (assoc.gene == "Rhoj")
        & (assoc.module == "Tip-cell and sprouting")
    ].iloc[0]
    xr.check(
        len(ifn) == 6 and ifn.log2fc.gt(0).all() and tip.log2fc > tip.log2fc_far > 0, "Module directions"
    )
    zc = float(np.percentile(yard, 95))
    bg = read("background")
    bg["ppm"] = bg.genomic * 1e6 / bg.assigned
    corr = read("quality_correlation").set_index("gene")
    co = read("codetection")
    co = co[co.type.eq("Tumor") & co.expected.gt(20)]
    b16 = a[a.group == "B16"].index

    def series(names, kind):
        return [l.loc[x, kind, "Rhoj"].cpm for x in names]

    titles = {
        "EN": limits(ec.ratio, 1),
        "MY": limits(my[my.lo > 1].ratio, 1),
        "YUMM": limits(series(a[a.group == "YUMM"].index, "Tumor")),
        "B16": limits(series(b16, "Tumor")),
        "SK_F": limits(series(skin, "Fibroblast")),
        "SK_E": limits(series(skin, "Epidermis")),
        "EC": limits(
            st[(st.type == "Endothelial") & (st.state == "Tip / sprouting") & (st.gene == "Rhoj")].cpm
        ),
        "MURAL": limits(st[(st.type == "Mural") & (st.gene == "Rhoj")].cpm),
        "YS": xr.fmt(l.loc[S, "Tumor", "Rhoj"].cpm, 0),
        "YR": xr.fmt(l.loc[R, "Tumor", "Rhoj"].cpm, 0),
        "YPCT": f"{ct.loc[PAIR, 'Rhoj'].more_extreme:.0%}",
        "DFOLD": f"{2 ** ct.loc[PAIR, 'Rhoj'].log2fc_depth:.3f}",
        "B16C": f"{2 ** ct.loc['B16 control A / control B', 'Cdc42'].log2fc:.2f}",
        "YUMMC": f"{2 ** ct.loc['Yumm1.7 ARN22089 / control', 'Cdc42'].log2fc:.2f}",
        "ZPCT": f"{ct.loc['Yumm1.7 ARN22089 / control', 'Cdc42'].more_extreme:.0%}",
        "RANGE": limits(q.median_tx),
        "DNA": limits(bg[bg.type == "Artifact"].ppm),
        "BG": limits(bg[bg.type == "Tumor"].ppm),
        "ART": f"{t.loc['b16_21225_5e_3', 'artifact_frac']:.0%}",
        "RHOC": xr.fmt(corr.loc["Cdc42", "rho_section"], 3),
        "RHOR": xr.fmt(corr.loc["Rhoj", "rho_section"], 3),
        "PC": xr.fmt(corr.loc["Cdc42", "p_section"], 3),
        "PR": xr.fmt(corr.loc["Rhoj", "p_section"], 3),
        "RFIB": xr.fmt(t.loc[R, "Rhoj_rho_Fibroblast"]),
        "RTUM": xr.fmt(t.loc[R, "Rhoj_rho_Tumor"]),
        "CVR": f"{t.loc[R, 'Rhoj_cv']:.0%}",
        "CVC": f"{t.loc[R, 'Cdc42_cv']:.0%}",
        "NCO": str(len(co)),
        "CO": limits(co.both / co.expected, 2),
        "ZC": xr.fmt(zc, 1),
        "ZMAX": xr.fmt(yard.max(), 1),
        "CCTRL": str(large["B16 control A / control B"]),
        "ACOUNT": str(large["B16 ARN22089 / control A"]),
        "BCOUNT": str(large["B16 ARN22089 / control B"]),
        "YCOUNT": str(large["Yumm1.7 ARN22089 / control"]),
        "IFN": limits(2**ifn.log2fc, 2),
        "TIP": xr.fmt(tip.log2fc, 3, True),
        "TIP_FAR": xr.fmt(tip.log2fc_far, 3, True),
        "HYP": xr.table(
            "Seven melanoma sections. State ratios and positive / negative cell comparisons use different reference groups.",
            [
                "Section",
                "State / parent counts",
                "Neural crest log₂ (95%)",
                "Rhoj+ / − cells",
                "Hypoxia log₂",
                "Away log₂",
            ],
            hrows,
        ),
        "ARTERIAL": xr.table(
            "Arterial / Notch-high Cdc42 compared with all endothelial profile calls in the section.",
            ["Section", "Cells", "Counts", "Parent counts", "Log₂ ratio", "95% counting interval"],
            [
                [
                    lab[u.region],
                    u.cells,
                    u.n,
                    u.parent_n,
                    xr.fmt(u.vs_type),
                    xr.fmt(u.vs_type_lo) + " to " + xr.fmt(u.vs_type_hi),
                ]
                for u in art.itertuples()
            ],
        ),
    }
    data = {
        "states": xr.records(st),
        "modcon": xr.records(m),
        "modass": xr.records(assoc),
        "modules": m.module.unique().tolist(),
        "stypes": [k for k in TYPES if k in set(st.type)],
        "mtypes": sorted(set(assoc.type)),
        "zc": zc,
        "sections": xr.records(q),
        "lineages": xr.records(lineages[lineages.type.isin(TYPES) & ~lineages.qc_only]),
        "contrasts": xr.records(contrast),
        "within": xr.records(within),
        "depth": xr.records(read("depth").query("type=='Tumor' and tier=='A'")),
        "distance": xr.records(read("vessel_distance")),
        "validation": xr.records(read("typing_validation")),
        "robust": robust_rows(),
        "maps": map_tiles(q),
        "types": TYPES,
        "ctypes": [k for k in TYPES if k in set(contrast.type)],
    }
    return titles, data


def render():
    compare, sources, digest = xr.render(ROOT, standalone=True)
    xr.check(
        xr.sha(PLOTLY) == "138c2e81014b979dc00867a93da55b7605a17495ee78dd7afb433b7f021dfcfa", "Plotly"
    )
    labels, data = evidence()
    labels.update(
        COMPARE=compare,
        DATA=xr.pack(data),
        STYLE=(HERE / "style.css").read_text() + "\n" + (xr.HERE / "reconciliation.css").read_text(),
        SCRIPT=(xr.HERE / "reconciliation.js").read_text(),
        PLOTS=(HERE / "plots.js").read_text(),
        LICENSE=escape((PLOTLY.parent / "LICENSE.plotly").read_text()),
        PLOTLY=PLOTLY.read_text().replace("</script", "<\\/script"),
    )
    template = (HERE / "page.html").read_text()
    tokens = set(re.findall(r"@@([A-Z0-9_]+)@@", template))
    xr.check(set(labels) == tokens, "Unknown or unused values " + str(tokens ^ set(labels)))
    doc = re.sub(r"@@([A-Z0-9_]+)@@", lambda m: labels[m[1]], template)
    xr.check(not re.search(r"@@[A-Z0-9_]+@@", doc) and "NaN" not in xr.pack(data), "Unresolved content")
    return doc.encode(), sources, digest


def build(check=False, full=True):
    os.umask(0o077)
    raw, sources, payload = render()
    if check:
        xr.check(DEST.read_bytes() == raw, "Current 15-section report differs")
        candidate = DEST
    else:
        if DEST.exists():
            xr.check(
                b"Cdc42 and Rhoj in mouse melanoma and skin" in DEST.read_bytes()[:1400],
                "Unexpected destination document",
            )
        with tempfile.NamedTemporaryFile(dir=DEST.parent, suffix=".html", delete=False) as f:
            f.write(raw)
            candidate = Path(f.name)
    try:
        receipt = browser_check.check(candidate, payload, sources, full)
        xr.check(
            candidate.read_bytes() == raw and all(xr.sha(ROOT / p) == h for p, h in sources.items()),
            "Source or report changed during browser audit",
        )
        if not check:
            os.replace(candidate, DEST)
        browser_check.save(receipt)
        print("Verified", xr.STANDALONE, len(raw), receipt["report_sha256"], flush=True)
    finally:
        if candidate != DEST:
            candidate.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    build(args.check, not args.quick)
