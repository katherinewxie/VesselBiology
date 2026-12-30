"""Audited YUMMER contrasts and segmentation viewer for the combined report."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import math
import zlib
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from . import matched
    from .findings import finding, plot, table
    from .recover_mouse import (
        CROSS,
        EXPORT,
        HIGH_RES,
        MANIFEST,
        SOURCE,
        read_dapi,
        require,
        verify,
    )
else:
    import matched
    from findings import finding, plot, table
    from recover_mouse import (
        CROSS,
        EXPORT,
        HIGH_RES,
        MANIFEST,
        SOURCE,
        read_dapi,
        require,
        verify,
    )

CONTEXT = "YUMMER1.7 · One section per response label"
LABELS = ("Sensitive", "Resistant")
SAMPLES = matched.SAMPLES
BANDS = ("near", "middle", "outer", "distal")
METRICS = {
    "fraction": ("Division marker share", "Tumor-like cells with division markers (%)"),
    "dividing": ("Division marker density", "Tumor-like cells with division markers per mm²"),
    "population": ("Tumor-like cell density", "All tumor-like cells per mm²"),
    "joint": ("Division and interferon", "Tumor-like cells with both division and interferon markers per mm²"),
    "T": ("T-cell marker density", "T-cell marker sites per mm²"),
}
PV = EXPORT + "/perivascular/"
ASSETS = ("mouse.py", "mouse.js", "mouse.css", "mouse_probe.js", "recover_mouse.py")
PLANS = (
    "plan",
    "tumor/plan",
    "tumor/checks",
    "response/plan",
    "perivascular/plan",
    "perivascular/stains",
    "perivascular/mural/plan",
    "perivascular/endothelium/plan",
)


def inputs(root: Path) -> list[Path]:
    tables = json.loads((root / MANIFEST).read_text())["tables"]
    return [
        root / item
        for item in (
            SOURCE,
            MANIFEST,
            matched.RECORD,
            f"{HIGH_RES}/fields.json",
            *(f"{HIGH_RES}/{k}.zlib" for k in SAMPLES),
            *sorted(tables),
            *(f"reporting/{name}" for name in ASSETS),
            *(f"yummer/{name}.json" for name in PLANS),
            "yummer/views.py",
            "yummer/perivascular/stains.py",
            "yummer/perivascular/atlas.py",
            "yummer/tumor/measure.py",
            "yummer/tumor/pairs.py",
            "yummer/tumor/domains.py",
            "yummer/tumor/spatial.py",
            "yummer/core.py",
            "yummer/tiles.py",
        )
    ]


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def near(a, b, name):
    require(math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-10), name)


def one(records, **keys):
    selected = [row for row in records if all(row[k] == v for k, v in keys.items())]
    require(len(selected) == 1, f"expected one record for {keys}")
    return selected[0]


def unpack(sample, key, dtype="u1"):
    sha, value = sample["layers"][key]
    raw = zlib.decompress(base64.b64decode(value, validate=True))
    require(hashlib.sha256(raw).hexdigest() == sha, f"changed {sample['name']} {key}")
    return np.frombuffer(raw, dtype=dtype)


def tones(sample, key, width):
    values = unpack(sample, key)
    return np.column_stack((values & 15, values >> 4)).reshape(-1, width, width)


def png(pixels):
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def field_data(root, sample, keys, which, main, whole, matches):
    """Replay the archived tile, pixel and anchor counts before drawing any maps."""
    name = SAMPLES[which]
    require(sample["name"] == name and sample["angle"] == 90 * which, "map orientation")
    tiles = [dict(zip(keys, row, strict=True)) for row in sample["tiles"]]
    n = len(tiles)
    require(n == (242, 351)[which], "field count")
    code = unpack(sample, "codes", "<u2").reshape(n, 200, 200)
    profile = unpack(sample, "profiles", "<u4").reshape(-1, 8)
    region = unpack(sample, "region").reshape(n, 8, 8)
    inside = region & 1
    positive = code > 2
    ids = (code[positive] - 1) // 2
    added = (code[positive] & 1) == 0
    require(np.array_equal(np.bincount(ids)[1:], profile[:, 0]), "profile area")
    require(
        np.array_equal(
            np.bincount(ids[added], minlength=len(profile) + 1)[1:], profile[:, 2]
        ),
        "link area",
    )
    # Keep evidence classes, dropping the source IDs and absolute coordinates.
    classes = np.minimum(code, 2).astype("u1")
    classes[positive] = (
        3 + (profile[ids - 1, 1] > 1).astype("u1") + 2 * added.astype("u1")
    )
    area, wall = [(code > t).reshape(n, 8, 25, 8, 25).sum((2, 4)) for t in (0, 2)]
    by_origin = {(t["x_um"] // 200, t["y_um"] // 200): i for i, t in enumerate(tiles)}
    require(len(by_origin) == n, "duplicate field origin")
    x, y = profile[:, 3:5].T
    field = np.array(
        [by_origin[(a // 200, b // 200)] for a, b in zip(x, y, strict=True)]
    )
    v, u = y % 200, x % 200
    if which:
        v, u = 199 - u, v
    anchors = region[field, v // 25, u // 25]
    require(
        np.array_equal((code[field, v, u] - 1) // 2, np.arange(1, len(profile) + 1)),
        "profile anchors",
    )
    tile_checks = {
        "area": area.sum((1, 2)),
        "wall": wall.sum((1, 2)),
        "direct": ((classes == 3) | (classes == 4)).sum((1, 2)),
        "multi_wall": ((classes == 4) | (classes == 6)).sum((1, 2)),
        "unknown": (classes == 2).sum((1, 2)),
        "profiles": np.bincount(field, minlength=n),
        "multi": np.bincount(field[profile[:, 1] >= 2], minlength=n),
    }
    for key, values in tile_checks.items():
        require(np.array_equal(values, [t[key] for t in tiles]), f"{name} field {key}")
    for bit, scenario in ((0, "whole"), (1, "main"), (2, "panel_b"), (4, "inner100")):
        included = (region & bit) > 0 if bit else area > 0
        count = (anchors & bit) > 0 if bit else np.ones(len(anchors), bool)
        a, w = int(area[included].sum()), int(wall[included].sum())
        amounts = [
            int((profile[count, 1] >= threshold).sum()) for threshold in (1, 2, 4)
        ]
        require(
            [a, w, *amounts] == sample["roi"][str(bit)], f"{name} {scenario} region"
        )
        if bit:
            for key, val in zip(
                ("wall_pct", "profile_mm2", "multi_mm2", "four_mm2"),
                (100 * w / a, *(1e6 * i / a for i in amounts)),
                strict=True,
            ):
                near(main["domain", scenario, key][name], val, f"{scenario} {key}")
        else:
            for measure, val in (
                ("Wall coverage", 100 * w / a),
                ("All profiles", 1e6 * amounts[0] / a),
            ):
                near(one(whole, design="whole", measure=measure)[name], val, measure)

    # Retain the ≥4 source-cell threshold separately from the evidence class.
    four = np.zeros_like(positive)
    four[positive] = profile[ids - 1, 1] >= 4
    # Bits 0–3 are DAPI, 4–6 the evidence class and 7 the ≥4 cell flag.
    coarse, detail = tones(sample, "overview", 40), tones(sample, "detail", 200)
    presets = sample["presets"]
    require(len(set(presets)) == len(detail) == 5 and len(coarse) == n, "DAPI fields")
    field_bytes = read_dapi(root, name, n).copy()
    require(field_bytes.max() <= 15, "4-bit DAPI")
    require(np.array_equal(field_bytes[presets], detail), "DAPI field registration")
    field_bytes |= classes << 4
    field_bytes |= four.astype("u1") << 7
    packed = base64.b64encode(zlib.compress(field_bytes.tobytes(), 6)).decode("ascii")

    # The overviews share a fixed 8.6 × 3.2 mm frame. One overview pixel is
    # 5 × 5 µm. Highlight a wall hit at this scale even if only one pixel is positive.
    thumb = np.full((640, 1720, 3), [9, 23, 36], dtype="u1")
    live = (classes.reshape(n, 40, 5, 40, 5)).max((2, 4))
    scope = np.repeat(np.repeat(inside, 5, axis=1), 5, axis=2).astype(bool)
    palette = np.array(
        [[13 + 8 * i, 26 + 11 * i, 48 + 13 * i] for i in range(16)], dtype="u1"
    )
    image = palette[coarse]
    image[live == 3] = [255, 199, 84]
    image[live == 4] = [76, 246, 205]
    image[live >= 5] = [255, 103, 139]
    image[~scope] = (42 + 5 * coarse[~scope])[:, None]
    image[(~scope) & (live >= 3)] = [180, 187, 190]
    image[live == 0] = [9, 23, 36]
    cols, nrows = sample["bounds"]
    fields = []
    for j, tile in enumerate(tiles):
        col = tile["col"] + (43 - cols) // 2
        row = tile["row"] + (16 - nrows) // 2
        thumb[row * 40 : (row + 1) * 40, col * 40 : (col + 1) * 40] = image[j]
        fields.append(
            {
                "col": col,
                "row": row,
                "area": tile["area"],
                "wall": tile["wall"],
                "direct": tile["direct"],
                "multi": tile["multi_wall"],
                "four": int(four[j].sum()),
                "unknown": tile["unknown"],
                "profiles": tile["profiles"],
                "inside": int((inside[j] * area[j]).sum()),
            }
        )
    # Reuse each original component's anchor. A wall can cross the edge of a
    # patch without contributing a count there. Rotate only for display.
    for link in matches["pairs"]:
        j = link[which]
        mask = inside[j].repeat(25, axis=0).repeat(25, axis=1).astype(bool)
        support = profile[(field == j) & ((anchors & 1) > 0), 1]
        fields[j]["mask"] = np.packbits(inside[j], axis=1, bitorder="little").ravel().tolist()
        fields[j]["counts"] = [
            fields[j]["inside"], len(support), int((support >= 2).sum()), int((support >= 4).sum()),
            int((mask & positive[j]).sum()), int((mask & np.isin(classes[j], [4, 6])).sum()),
            int((mask & four[j]).sum()),
        ]
    initial = matches["pairs"][matches["start"]][which]
    preview = base64.b64encode(field_bytes[initial].tobytes()).decode("ascii")
    return {"fields": fields, "presets": presets, "packed": packed, "preview": preview}, png(thumb)


def verify_stains(stains):
    require(len(stains) == 2 and all(len(side) == 6 for side in stains), "stain pairs")
    for side in stains:
        for n, item in enumerate(side):
            require(item["mural"] == (n % 2 == 0), "mural marker stratum")
            require(
                sorted(item["channels"]) == ["boundary", "dapi", "mixed", "ribosomal"],
                "channels",
            )
            for key, value in {**item["channels"], "layer": item["layer"]}.items():
                with Image.open(
                    io.BytesIO(base64.b64decode(value, validate=True))
                ) as im:
                    require(
                        im.size == (144, 144) and im.mode == "L", "stain dimensions"
                    )
                    a = np.asarray(im)
                    if key == "layer":
                        require(
                            int((a == 3).sum()) == item["area"],
                            "highlighted profile area",
                        )
                    else:
                        require(np.ptp(a) > 0, "blank stain")


def distance_data(root, data):
    """Check numerators, denominators, plotted rates and equal-distance comparison."""
    table = rows(root / PV / "cells-per-area.tsv")
    chart = {}
    for key, (_, label) in METRICS.items():
        values = []
        for j, side in enumerate("SR"):
            series = []
            for band in ("all", *BANDS):
                record = one(
                    table, width="800", offset="0", side=side, metric=key, band=band
                )
                v, lo, hi, y, z = [
                    float(record[k]) for k in ("estimate", "lo", "hi", "y", "z")
                ]
                near(
                    v,
                    y / z * (100 if key == "fraction" else 1e6),
                    f"{key} {side} {band}",
                )
                require(lo <= v <= hi and int(record["valid"]) > 0, "spatial range")
                series.append([v, lo, hi, int(y), int(z), int(record["valid"])])
            for k in (3, 4):
                require(series[0][k] == sum(z[k] for z in series[1:]), "distance total")
            if key != "fraction":
                require(
                    series[0][4] == data["samples"][j]["roi"]["1"][0],
                    "distance denominator",
                )
            values.append(series)
        chart[key] = {"label": label, "values": values}
    summary = data["response"]["summary"]
    division = one(
        rows(root / PV / "wall-distance-contrasts.tsv"),
        group="tumor",
        marker="division",
        unit="pct",
    )
    rates = chart["fraction"]["values"]
    for j, side in enumerate("sr"):
        c = summary["cells"][SAMPLES[j]]
        require(
            data["pv"]["views"][j]["sums"]["segment"] == c["n"]
            and rates[j][0][4] == c["tumor"]
            and chart["joint"]["values"][j][0][3] == c["both"],
            "cell counts",
        )
        for i, band in enumerate(BANDS, 1):
            near(division[f"{side}_{band}"], rates[j][i][0], "division markers")
            require(
                rates[j][i][3] == chart["dividing"]["values"][j][i][3]
                == int(division[f"{side}_{band}_num"])
                and rates[j][i][4] == chart["population"]["values"][j][i][3]
                == int(division[f"{side}_{band}_den"]),
                "division counts by distance",
            )
        near(
            division[f"{side}_gradient"],
            rates[j][1][0] - rates[j][3][0],
            "near minus outer",
        )
    difference = sum(
        0.5 * sum(v[i][4] / v[0][4] for v in rates) * (rates[1][i][0] - rates[0][i][0])
        for i in range(1, 5)
    )
    near(difference, division["standard"], "standardized gap")
    near(rates[1][0][0] - rates[0][0][0], division["marginal"], "unadjusted gap")
    near(
        float(division["r_gradient"]) - float(division["s_gradient"]),
        division["gradient_change"],
        "gradient difference",
    )
    return chart, division


def vascular_counts(data, chart):
    """Cross-check the 100 µm RNA atlas against the geometry and cell ledgers."""
    sums = []
    for j, view in enumerate(data["pv"]["views"]):
        combined = dict(
            zip(
                data["pv"]["keys"],
                np.asarray(view["grid"]).sum(axis=0).tolist(),
                strict=True,
            )
        )
        require(combined == view["sums"], "perivascular atlas totals")
        roi = data["samples"][j]["roi"]["1"]
        require(
            [combined[k] for k in ("area", "wall", "profiles", "multi")] == roi[:4],
            "geometry in perivascular atlas",
        )
        require(0 <= combined["mural"] <= combined["multi"], "mural profile count")
        for k, metric in (
            ("cycle", "dividing"),
            ("tumor", "population"),
            ("joint", "joint"),
            ("T", "T"),
        ):
            require(combined[k] == chart[metric]["values"][j][0][3], "cell tally " + k)
        sums.append(combined)
    return sums


def expression_rows(root, ec):
    """Keep the endothelial and same-cell tumor analyses separate."""
    scope = rows(root / CROSS / "scopes.tsv")
    blocks = rows(root / CROSS / "block_sensitivity.tsv")
    calls = rows(root / CROSS / "agreement.tsv")
    cells = [
        int(
            one(calls, side=s, scope="whole", min_tx="0", marker="tumor")[
                "intersection"
            ]
        )
        for s in "SR"
    ]

    def estimate(gene, sensitive, resistant, fold, lo, hi):
        require(0 < lo < fold < hi and min(sensitive, resistant) > 0, f"{gene} spatial range")
        near(resistant / sensitive, fold, gene + " R/S expression ratio")
        return {"label": gene, "sensitive": sensitive, "resistant": resistant, "mean": fold, "lo": lo, "hi": hi}

    groups = {"tumor": [], "endothelium": []}
    for gene in ("Rhoj", "Cdc42"):
        r = one(blocks, scope="intersection", gene=gene)
        rates = []
        for j, side in enumerate("SR"):
            item = one(scope, side=side, scope="intersection", gene=gene)
            require(int(item["cells"]) == cells[j], "shared tumor cells")
            cpm = 1e6 * int(item["molecules"]) / int(item["denominator"])
            near(cpm, r["cpm_" + side.lower()], f"{gene} CPM")
            rates.append(cpm)
        require(r["draws"] == r["finite"] == "5000", "expression block draws")
        groups["tumor"].append(
            estimate(gene, *rates, float(r["fold"]), float(r["low"]), float(r["high"]))
        )
    for gene in ("Aplnr", "Apln", "Angpt2"):
        _, fold, lo, hi, s, r = next(item for item in ec if item[0] == gene)
        # The endothelial ledger is per 10,000. The shared tumor ledger is per million.
        groups["endothelium"].append(estimate(gene, 100 * s, 100 * r, fold, lo, hi))
    rho, cdc = groups["tumor"]
    receptor, ligand, angpt = groups["endothelium"]
    require(rho["hi"] < 1 and cdc["lo"] < 1 < cdc["hi"]
            and receptor["lo"] > 1 and max(ligand["hi"], angpt["hi"]) < 1, "expression directions")
    return cells, groups


def expression_figure(key, estimates, title, width, draws):
    table_id = "mu-rna" if key == "tumor" else "mu-ec"
    body = "".join(
        f'<tr><th scope="row"><i>{r["label"]}</i></th><td data-label="Sensitive">{r["sensitive"]:,.1f}</td>'
        f'<td data-label="Resistant">{r["resistant"]:,.1f}</td><td data-label="Ratio">{r["mean"]:.3f}×</td>'
        f'<td data-label="95% spatial range">{r["lo"]:.3f}–{r["hi"]:.3f}×</td></tr>'
        for r in estimates
    )
    return f"""<figure>
    <h3>{title}</h3>
    {plot("mu-" + key, title + ", resistant to sensitive RNA ratios and 95% spatial ranges")}
    <figcaption>Resistant divided by sensitive on a log scale. The 1× line indicates equal rates.
    Whiskers span the middle 95% of {draws:,} resamples of {width:,}&nbsp;µm blocks within each section.
    <details><summary>RNA rates and spatial ranges</summary>
    <div class="table-wrap"><table id="{table_id}" class="mu-rates">
    <caption>RNA molecules per million assigned genic molecules within this cell group</caption>
    <thead><tr><th scope="col">Gene</th><th scope="col">Sensitive</th><th scope="col">Resistant</th>
    <th scope="col">Ratio</th><th scope="col">95% spatial range</th></tr></thead><tbody>{body}</tbody></table></div>
    </details></figcaption></figure>"""


def expression_panels(stats, cells, groups):
    ec, tumor = groups["endothelium"], groups["tumor"]
    endothelium = finding(
        "mouse-endothelium", CONTEXT,
        "Endothelial cells show more <i>Aplnr</i> RNA in the resistant section",
        f"""Among candidate blood endothelial cells, the resistant section had
        <strong>{ec[0]["mean"]:.2f}× the <i>Aplnr</i> RNA rate</strong> of the sensitive section.
        The rates for <i>Apln</i> ({ec[1]["mean"]:.2f}×) and <i>Angpt2</i> ({ec[2]["mean"]:.2f}×) were lower.
        The comparison included {stats[0]["blood"]:,} sensitive and {stats[1]["blood"]:,} resistant cells.""",
        expression_figure("endothelium", ec, "RNA ratios in candidate blood endothelium", 1200, 3000),
        """All three spatial ranges exclude 1×. That shows consistency across resampled locations
        within these two sections. With one section per label, the data cannot estimate variation
        among animals or support a population significance test.""",
        """The receptor gene <i>Aplnr</i> and ligand gene <i>Apln</i> change in opposite directions.
        Measuring their proteins separately would help distinguish a shift in cell composition
        from altered signaling. RNA alone cannot establish receptor activation or vessel function.""",
        """<details><summary>Endothelial labels and RNA normalization</summary>
        <p>Method A classified candidate blood endothelial cells from RNA. Each segment with its
        center in the tumor-rich region contributed once. Rates divide the summed gene count by
        all genic counts in that population. The source rates per 10,000 are multiplied by 100 here.
        Assignment, RNA yield and changes in other abundant transcripts can affect this ratio.</p>
        <p><a href="../yummer/perivascular/endothelium/README.md">Cell definitions</a> ·
        <a href="../yummer/perivascular/endothelium/plan.json">Endothelial study plan</a> ·
        <a href="../yummer/perivascular/endothelium/robust.py">Spatial resampling</a> ·
        <a href="yummer.html">Archived measurements</a></p></details>""",
    )
    rho, cdc = tumor
    tumor_panel = finding(
        "mouse-rna", CONTEXT,
        "Tumor-like cells show less <i>Rhoj</i> RNA in the resistant section",
        f"""Two annotation rules agreed on <strong>{cells[0]:,} sensitive and {cells[1]:,} resistant</strong>
        tumor-like cells within their respective sections. In these cells the <i>Rhoj</i> rate
        was {rho["sensitive"]:.1f} versus {rho["resistant"]:.1f} per million genic molecules.
        The <i>Cdc42</i> rates were similar ({cdc["sensitive"]:.1f} versus {cdc["resistant"]:.1f}).""",
        expression_figure("tumor", tumor, "RNA ratios in tumor-like cells", 800, 5000),
        f"""The <i>Rhoj</i> ratio stayed below 1× across the central 95% of spatial resamples
        ({rho["lo"]:.3f}–{rho["hi"]:.3f}×). The <i>Cdc42</i> range included 1×.
        These ranges describe location sensitivity. The sections provide no animal-level test.""",
        """The difference is more pronounced for <i>Rhoj</i> than for <i>Cdc42</i> even when
        both annotation rules agree. This prioritizes <i>Rhoj</i> for validation in independent
        tumors. RNA abundance cannot establish GTPase activity or a mechanism of resistance.""",
        f"""<details id="gt-compare"><summary>How the two cell definitions were reconciled</summary>
        <p>The exclusive marker rule identified tumor-like cells inside the tumor-rich mask.
        A second classifier required at least 50 assigned transcripts and a posterior probability of
        at least 0.90. The comparison uses the intersection within each section. This narrower population
        differs from the population in the <a href="#mouse-biology">division analysis</a>.</p>
        <p>The <a href="cdc42_rhoj.html">15-section study</a> supplies additional context.
        The other sections provide no additional response replicates. The investigator labeled
        <code>yummer_tumor</code> sensitive and <code>yummer_resistance</code> resistant.</p>
        <p><a href="../gtpase_skin_tumor/README.md">Study design</a> ·
        <a href="../{CROSS}/agreement.tsv">Joint calls</a> · <a href="../{CROSS}/scopes.tsv">Cell groups and counts</a>
        · <a href="../{CROSS}/block_sensitivity.tsv">Spatial ranges</a> ·
        <a href="../reporting/recover_mouse.py">Table recovery</a></p></details>""",
    )
    return endothelium + tumor_panel


def maps(j, thumb, sample, initial):
    label = LABELS[j]
    return f"""
    <div class="mu-side">
      <div class="mu-sub"><strong>{label}</strong><span id="mu-patch{j}"></span></div>
      <div class="mu-atlas" id="mu-map{j}" role="group" tabindex="0" aria-label="{label} tissue overview. Select a field by clicking or using the arrow keys.">
        <img width="1720" height="640" src="data:image/png;base64,{thumb}" alt="{label} Method A wall overview. Color shows the RNA-defined tumor region and gray shows other tissue.">
        <span aria-hidden="true"></span>
      </div>
      <div class="mu-scale"><i style="width:11.6279%"></i>1 mm</div>
      <div class="mu-page">
        <button type="button" id="mu-prev{j}" aria-label="Previous {label.lower()} field">‹</button>
        <label>Field <input id="mu-number{j}" aria-label="{label} field number" type="number" value="{initial+1}"
          min="1" max="{len(sample['tiles'])}" step="1" inputmode="numeric"> of {len(sample['tiles'])}</label>
        <button type="button" id="mu-next{j}" aria-label="Next {label.lower()} field">›</button>
      </div>
      <div class="mu-pair">
        <div>DAPI<canvas id="mu-raw{j}" width="200" height="200" aria-label="{label} DAPI field"></canvas></div>
        <div id="mu-overlay{j}"><span>Method A</span><canvas id="mu-view{j}" width="200" height="200" aria-label="{label} wall overlay on the same DAPI field"></canvas></div>
      </div>
      <div class="mu-scale mu-half"><i style="width:25%"></i>50 µm</div>
      <div class="mu-read" id="mu-read{j}" aria-live="polite"></div>
    </div>"""


def matching_method(record, plans, main):
    values = np.asarray(record["values"])
    gaps = abs(values[:, 0] - values[:, 1])
    balance = []
    for j, (key, label) in enumerate(matched.FEATURES.items()):
        fraction = key in ("immune", "matrix")
        adj = 100 if fraction else 1
        unit = " pp" if fraction else ""
        limit = record["limits"][j] * adj
        mean = values[:, :, j].mean(axis=0) * adj
        balance.append((label, f"{limit:,.0f}{unit}", f"{adj * gaps[:, j].max():,.2f}{unit}",
                        *(f"{v:,.1f}" for v in mean)))
    selection = table(["Feature", "Allowed gap", "Largest gap", "Sensitive mean", "Resistant mean"], balance)
    eligible, blocks = record["eligible"], record["blocks"]
    area = [float(main["pairing", "rna", "profile_mm2"][n + "_mm2"]) for n in SAMPLES]
    mask = plans["tumor/plan"]
    spatial = mask["spatial"]
    n = len(record["pairs"])
    return f"""
<details id="mouse-matching">
<summary>How the patches were matched</summary>
<p><strong>1. Locate comparable tissue.</strong> A shared 12-gene RNA score defined tumor-rich tissue
in each section, including its local stroma. We split each section into nonoverlapping 200 × 200 µm
patches and kept those with at least 60% supported tumor-rich area (24,000 µm²) and at least one
cell in that area. This left {eligible[0]} sensitive and {eligible[1]} resistant patches.</p>
<p><strong>2. Apply all six limits.</strong> For every possible sensitive–resistant pair, we measured
the absolute gap on each feature below. A pair qualified only if every gap was within its limit.
The comparison used only the tumor-rich part of each patch. The last two columns average the
{n} selected patches on each side. “pp” means percentage points.</p>
{selection}
<p><strong>3. Assign one partner per patch.</strong> Of {eligible[0]*eligible[1]:,} possible links,
{record["admissible"]} passed all six limits. We chose the largest set with no patch used twice.
Among equally large sets, we minimized the total cost across pairs, where
<i>cost per pair</i> = Σ<sub>features</sub> (gap / allowed gap)².
A patch’s nearest neighbor can therefore go to another patch. No vessel measurement entered the assignment.</p>
<p><strong>4. Compare within pairs.</strong> The {n} pairs covered {area[0]:.3f} and {area[1]:.3f} mm²
of tumor-rich tissue across {blocks[0]} and {blocks[1]} distinct 800 µm blocks in the sensitive and
resistant sections, respectively. We computed a rate in each patch, subtracted sensitive from resistant
and gave each pair equal weight. Matching was an exploratory check added after the initial measurements.
The two sections are unpaired and have no common spatial coordinates.</p>
<h4>How each feature was calculated</h4>
<p>At {spatial["step_um"]} µm grid points we counted the 12 signature genes per 10,000 retained
assigned molecules within a {spatial["radius_um"]} µm radius. Eligible neighborhoods contained
≥{spatial["min_cells"]} cells, ≥{spatial["min_counts"]:,} retained molecules and ≥{spatial["min_genes"]}
signature genes. A common area-weighted split gave each section equal weight
(cutoff {record["threshold"]:.2f}). We removed small islands and filled small enclosed gaps.
This RNA boundary still needs histological validation.</p>
<p>Mean score and inward distance to the tumor-region edge used supported area as weight.
We counted cells by their centers and divided by the included area. The immune and matrix fractions
each used all included cells as the denominator. A positive cell needed ≥3 molecules spanning
≥2 genes in the corresponding marker set. RNA yield was the median assigned transcript count per cell.
Even after matching, the resistant patches averaged a higher immune fraction and lower RNA yield.</p>
<p><a href="../yummer/tumor/plan.json">Signature and region plan</a> ·
<a href="../yummer/tumor/domains.py">Region boundaries</a> ·
<a href="../yummer/tumor/spatial.py">Patch features</a> ·
<a href="../yummer/tumor/checks.json">Matching limits</a> ·
<a href="../yummer/tumor/pairs.py">Assignment code</a> ·
<a href="../reporting/matched.py">Replay checks</a> ·
<a href="yummer.html#ym-evidence">Original UCI analysis</a></p>
</details>"""


def signed(value, digits):
    return f"{value:+.{digits}f}".replace("-", "−") if value else f"{value:.{digits}f}"


def outcome_table(metrics):
    rows = []
    for group, label, unit, digits in ((matched.DENSITY_DISPLAY, "Profiles/mm²", "", 1),
                                       (matched.COVERAGE_DISPLAY, "Wall area", "%", 3)):
        for key, threshold in zip(group, ("all", "≥2 cells", "≥4 cells", "1–3 cells"), strict=True):
            row = metrics[key]
            rows.append((f"{label} · {threshold}", *(f"{x:.{digits}f}{unit}" for x in row["means"]),
                         signed(row["difference"], digits), signed(row["median"], digits),
                         f'{row["higher"]} / {row["tied"]} / {row["lower"]}'))
    results = table(["Measure", "Sensitive mean", "Resistant mean", "Mean Δ", "Median Δ", "R higher / tied / S higher"], rows)
    return f"""
<details id="mouse-measures"><summary>All paired results and how profiles were counted</summary>
<p>Δ is the resistant (R) value minus its sensitive (S) partner’s value. Each pair counts once.
Coverage differences are in percentage points. The ≥2 and ≥4 thresholds count candidate
endothelial cells supporting each connected two-dimensional wall profile. To obtain the 1–3 group,
we subtracted the ≥4 counts and areas from the totals in each patch before calculating rates.</p>
{results}
<p>We counted a profile once, in the patch containing its original anchor, the wall pixel
nearest its center of mass. Density equals this count divided by tumor-rich area in mm².
Coverage equals 100 × wall pixels / supported tumor-rich pixels, including uncertain locations
in the denominator. A wall can extend into a patch whose anchor count is zero. We kept the
original profiles intact when applying the tumor mask.</p>
<p><a href="../yummer/tumor/measure.py">Wall and anchor measurements</a> ·
<a href="../{EXPORT}/tumor/contrasts.tsv">Archived tumor contrasts</a></p></details>"""


def matching_checks(main, whole):
    rows = []
    for scenario, label in (
        ("rna", "All six features"),
        ("strict", "All limits 25% tighter"),
        ("rna_no_strip", "Exclude bright band"),
        ("composition", "Omit RNA yield"),
        ("no_strip", "Omit RNA yield and bright band"),
        ("density", "Edge, score and cell density"),
        ("signal", "Edge and tumor score"),
        ("location", "Edge distance alone"),
    ):
        entries = [main["pairing", scenario, m] for m in (*matched.DENSITY, "wall_pct")]
        n = int(float(entries[0]["pairs"]))
        for entry in entries:
            require(float(entry["pairs"]) == n, "common pairing support")
            near(float(entry[SAMPLES[1]]) - float(entry[SAMPLES[0]]),
                 entry["resistant_minus_sensitive"], "matching sensitivity")
        rows.append((label, n, *(signed(float(x["resistant_minus_sensitive"]), d)
                                 for x, d in zip(entries, (1, 1, 1, 3), strict=True))))
    checks = table(["Tumor patch rule", "Pairs", "All /mm²", "≥2 cells /mm²", "≥4 cells /mm²",
                    "Wall area (pp)"], rows)
    tissue = []
    for scenario in ("pairs", "technical"):
        row = one(whole, design=scenario, measure="All profiles")
        n = int(row[SAMPLES[0] + "_fields"])
        require(n == int(row[SAMPLES[1] + "_fields"]), "tissue pairs")
        tissue.append(f'<strong>{n} pairs</strong> ({float(row[SAMPLES[0]]):.1f} sensitive and '
                      f'{float(row[SAMPLES[1]]):.1f} resistant profiles/mm²)')
    return f"""
<details id="mouse-sensitivity"><summary>How the result changes under other matching rules</summary>
<p>The average density difference for all profiles stayed positive across these matching rules.
For profiles with ≥4 source cells, tightening every limit brought the difference close to zero.
Removing patches that touched a bright DAPI band or its 50 µm buffer reduced the wall coverage gap.
Each row repeats the assignment on the same two sections. Values are mean within-pair differences
(resistant minus sensitive). “pp” means percentage points.</p>
{checks}
<h4>Earlier matches across all supported tissue</h4>
<p>A separate analysis drew patches from the full tissue mask. It used distance to the tissue edge
(within 100 µm) and immune, matrix and epithelial fractions (each within 10 percentage points).
This yielded {tissue[0]}. Adding limits of 2,500 cells/mm² and 200 median transcripts per cell
left {tissue[1]}. These pairs used a different tissue definition and are outside the tumor-patch figure.</p>
<p>No cross-section pairs passed a separate similarity check on 4,946 other genes.
Matching six features leaves broader RNA and tissue differences unresolved.</p>
<p><a href="../yummer/tiles.py">Full-tissue assignment</a> ·
<a href="../{EXPORT}/whole/comparison.tsv">Full-tissue results</a> ·
<a href="yummer.html#ym-support">RNA similarity check</a></p></details>"""


def profile_panel(main, whole, sections, plans, atlas, record, metrics):
    n = len(record["pairs"])
    density, multi, four, small = (metrics[key] for key in matched.DENSITY_DISPLAY)
    wall, multi_wall = (metrics[key] for key in matched.COVERAGE[:2])
    require(small["difference"] > density["difference"] > multi["difference"] > 0 > four["difference"]
            and wall["difference"] > 0 > multi_wall["difference"], "paired directions")
    figure = f"""
<figure id="mouse-geometry">
<div class="figure-head"><h3>Within each matched pair</h3>
<div class="mu-choices">
<label>Measure <select id="mu-geometry">
<option value="density">Profiles per mm²</option><option value="area">Wall coverage (%)</option>
</select></label>
<label>Source cells <select id="mu-threshold">
<option value="0">All profiles</option><option value="1">≥2 cells</option><option value="2">≥4 cells</option>
<option value="3">1–3 cells</option>
</select></label></div></div>
<div class="mu-means" aria-live="polite">
<div><span><i></i>Sensitive mean</span><strong id="mu-sensitive"></strong></div>
<div><span><i></i>Resistant mean</span><strong id="mu-resistant"></strong></div>
<div><span>Mean difference (R − S)</span><strong id="mu-change"></strong></div></div>
{plot("mu-thresholds", "Sensitive and resistant patch values joined by pair, ordered by difference")}
<p id="mu-directions" aria-live="polite"></p>
<span id="mu-tied" hidden>■ Squares mark exact ties.</span>
<figcaption>Each line joins two 200 × 200 µm patches matched on six features, ordered by the
resistant minus sensitive difference. Rates use the tumor-rich area of each patch.
Select a point to see both patches or <a id="mu-show-maps" href="#mouse-maps">choose a pair in the tissue viewer</a>.</figcaption>
{outcome_table(metrics)}
</figure>"""
    choices = "".join(f'<option value="pair-{i}"{" selected" if i == record["start"] else ""}>Pair {i+1:02d} of {n}</option>'
                      for i in range(n))
    more = f"""
{matching_checks(main, whole)}
<figure class="mu-figure" id="mouse-maps">
<h3>Inspect the matched patches</h3>
<p class="figure-intro">Choose a pair to move both white squares. Pair {record["start"]+1:02d}
has the lowest matching cost and opens first. Turn on <strong>Mark all pairs</strong> to
select a match from either map. Other locations, arrow keys and field numbers open independent fields.</p>
  <div class="controls">
    <label>Patch pair or example<select id="mu-guide" disabled>
      <optgroup label="Matched tumor patches">{choices}</optgroup>
      <optgroup label="Independent examples">
      <option value="0">Median coverage</option>
      <option value="1">Low coverage · 10th percentile</option>
      <option value="2">High coverage · 90th percentile</option>
      <option value="3">Most added link area</option>
      <option value="4">Largest balancing weight</option>
      <option value="-1" disabled>Selected on map</option></optgroup>
    </select></label>
    <label>Detail overlay<select id="mu-layer">
      <option value="all">All wall profiles</option>
      <option value="direct">Direct evidence only</option>
      <option value="multi">≥2 source cells</option>
      <option value="four">≥4 source cells</option>
      <option value="small">1–3 source cells</option>
      <option value="mask">Wall mask alone</option>
    </select></label>
    <label class="mu-check"><input id="mu-mark" type="checkbox"> Mark all pairs</label>
    <label class="mu-check"><input id="mu-unknown" type="checkbox"> Show uncertain pixels</label>
    <label class="mu-check"><input id="mu-large" type="checkbox"> Enlarge details</label>
  </div>
  <p id="mu-selection" role="status"></p>
  <details id="mu-balance"><summary>Why these two patches matched</summary>
    <div class="table-wrap" id="mu-features"></div>
    <p>Each bar shows the gap as a share of its limit. A full bar reaches the maximum allowed
    difference. The matching cost is the sum of the six squared shares, calculated before rounding.
    Lower cost indicates closer agreement.
    <a href="#mouse-matching">See the assignment method</a>.</p>
  </details>
  <div class="mu-key">
    <span><i></i>Single cell</span><span><i></i>Multiple cells</span>
    <span><i></i>Inferred link</span><span><i></i>Uncertain</span>
  </div>
  <div id="mu-status" role="status"></div>
  <div id="mu-pair" class="mu-columns">{atlas}</div>
  <figcaption>Each white square spans 200 × 200 µm. The overviews highlight wall hits at 5 µm resolution.
  Color marks the tumor-rich region and gray marks the rest of the tissue. For matched patches, Method A
  shows only the tumor-rich portion and DAPI shows the full patch at 1 µm. The resistant overview
  and details are rotated 90° counterclockwise. The two sections have no spatial registration to each other.</figcaption>
  <p class="caption"><a href="#mouse-geometry">Return to the paired distribution</a></p>
</figure>
<details>
<summary>How the maps and independent examples were made</summary>
<p>The mouse panel measured {len(plans["plan"]["rule"]["core"])} of 10 core endothelial genes.
The <a href="../yummer/infer.py">mouse implementation of Method A</a> used a fixed RNA rule to identify
endothelial cells. The <a href="../src/arborst/geometry.py">geometry code</a> used supported cell
polygons on a 1 µm grid and allowed gaps up to 8 µm. The human atlas annotations used for the Stage I
comparison were unavailable for mouse tissue. Pink pixels bridge gaps. DAPI locates nuclei and provides
no independent endothelial labels.</p>
<p>The maps cover all {sum(len(s["tiles"]) for s in sections)} fields with tissue. Independent examples
use separately selected locations and show whole fields. The first three use nearly full squares closest
to the indicated percentiles of eligible whole-section coverage. DAPI uses 16 intensity levels per section,
clipped at the 1st and 99.5th percentiles. The <a href="../results/yummer_qc/fields.json">display record</a>
documents scaling and orientation. The original ten DAPI examples match pixel for pixel.
The overlay selector affects the details only.</p>
<p>See the <a href="../yummer/plan.json">mouse transfer plan</a>, <a href="../yummer/views.py">display encoder</a>,
<a href="../yummer/perivascular/stains.py">stain extraction</a> and
<a href="yummer.html#ym-maps">archived map with individual profiles</a>.</p>
</details>"""
    return finding(
        "mouse", CONTEXT,
        "Small wall profiles account for the density gap in matched patches",
        f"""The resistant patch had a higher predicted wall profile density in
        <strong>{density["higher"]} of {n} pairs</strong>. Mean density was
        <strong>{density["means"][0]:.1f}</strong> profiles/mm² in sensitive patches and
        <strong>{density["means"][1]:.1f}</strong> in resistant patches. For profiles with one to three supporting
        cells, the means were {small["means"][0]:.1f} and {small["means"][1]:.1f} per mm², respectively.""",
        f"""<p class="mu-method">The two sections are unmatched. We paired tumor-rich patches without reuse, using distance
        to the region edge, tumor score, cell density, immune and matrix marker fractions, and RNA yield.
        Vessel measurements played no role in matching.</p>
{matching_method(record, plans, main)}{figure}""",
        f"""Wall coverage, the study’s primary measure, averaged {wall["means"][0]:.3f}% in sensitive
        and {wall["means"][1]:.3f}% in resistant patches. It was higher on the resistant side in
        {wall["higher"]} of {n} pairs. For profiles with ≥2 cells the gap was
        {signed(multi_wall["difference"], 3)} percentage points. One section per label precludes
        a test of differences between animals.""",
        f"""For profiles supported by ≥4 cells, density averaged {four["means"][0]:.1f} per mm² in sensitive
        and {four["means"][1]:.1f} in resistant patches. A single vessel can produce several small profiles
        through sectioning or fragmented detection. These matches cannot establish more distinct vessels
        or a treatment effect. Independent vascular staining could test whether the profiles connect.""",
        more,
    )


def division_definitions(root, plans, rates, stats):
    """Describe the original RNA rules and reconcile the cell and molecule ledgers."""
    response = plans["response/plan"]
    gate = response["gates"]["tumor"]
    tumor = gate["genes"].split()
    division = response["modules"]["division"].split()
    region = plans["tumor/plan"]
    require(
        tumor == gate["anchor"].split() == region["positive"]
        and len(tumor) == len(division) == 12
        and len(set(tumor + division)) == 24
        and "Mki67" in division
        and gate["per10k"] == 60
        and set(response["gates"]) == {"tumor", "T", "NK", "B", "myeloid", "endothelial", "stromal"},
        "tumor and division marker rules",
    )
    folder = root / EXPORT / "response"
    effect = one(rows(folder / "effects.tsv"), group="tumor", marker="division")
    panel = {r["gene"]: r for r in rows(folder / "yummer_gene_counts.tsv")}
    require(set(tumor + division) <= panel.keys(), "assayed marker genes")
    counts = []
    for j, side in enumerate("sr"):
        s = stats[j]
        pct = rates[j][0][0]
        molecules = sum(int(panel[g][f"tumor_{side.upper()}_molecules"]) for g in division)
        near(molecules, effect[f"{side}_count"], "division RNA molecules")
        near(s["tumor"], effect[f"{side}_n"], "tumor-like cells")
        near(pct, effect[f"{side}_multiple_pct"], "division-positive cells")
        near(pct, 100 * s["cycle"] / s["tumor"], "division share")
        require(0 <= s["cycle"] <= s["tumor"] <= s["segment"], "cell subsets")
        counts.append((LABELS[j], f'{s["segment"]:,}', f'{s["tumor"]:,}', f'{s["cycle"]:,}', f"{pct:.1f}%"))

    def genes(names):
        return ", ".join(f"<i>{escape(name)}</i>" for name in names)

    headings = ("Section", "Cells in region", "Tumor-like", "Division-positive", "Share of tumor-like cells")
    return f"""
<section id="mu-definitions" aria-labelledby="mu-definitions-title">
<h3 id="mu-definitions-title">How cells were classified</h3>
<p>Xenium supplied the segmented cells, their centers and RNA counts. The investigator labeled each section
sensitive or resistant. The original YUMMER analysis assigned the tumor-like labels from RNA counts
without using pre-existing cell-type annotations.</p>
<div class="mu-columns">
  <div>
    <h4>1 · Tumor-like cells</h4>
    <p>The cell center had to fall in tumor-rich tissue. The cell needed
    <strong>at least 3 RNA molecules from at least 2 distinct melanoma panel genes</strong>.
    Together, the panel genes had to account for <strong>at least {gate["per10k"] / 100:g}%</strong> of the cell’s RNA assigned to genes
    ({gate["per10k"]} per 10,000).</p>
    <p>Cells that also met a T, NK, B, myeloid, endothelial or stromal rule counted as mixed.
    They were excluded from the tumor-like group. RNA alone cannot confirm malignancy.</p>
    <p class="mu-genes"><b>Melanoma panel · {len(tumor)} genes</b>{genes(tumor)}</p>
  </div>
  <div>
    <h4>2 · Division-positive subset</h4>
    <p>The YUMMER analysis plan specified the same cell-cycle panel for both sections.
    A tumor-like cell needed <strong>at least 3 RNA molecules in total from at least 2 distinct genes</strong>
    in this separate panel. No minimum RNA fraction applied.</p>
    <p>No single gene was required. Even three <i>Mki67</i> molecules alone were insufficient.
    The panel measures cell-cycle gene expression. It cannot confirm a mitosis or measure how often cells divide.</p>
    <p class="mu-genes"><b>Division panel · {len(division)} genes</b>{genes(division)}</p>
  </div>
</div>
<p>Within each band, division marker share = 100 × division-positive cells ÷ all tumor-like cells.
The table pools all distances in each tumor-rich region.</p>
{table(headings, counts)}
<details id="mu-annotation">
<summary>How the melanoma panel and tumor-rich region were defined</summary>
<p>The original analysis used high <i>Bmp2</i> and low <i>Ptprc</i> expression to identify candidate
melanoma clusters in six public mouse tumors (GSE208205). It selected genes enriched in those
clusters relative to immune cells and normal mouse skin (GSE129218). These references guided gene
selection. The cell labels came from each YUMMER cell’s own RNA.</p>
<p>To map tumor-rich tissue, the analysis pooled the melanoma panel’s RNA in disks of radius
{region["spatial"]["radius_um"]} µm on a {region["spatial"]["step_um"]} µm grid. It weighted both sections
equally to set a common cutoff for the panel’s share of local RNA. After removing small islands and
filling small gaps, it retained cells whose centers fell inside the high-scoring region for this comparison.</p>
<p><a href="../yummer/prepare.py">Xenium segmentation</a> ·
<a href="../yummer/tumor/matrices.py">Cell counts</a> ·
<a href="../yummer/tumor/discover.py">Gene selection</a> ·
<a href="../yummer/tumor/domains.py">Region mapping</a> ·
<a href="../yummer/response/plan.json">Gene panels</a> ·
<a href="../yummer/response/cells.py">Cell assignment</a> ·
<a href="../yummer/response/base.py">Lineage rules</a> ·
<a href="../yummer/perivascular/data.py">Division rule</a> ·
<a href="../{EXPORT}/response/effects.tsv">RNA measurements</a></p>
</details>
</section>"""


def division_panel(root, chart, gradient, stats, plans):
    metrics = "".join(
        f'<option value="{key}">{escape(value)}</option>'
        for key, (value, _) in METRICS.items()
    )
    rates = chart["fraction"]["values"]
    joint = [
        100 * v[0][3] / rates[j][0][4] for j, v in enumerate(chart["joint"]["values"])
    ]
    g = {
        key: float(value)
        for key, value in gradient.items()
        if key not in ("group", "marker", "unit")
    }
    conditional = rows(root / PV / "conditional-overlap.tsv")
    expected = []
    for j, side in enumerate("SR"):
        record = one(conditional, section=side, case="main", band="whole")
        expected.append(float(record["expect"]))
        require(int(record["N"]) == stats[j]["tumor"] and int(record["both"]) == stats[j]["joint"]
                and stats[j]["joint"] <= expected[j], "conditional joint detection")
        near(g[side.lower() + "_total"], rates[j][0][0], "overall division share")
    require(g["s_gradient"] > g["r_gradient"] > 0 and g["standard"] > 0, "division pattern")
    figure = f"""
<figure>
<div class="figure-head"><h3 id="mu-measure" aria-live="polite">{chart["fraction"]["label"]}</h3>
<label>Measure <select id="mu-metric">{metrics}</select></label></div>
{plot("mu-plot", "Sensitive and resistant tissue by distance to the nearest predicted wall")}
<figcaption>Distance runs from a cell center to the nearest wall pixel, including walls outside the tumor-rich region. Whiskers span the central 95% of spatial resamples within each section. The last resistant band contains only {rates[1][4][4]:,} tumor-like cells. Hover or use the table below for support.
<details><summary>Counts and spatial ranges for this measure</summary>
<div class="table-wrap" id="mu-support"></div>
</details></figcaption>
</figure>
{division_definitions(root, plans, rates, stats)}"""
    more = f"""
<details>
<summary>Distance adjustment, uncertainty and other measures</summary>
<p>Density uses the tissue area of each band in mm². For joint detection, the same tumor-like cell must
also have at least 3 RNA molecules across at least 2 of the 11 interferon-response genes.
T-cell marker sites include mixed calls. These measurements cannot establish drug exposure, perfusion or immune activity.</p>
<p>For each band, we averaged its share of tumor-like cells across the two sections. We used those weights for both sets of band percentages. The resistant minus sensitive difference in the near-to-outer decline was {g["gradient_change"]:.1f} points, with a spatial range of {g["change_lo"]:.1f} to {g["change_hi"]:.1f}. The archived analyses drew 800 µm blocks with replacement 3,000 times within each section. These ranges describe location sensitivity only.</p>
<p>At &gt;50–100 µm the densities of cells meeting the division rule were
{chart["dividing"]["values"][0][3][0]:,.0f} and {chart["dividing"]["values"][1][3][0]:,.0f} per mm² in sensitive and resistant tissue.
Across all bands, {joint[0]:.1f}% versus {joint[1]:.1f}% met both the division and interferon-response rules.
Neither count exceeded the expectation after accounting for wall distance, field, background RNA and cell area
({stats[0]["joint"]:,} vs {expected[0]:,.0f} and {stats[1]["joint"]:,} vs {expected[1]:,.0f}).</p>
<p><a href="../{PV}conditional-overlap.tsv">Joint detection</a> ·
<a href="../yummer/perivascular/coincidence.json">Conditional comparison</a> · <a href="../yummer/perivascular/tissue.py">Measure definitions</a> · <a href="../yummer/perivascular/plan.json">Distance plan</a> · <a href="../{PV}cells-per-area.tsv">Cell and area counts</a> · <a href="../{PV}wall-distance-contrasts.tsv">Spatial contrasts</a></p>
</details>"""
    return finding(
        "mouse-biology", CONTEXT,
        "Division markers persist farther from walls in resistant tissue",
        f"""Among tumor-like cells, <strong>{g["s_total"]:.1f}%</strong> in the sensitive section and
        <strong>{g["r_total"]:.1f}%</strong> in the resistant section met the division rule.
        At &gt;50–100 µm the shares were {g["s_outer"]:.1f}% and {g["r_outer"]:.1f}%.
        <a href="#mu-definitions">Cell labels and marker genes</a>""",
        figure,
        f"""From 0–25 to &gt;50–100 µm the percentage fell by {g["s_gradient"]:.1f} points in sensitive
        tissue and {g["r_gradient"]:.1f} in resistant tissue. Equalizing the distance distribution
        left a {g["standard"]:.1f}-point overall gap, compared with {g["marginal"]:.1f} points before adjustment.
        This is a comparison of two sections.""",
        """The distribution of distances to mapped walls explains little of the difference.
        Direct measurements of cell division and perfusion in independent animals could test whether
        this RNA pattern reflects proliferation away from functional vessels.""",
        more,
    )


def mural_panel(stats, plans):
    counts = [[x["mural"], x["multi"]] for x in stats]
    shares = [100 * n / total for n, total in counts]
    gate = plans["perivascular/mural/plan"]["gates"]["mural"]
    require(shares[0] > shares[1] and len(gate["genes"].split()) == 8, "mural evidence")
    figure = f"""<figure><h3>Multicell profiles with a mural neighbor</h3>
    {plot("mu-neighbors", "Percentage of multicell wall profiles with a mural-marker cell within 10 µm")}
    <figcaption>Each profile has at least two source cells. A neighbor counts when its center is
    within 10 µm of the predicted wall. One cell can be near several profiles.
    <a href="#mu-stains">Compare the registered stains</a>.</figcaption></figure>"""
    more = f"""
<details id="mu-stains" open>
<summary>Check individual profiles against four registered stains</summary>
<p>The twelve fields below show examples selected for size and tissue support among two- and three-cell profiles, with and without a nearby mural RNA signal. The outline marks one predicted wall per field. The mixed αSMA and vimentin stain cannot establish pericyte coverage.</p>
<div class="controls">
  <label>Focus channel<select id="mu-channel">
    <option value="dapi">DAPI</option><option value="mixed">αSMA + vimentin</option>
    <option value="boundary">ATP1A1 + CD45 + E-cadherin</option><option value="ribosomal">18S RNA</option>
  </select></label>
  <label>Example<select id="mu-case"><option value="0">1 of 3</option><option value="1">2 of 3</option><option value="2">3 of 3</option></select></label>
  <label class="mu-check"><input type="checkbox" id="mu-outline" checked> Wall outline</label>
</div>
<div class="mu-focus" id="mu-focus">
{"".join(f'<div><strong>{LABELS[n % 2]}</strong><br>Mural RNA {"+" if n < 2 else "−"}<canvas width="144" height="144" id="mu-stain{n}" aria-label="{LABELS[n % 2]} focus image, mural RNA {"detected" if n < 2 else "undetected"}"></canvas><div class="mu-scale"><i style="width:20.8333%"></i>30 µm</div><span id="mu-area{n}"></span></div>' for n in range(4))}
</div>
<p>Each square spans 144 µm. A plus sign indicates that a cell meeting the mural RNA rule has its center within 10 µm of the selected wall. The display clips each section and channel at its own 1st and 99.8th percentiles before square-root scaling. Compare location and shape within each image. Absolute intensities cannot be compared across sections.</p>
</details>
<details><summary>Mural RNA rule and profile eligibility</summary>
<p>Each wall profile has an anchor in the tumor-rich region. Candidate neighbors have a center in
that region and lack blood endothelial evidence under both studies’ rules. Cells needed at least
three molecules across two of eight marker genes, including at least one of {", ".join(gate["anchor"].split())},
and at least {gate["per10k"]} marker molecules per 10,000 assigned genic molecules.</p>
<p><a href="../yummer/perivascular/mural/plan.json">Marker rules</a> ·
<a href="../yummer/perivascular/atlas.py">Neighborhood counts</a> ·
<a href="../yummer/perivascular/stains.json">Stain plan</a> ·
<a href="yummer.html">Archived measurements</a></p></details>"""
    panel = finding(
        "mouse-mural", CONTEXT,
        "Fewer profiles have mural neighbors in resistant tissue",
        f"""A cell expressing mural markers lay within 10 µm of <strong>{counts[0][0]} of {counts[0][1]} profiles
        ({shares[0]:.1f}%)</strong> in sensitive tissue and <strong>{counts[1][0]} of {counts[1][1]}
        ({shares[1]:.1f}%)</strong> in resistant tissue. Both counts refer to multicell profiles in tumor-rich regions.""",
        figure,
        f"""The share was {shares[0]-shares[1]:.1f} percentage points lower in the resistant section.
        Profiles can share neighboring cells and come from the same section. The profile count
        cannot substitute for independent animals.""",
        """A smaller local pool of marker-positive cells could account for the difference.
        The mixed αSMA and vimentin stain leaves physical coverage unresolved. A pericyte-specific
        measurement would help distinguish cell proximity from vessel wrapping.""",
        more,
    )
    return panel, counts


def render(root: Path) -> str:
    data = verify(root)
    plans = {k: json.loads((root / f"yummer/{k}.json").read_text()) for k in PLANS}
    require(tuple(plans["plan"]["order"]) == SAMPLES, "label order")
    require(
        plans["response/plan"]["modules"] == data["response"]["programs"],
        "RNA programs",
    )
    require(
        plans["perivascular/plan"]["bands"] == [25, 50, 100]
        and 1200 in plans["perivascular/endothelium/plan"]["widths_um"]
        and plans["perivascular/plan"]["draws"]
        == plans["perivascular/stains"]["draws"]
        == plans["perivascular/endothelium/plan"]["draws"]
        == 3000,
        "spatial design",
    )
    require(len(plans["tumor/plan"]["positive"]) == 12, "tumor mask")
    whole = rows(root / EXPORT / "whole/comparison.tsv")
    main = {
        (o["family"], o["scenario"], o["metric"]): o
        for o in rows(root / EXPORT / "tumor/contrasts.tsv")
    }
    require(len(main) == 667, "tumor contrasts")
    chart, gradient = distance_data(root, data)
    stats = vascular_counts(data, chart)
    verify_stains(data["pv"]["stains"])
    cells, expression = expression_rows(root, data["pv"]["ec"])
    sections = data["samples"]
    record = matched.load(root, data, plans["tumor/checks"]["calipers"])
    opened = [
        field_data(root, s, data["keys"], j, main, whole, record) for j, s in enumerate(sections)
    ]
    initial = record["pairs"][record["start"]]
    atlas = "".join(maps(j, v[1], sections[j], initial[j]) for j, v in enumerate(opened))
    metrics = matched.outcomes(record, [v[0]["fields"] for v in opened], main)
    profiles = profile_panel(main, whole, sections, plans, atlas, record, metrics)
    division = division_panel(root, chart, gradient, stats, plans)
    mural, neighbors = mural_panel(stats, plans)
    packed = {
        "geometry": {
            "pairs": record["pairs"], "start": record["start"],
            "features": record["values"], "labels": list(matched.FEATURES.values()),
            "limits": record["limits"], "metrics": metrics,
            "density": matched.DENSITY_DISPLAY, "area": matched.COVERAGE_DISPLAY,
        },
        "mural": neighbors,
        "expression": expression,
        "samples": [v[0] for v in opened],
        "stains": data["pv"]["stains"],
        "chart": chart,
    }
    encoded = json.dumps(packed, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return f"""
<div id="mouse-study">
{profiles}
{division}
{mural}
{expression_panels(stats, cells, expression)}
<script id="mu-data" type="application/json">{encoded}</script>
<script>{(root / "reporting/mouse.js").read_text()}</script>
</div>"""
