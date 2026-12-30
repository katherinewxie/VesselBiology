"""Independent checks on labels, intersections, shared support, exports and directional claims."""

import os

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree
from scipy.spatial.distance import squareform

from arborst.common import readj, require, sha, tsv, writej

from ..core import CACHE, OUT, ROOT, check, hashes, raw
from .discover import LAB
from .domains import HERE, STEP, expand, read_masks, scores, second, support
from .equalize import combine
from .matrices import MAIN, PUBLIC, REF, SECOND, M, O, T
from .measure import load_wall
from .pairs import FEATURES, SCENARIOS
from .pilot_clusters import QC
from .spatial import DESIGNS, RATES, TARGETS
from .summary import read, summarize


def close(a, b, label):
    require(
        np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True), "Failed independent check of " + label
    )


def verify_inputs():
    base = readj(OUT / "verification.json")
    require(base["status"] == "verified", "Whole-section verification required")
    check(ROOT, base["scripts"])
    check(OUT, base["files"])
    refs = readj(O / "reference.json")
    for name in [*PUBLIC, SECOND, *MAIN]:
        d = readj(M / name / "receipt.json")
        require(
            d["code"] == sha(HERE / "matrices.py")
            and sha(M / name / "receipt.json") == refs["inputs"][name],
            "Source registration",
        )
        check(M / name, d["files"])
        if name in MAIN:
            check(CACHE / name, {"cells.parquet": d["source"]["cells.parquet"]})
            check(raw(name)[0], {"cell_feature_matrix.h5": d["source"]["cell_feature_matrix.h5"]})
        else:
            check(REF, d["source"])
    for record in refs["sources"]:
        for url, h in record.items():
            require(
                url.startswith("https://ftp.ncbi.nlm.nih.gov/geo/")
                and sha(REF / url.split("/")[-1]) == h,
                "GEO file mismatch",
            )
    require(
        refs["program"] == sha(HERE / "challenge.py")
        and refs["reference"] == sha(O / "reference.tsv")
        and refs["boundary"] == sha(O / "boundary.json"),
        "Challenge changed",
    )
    require(
        refs["candidates"] == readj(LAB / "public.json")
        and refs["candidates"]["hash"] == sha(LAB / "candidates.tsv"),
        "RNA screen changed",
    )
    q = readj(O / "boundary.json")
    require(
        q["status"] == "locked"
        and q["second"] == second()
        and sha(O / "localization.tsv") == q["localization"],
        "Boundaries changed",
    )
    for name in ["reference", SECOND, *MAIN]:
        receipt = readj(QC / name / "stats.json")
        for donor, value in receipt["input"].items():
            require(value == sha(M / donor / "receipt.json"), "Changed cluster reference")
    for h, mod in [("spatial", "spatial"), ("pairs", "pairs")]:
        proof = readj(O / (h + ".json"))
        require(
            proof["program" if h == "spatial" else "code"] == sha(HERE / (mod + ".py")),
            "Unexpected processor",
        )
        check(O, proof["exports" if h == "spatial" else "files"])
    return refs


def validate_program(name):
    f = O / name
    inputs = readj(O / "boundary.json")["inputs"][name]
    disk = readj(T / name / "windows.json")
    require(
        disk["data"] == sha(M / name / "receipt.json")
        and disk["candidates"] == sha(LAB / "candidates.tsv")
        and inputs["windows"] == sha(T / name / "windows.json"),
        "Disk inputs changed",
    )
    versions = {
        "measure": "measured",
        "molecule_audit": "molecules",
        "spread": "spread",
        "export": "export",
    }
    for module, key in versions.items():
        q = readj(f / (key + ".json"))
        require(q.get("program", q.get("code")) == sha(HERE / (module + ".py")), "Regenerate " + key)
    require(
        readj(f / "molecules.json")["raw"] == sha(raw(name)[0] / "transcripts.parquet"),
        "Raw transcript fingerprint",
    )
    export = readj(f / "export.json")
    check(f, export["files"])
    require(
        export["source"] == sha(OUT / name / "viewer/codes.zlib")
        and export["mask"] == sha(O / "boundary.json"),
        "Atlas mismatch",
    )
    rows = []
    for key in [
        "measured",
        "sensitivity",
        *([f"thin{i:02d}" for i in range(0, 20, 4)] if name == MAIN[0] else []),
    ]:
        q = readj(f / (key + ".json"))
        require(
            q["code"] == sha(HERE / "measure.py") and q["boundary"] == sha(O / "boundary.json"),
            "Recompute intersection",
        )
        check(f, q["exports"])
        check(T / name, q["cache"])
        for k, h in q["inputs"].items():
            folder = (OUT if k == "base" else CACHE) / name / k
            require(sha(folder / "receipt.json") == h, "Variant changed")
            check(folder, readj(folder / "receipt.json")["files"])
        if key.startswith("thin"):
            rows.append(pd.read_csv(f / (key + ".tsv"), sep="\t"))
    if rows:
        thinned = pd.concat(rows, ignore_index=True)
        require(thinned.variant.nunique() == 20 and len(thinned) == 120, "Incomplete original thinning")
        tsv(thinned, O / "previous_thinning.tsv")
    for key in ["molecules", "spread"]:
        q = readj(f / (key + ".json"))
        require(q.get("boundary", q.get("basis")) == sha(O / "boundary.json"), "Updated source domain")
        if key == "spread":
            require(
                q["plan"] == sha(HERE / "checks.json") and q["inputs"] == sha(f / "molecules.tsv"),
                "Spread source mismatch",
            )
        require(
            q["table" if key == "spread" else "ledger"] == sha(f / (key + ".tsv"))
            and q["tiles"] == sha(T / name / ("spread.npz" if key == "spread" else "raw_rna.npz")),
            "RNA ledger mismatch",
        )
    return export


def validate_spacing(name, masks, measured):
    """Independently replay proximity counts using boundary pixels and single linkage."""
    f = O / name
    protocol = readj(HERE / "fragmentation.json")
    rec = readj(f / "fragmentation.json")
    require(
        rec["plan"] == sha(HERE / "fragmentation.json")
        and rec["program"] == sha(HERE / "fragmentation.py")
        and rec["boundary"] == sha(O / "boundary.json")
        and rec["table"] == sha(f / "fragmentation.tsv"),
        "Spacing provenance",
    )
    table = pd.read_csv(f / "fragmentation.tsv", sep="\t")
    keys = ["region", "variant", "min_cells", "distance_um"]
    require(
        len(table)
        == np.prod([len(protocol[k]) for k in ["regions", "rules", "min_cells", "distance_um"]])
        and not table.duplicated(keys).any()
        and (table["sample"] == name).all(),
        "Spacing roster",
    )
    table = table.set_index(keys)
    sensitivity = pd.read_csv(f / "sensitivity.tsv", sep="\t").set_index(["region", "variant"])
    far = max(protocol["distance_um"])
    for variant in protocol["rules"]:
        image, cells, _, _, profiles, path = load_wall(name, variant)
        require(rec["sources"][variant] == sha(path / "receipt.json"), "Profile source")
        y0, x0 = np.nonzero(image)
        ids = image[y0, x0]
        a = profiles.anchor_y_um.to_numpy().astype(int) // STEP
        b = profiles.anchor_x_um.to_numpy().astype(int) // STEP
        for key in protocol["regions"]:
            mask = masks[key]
            use = np.r_[False, mask[a, b]]
            valid = mask[y0 // STEP, x0 // STEP] & use[ids]
            y, x = y0[valid], x0[valid]
            # A closest pair across distinct sets always has a boundary pixel
            # at both ends. Retain an edge at a mask cut or a change of label.
            plate = np.zeros_like(image)
            plate[y, x] = image[y, x]
            padded = np.pad(plate, 1)
            edge = np.zeros(len(x), bool)
            for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                edge |= padded[y + 1 + dy, x + 1 + dx] != image[y, x]
            labels = image[y[edge], x[edge]]
            pts = np.column_stack([y[edge], x[edge]])
            require(np.array_equal(np.unique(labels), np.flatnonzero(use)), "Edge IDs")
            tree = cKDTree(pts)
            dist = np.full((len(cells), len(cells)), far + 1.0, dtype="f8")
            for start in range(0, len(pts), 1200):
                other = cKDTree(pts[start : start + 1200])
                coo = other.sparse_distance_matrix(tree, far, output_type="coo_matrix")
                u, v = labels[coo.row + start], labels[coo.col]
                diff = u < v
                np.minimum.at(dist, (u[diff], v[diff]), coo.data[diff])
            dist = np.minimum(dist, dist.T)
            np.fill_diagonal(dist, 0)
            source = measured.loc[key] if variant == "base" else sensitivity.loc[(key, variant)]
            for count in protocol["min_cells"]:
                sel = np.flatnonzero(use & (cells >= count))
                close(len(sel), source[{1: "profiles", 2: "multi", 4: "four"}[count]], "Filtered counts")
                tree2 = linkage(squareform(dist[np.ix_(sel, sel)]), method="single")
                for radius in protocol["distance_um"]:
                    row = table.loc[(key, variant, count, radius)]
                    groups = fcluster(tree2, radius, criterion="distance")
                    sizes = np.bincount(groups)[1:]
                    close(
                        [
                            row.area_um2,
                            row.profiles,
                            row.groups,
                            row.group_mm2,
                            row.single_profile_groups,
                            row.largest_group,
                            row.largest_share,
                        ],
                        [
                            source.area,
                            len(sel),
                            len(sizes),
                            len(sizes) * 1e6 / source.area,
                            (sizes == 1).sum(),
                            sizes.max(),
                            sizes.max() / len(sel),
                        ],
                        "Spacing replay",
                    )
    print("Independently verified", name, len(table), "spacing estimates", flush=True)


def validate_domains(name):
    f = O / name
    export = validate_program(name)
    m = read_masks(name)
    d = scores(name)
    source = support(name)
    require(
        np.array_equal(m["main"] | m["other"], m["whole"]) and not (m["main"] & m["other"]).any(),
        "Disjoint areas",
    )
    require(
        np.array_equal(m["intersection"], m["main"] & m["panel_b"])
        and np.array_equal(m["union"], m["main"] | m["panel_b"]),
        "Concordance",
    )
    high = d["disk_ok"] & (d["disk"] >= readj(O / "boundary.json")["thresholds"]["disk"])
    require(np.array_equal(high, m["raw_mask"]), "Candidate threshold")
    measured = pd.read_csv(f / "measured.tsv", sep="\t").set_index("region")
    proxy = read("localization.tsv").set_index(["sample", "region"])
    info = pd.read_csv(f / "territory_grid.tsv", sep="\t")
    require(
        np.array_equal(info.main, m["main"][m["whole"]])
        and not info.duplicated(["col25", "row25"]).any(),
        "Grid ledger",
    )
    cells = pd.read_csv(f / "territory_groups.csv")
    ref = pd.read_parquet(CACHE / name / "cells.parquet", columns=["cell_id", "x_um", "y_um", "main"])
    require(ref.cell_id.equals(cells.cell_id) and ref.cell_id.is_unique, "Territory groups")
    iy = (ref.y_um // STEP).astype(int)
    ix = (ref.x_um // STEP).astype(int)
    require(
        np.array_equal(cells.group == "Tumor-rich territory", ref.main & m["main"][iy, ix]),
        "Territory cell centers",
    )
    ids, n_cells, raw_map, unknown, p, _ = load_wall(name, "base")
    yy, xx = np.nonzero(ids)
    indices = ids[yy, xx]
    multi = n_cells[indices] >= 2
    four = n_cells[indices] >= 4
    anchor_y = p.anchor_y_um.to_numpy().astype(int) // STEP
    anchor_x = p.anchor_x_um.to_numpy().astype(int) // STEP
    units = np.load(T / name / "units.npz")
    for key, mask in m.items():
        row = measured.loc[key]
        h = proxy.loc[(name, key)]
        close(row.area, h.area, "tissue area")
        close(row.cells, h.cells, "counts")
        pixels = mask[yy // STEP, xx // STEP]
        anchors = mask[anchor_y, anchor_x]
        for k, value in {
            "wall": pixels.sum(),
            "multi_wall": (pixels & multi).sum(),
            "four_wall": (pixels & four).sum(),
            "direct": raw_map[yy[pixels], xx[pixels]].sum(),
            "profiles": anchors.sum(),
            "multi": (anchors & (p.n_cells.to_numpy() >= 2)).sum(),
            "four": (anchors & (p.n_cells.to_numpy() >= 4)).sum(),
        }.items():
            close(row[k], value, key + " " + k)
        for metric, (num, scale) in RATES.items():
            if metric in row and row.area:
                close(row[metric], row[num] / row.area * scale, key + " " + metric)
    region = expand(m["main"], source)
    core = measured.loc["main"]
    close(core.area, region.sum(), "Exact pixel membership")
    close(core.unknown, unknown[region].sum(), "Uncertain memberships")
    close(core.area, info.area_um2[info.main].sum(), "Grid area")
    close(core.wall, info.wall_um2[info.main].sum(), "Grid wall")
    close(export["checks"]["1"], [core.area, core.wall], "Display")
    membership = pd.read_csv(f / "profile_membership.tsv", sep="\t")
    close(
        membership.wall_inside_um2, np.bincount(ids[region], minlength=len(p) + 1)[1:], "Component clips"
    )
    require(np.array_equal(membership.anchor_inside, m["main"][anchor_y, anchor_x]), "Anchor")
    close(units["area"].sum(), source.sum(), "Unit fields")
    RNA = pd.read_csv(f / "molecules.tsv", sep="\t").set_index("region").loc["main"]
    with np.load(T / name / "raw_rna.npz") as z:
        for key, value in z.items():
            close(RNA[key], value[m["main"]].sum(), "Molecule " + key)
    sp = pd.read_csv(f / "spread.tsv", sep="\t").set_index("source")
    with np.load(T / name / "spread.npz") as z:
        for k, value in z.items():
            label, r = k.rsplit("_", 1)
            close(sp.loc[label, "near" + r], value.sum(), "Spread")
            close(sp.loc[label, "pct" + r], value.sum() * 100 / core.area, "Spread percentage")
    validate_spacing(name, m, measured)
    require(sp.loc["base_1", "pct50"] <= core.near50_pct + 1e-9, "Distance to full-tissue wall")
    return {
        k: float(core[k]) for k in ["wall", "area", "profiles", "multi", "multi_wall", "four", "cells"]
    }


def validate_contrasts(ledger, base):
    fields = read("fields.tsv")
    weighted = read("weighted.tsv").set_index(["design", "sample"])
    matches = read("matching.tsv").set_index("scenario")
    pairs = read("pairs.tsv")
    require(set(matches.index) == set(SCENARIOS), "Missing matching design")
    blocks = read("blocks.tsv")
    omissions = read("omissions.tsv")
    for j, n in enumerate(MAIN):
        d = fields[fields["sample"] == n]
        v = d[d.eligible]
        for k in ["area", "wall", "profiles", "multi", "multi_wall", "four", "cells"]:
            close(d[k].sum(), base[n][k], k + " field reconciliation")
        for label in DESIGNS:
            r = weighted.loc[(label, n)]
            if r.supported:
                w = v[label + "_weight"]
                close(w.sum(), 1, "weight sum")
                close(1 / (w @ w), r.effective, "effective size")
                for k in TARGETS + FEATURES:
                    close(np.sum(w * v[k]), r[k], "weighted " + k)
        for typ in SCENARIOS:
            dst = pairs[pairs.scenario == typ]
            t = matches.loc[typ]
            prefix = ["s_", "r_"][j]
            require(
                len(dst) == t.pairs and not dst.duplicated([prefix + "row", prefix + "col"]).any(),
                "Pairs repeated",
            )
            subset = v.set_index(["row", "col"]).loc[
                list(zip(dst[prefix + "row"], dst[prefix + "col"], strict=True))
            ]
            for metric in TARGETS + FEATURES:
                close(subset[metric], dst[prefix + metric], "Field match")
                close(subset[metric].mean(), t[prefix + metric], "Matched mean")
    for k, d in blocks.groupby("metric"):
        close(d.delta, d.r - d.s, "block total")
        col = ledger[(ledger.family == "domain") & (ledger.scenario == "main") & (ledger.metric == k)]
        if len(col):
            close(d.delta, col.resistant_minus_sensitive.iloc[0], "block vs actual")
        require((d.resample_low <= d.resample_high).all() and len(d) == 12, "Spatial checks")
        for row in d.itertuples():
            sample = omissions[
                (omissions["width"] == row.width)
                & (omissions.shift_x == row.shift_x)
                & (omissions.shift_y == row.shift_y)
            ]
            require(len(sample) == row.n_s + row.n_r, "Omission support")
            close(
                [sample[k].min(), sample[k].max()],
                [row.delete_low, row.delete_high],
                "Spatial influence",
            )
    bounds = read("bounds.tsv")
    for row in bounds.itertuples():
        # Bounds concern whole 100-µm disputed chunks. The original map can select only part of a chunk.
        require(row.delta_low <= row.delta_high, "Disagreement bound order")
    close(
        ledger.resistant_minus_sensitive, ledger.yummer_resistance - ledger.yummer_tumor, "Differences"
    )
    compare = ledger.yummer_tumor > 0
    close(
        ledger.resistant_over_sensitive[compare],
        ledger.yummer_resistance[compare] / ledger.yummer_tumor[compare],
        "Ratios",
    )


def run():
    verify_inputs()
    base = {n: validate_domains(n) for n in MAIN}
    equalized = combine()
    for col in ["p10", "p25", "p50", "p75", "p90"]:
        require(equalized[col].max() - equalized[col].min() <= 2, "Check transcript quantiles")
    ledger = summarize(equalized)
    validate_contrasts(ledger, base)
    scripts = sorted(
        str(p.relative_to(ROOT))
        for p in HERE.iterdir()
        if p.suffix in {".py", ".json"} and not p.name.startswith("test")
    )
    report = [
        "localization.tsv",
        "reference.tsv",
        "reference.json",
        "boundary.json",
        "blocks.tsv",
        "bounds.tsv",
        "weighted.tsv",
        "fields.tsv",
        "position.tsv",
        "matching.tsv",
        "equalized.tsv",
        "contrasts.tsv",
        "decomposition.tsv",
        "previous_thinning.tsv",
    ]
    local = ["spatial.json", "pairs.json", "omissions.tsv", "pairs.tsv"]
    for n in MAIN:
        report.extend(
            [
                f"{n}/{p}"
                for p in [
                    "export.json",
                    "view.zlib",
                    "measured.tsv",
                    "sensitivity.tsv",
                    "molecules.tsv",
                    "spread.tsv",
                    "fragmentation.tsv",
                ]
            ]
        )
        local.extend(
            str(p.relative_to(O)) for p in (O / n).iterdir() if str(p.relative_to(O)) not in report
        )
    receipt = {
        "status": "verified",
        "id": readj(HERE / "plan.json")["id"],
        "stage": sha(OUT / "verification.json"),
        "scripts": hashes(ROOT, scripts),
        "inputs": hashes(O, report),
        "local": hashes(O, sorted(local)),
        "counts": base,
        "rows": len(ledger),
        "job": os.getenv("SLURM_JOB_ID"),
    }
    writej(O / "verification.json", receipt)
    print("Verified", base)


if __name__ == "__main__":
    run()
