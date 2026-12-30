"""Reconcile nuclear alignment, measured RNA, native masks and component exports."""

import json

import numpy as np
import pandas as pd
import shapely
from scipy import ndimage as ndi

from arborst.common import atomic, readj, require, sha, tsv, writej

from .core import (
    CACHE,
    CALL_GENES,
    CHECKS,
    CONTEXT,
    OUT,
    ROOT,
    RULE,
    SAMPLES,
    calls,
    check,
    flags,
    hashes,
    private,
    task,
)
from .outline import check_features, polygons
from .tiles import anatomy, prediction


def consistency(c, blood):
    """Multiple checks on measured inputs. Held-out means not used as a positive call."""
    held = c[CHECKS["held"]]
    h = (held.gt(0).sum(axis=1)).to_numpy()
    aux = flags(c, CHECKS["auxiliary"], 1, 1)
    immune = flags(c, CHECKS["immune_mix"], 2, 2)
    exclude = (c.Prox1 > 0) | ((c.Flt4 > 0) & (c.Pdpn > 0))
    k = c[RULE["core"]]
    eligible = ((k > 0).sum(axis=1) >= 2) & (k.sum(axis=1) >= 3) & (c[RULE["pan"]].sum(axis=1) > 0)
    eligible &= (k.sum(axis=1) >= 4) | (c[RULE["blood"]].sum(axis=1) > 0)
    require(np.array_equal(eligible & ~exclude, blood), "Re-expressed blood rule differs")
    blocked = eligible & exclude
    rows = {}
    for key, idx in [("calls", blood), ("background", ~blood), ("excluded", blocked.to_numpy())]:
        rows[key] = {
            "n": int(idx.sum()),
            "held": int((h[idx] >= 1).sum()),
            "held2": int((h[idx] >= 2).sum()),
            "aux": int(aux[idx].sum()),
            "immune_mix": int(immune[idx].sum()),
            "no_prox": int((~(c.Prox1.to_numpy()[idx] > 0)).sum()),
            "median_counts": float(c.transcript_counts[idx].median()),
            "median_area": float(c.area_um2[idx].median()),
            "genes": {g: int((c[g][idx] > 0).sum()) for g in [*CALL_GENES, *CHECKS["held"]]},
        }
    rows["context"] = {g: int(c[g].sum()) for g in CONTEXT}
    # Within each location × depth band, compare the frequency of corroboration in non-calls.
    tab = pd.DataFrame(
        {
            "x": c.x_um // 200,
            "y": c.y_um // 200,
            "bin": np.floor(np.log2(np.maximum(c.transcript_counts, 1))),
            "positive": blood,
            "held": h >= 1,
        }
    )
    keys = ["x", "y", "bin"]
    negatives = tab[~tab.positive].groupby(keys).held.agg(["size", "mean"])
    paired = tab[tab.positive].join(negatives, on=keys)
    paired = paired[paired["size"] >= 5]
    rows["local"] = {
        "compared": len(paired),
        "fraction": float(paired.held.mean()),
        "noncall": float(paired["mean"].mean()),
    }
    return rows


def check_molecules(sample, w):
    mol = readj(CACHE / sample / "molecule/verification.json")
    native = readj(CACHE / sample / "native/verification.json")
    check(ROOT, mol["code"])
    check(ROOT, native["script"])
    require(
        mol["prediction"] == native["prediction"] == sha(OUT / sample / "base/receipt.json"),
        "Recheck geometry linked to verification",
    )
    require(mol["input"] == native["input"] == w.receipt["inputs"], "Stale molecule audit")
    require(native["direct_sha256"] == sha(CACHE / sample / "native/direct.npz"), "Changed native mask")
    require(
        mol["areas_um2"][1] == w.receipt["direct_um2"]
        and sum(mol["areas_um2"][1:]) == w.receipt["support_um2"],
        "Cross-check area mismatch",
    )
    return mol, native


def export(sample, a, w):
    target = private(OUT / sample)
    table = w.table.copy()
    table["direct_um2"] = np.rint(table.area_um2 * table.confidence).astype(int)
    table["added_um2"] = table.area_um2.astype(int) - table.direct_um2
    table["direct_fraction"] = table.confidence
    require(table.direct_um2.sum() == w.receipt["direct_um2"], "Direct pixels")
    csv_cols = [
        "profile_id",
        "anchor_x_um",
        "anchor_y_um",
        "n_cells",
        "area_um2",
        "direct_um2",
        "added_um2",
        "direct_fraction",
        "length_um",
        "orientation_q",
        "profile_class",
        "flags",
        "truncated",
        "visible_lumen",
    ]
    simple = table[csv_cols].rename(columns={"length_um": "outer_contour_um"})
    tsv(simple, target / "profile_table.tsv")
    records = []
    for props, geom in zip(simple.to_dict("records"), polygons(table, w.ids, a.grid), strict=True):
        require(geom.is_valid and geom.area > 0, "Profile geometry")
        records.append(
            {"type": "Feature", "geometry": shapely.geometry.mapping(geom), "properties": props}
        )
    payload = {
        "type": "FeatureCollection",
        "name": sample,
        "features": records,
        "coordinate_system": "Xenium native image x right, y down, micrometres.",
        "boundary_source": "Exact 1 µm pixel boundaries. Outer contour lengths use Method A's simplified outlines.",
    }
    atomic(target / "walls.geojson", json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n")
    # Keep all raw barcodes local, in the precise order in the instrument outputs.
    raw = pd.read_parquet(CACHE / sample / "cells.parquet", columns=["cell_id", "main"])
    groups = pd.Series("Outside main tissue", index=raw.cell_id, name="group")
    calls_table = pd.read_parquet(target / "base/calls.parquet").set_index("cell_id")
    groups.loc[calls_table.index] = calls_table.call.map(
        {"other": "Other", "uncertain": "Uncertain", "blood": "Below area threshold"}
    )
    sources = table[["profile_id", "n_cells", "source_cell_ids"]].explode("source_cell_ids")
    require(set(sources.source_cell_ids) <= set(a.cells.cell_id[w.calls]), "Unexpected profile source")
    groups.loc[sources.loc[sources.n_cells == 1, "source_cell_ids"]] = "Single-cell candidate"
    groups.loc[sources.loc[sources.n_cells >= 2, "source_cell_ids"]] = "Multicell candidate"
    require(groups.notna().all(), "Missing group")
    atomic(target / "cell_groups.csv", groups.to_csv(lineterminator="\n"))
    check_csv = pd.read_csv(target / "cell_groups.csv")
    require(
        list(check_csv) == ["cell_id", "group"] and check_csv.cell_id.equals(raw.cell_id),
        "Explorer export lost or reordered cells",
    )
    features = readj(target / "walls.geojson")["features"]
    check_features(features, w.ids, a.grid)
    require(
        len(features) == len(table)
        and sum(f["properties"]["area_um2"] for f in features) == int((w.ids > 0).sum()),
        "Geometry export mismatch",
    )
    return {
        "groups": groups.value_counts().to_dict(),
        "unique_sources": sources.source_cell_ids.nunique(),
        "repeated_sources": int(sources.source_cell_ids.duplicated().sum()),
    }


def audit(sample):
    private(OUT)
    a = anatomy(sample)
    w = prediction(a)
    c = a.cells
    m = readj(CACHE / sample / "intake.json")
    require((calls(c) == "blood").tolist() == list(w.calls), "Changed cell labels")
    mol, native = check_molecules(sample, w)
    require(
        mol["assigned"] == m["assigned_genic"]
        and mol["Q20"] == m["metadata"]["total_high_quality_decoded_transcripts"],
        "Workbook or matrix mismatch",
    )
    require(
        np.isclose(mol["assigned"] / mol["Q20"], m["metadata"]["fraction_transcripts_assigned"]),
        "Assignment fraction",
    )
    require(native["areas_verified"] == m["all_cells"], "All cell areas required")
    labels, n = ndi.label(w.ids > 0, structure=np.ones((3, 3)))
    require(
        n == len(w.table) and np.array_equal(labels, w.ids), "Independent 8-connected component replay"
    )
    require(np.array_equal(np.bincount(labels.ravel())[1:], w.table.area_um2), "Pixel area ledger")
    membership = export(sample, a, w)
    risk = consistency(c, w.calls)
    table = w.table
    desc = {
        "median_area": table.area_um2.median(),
        "mean_area": table.area_um2.mean(),
        "quartiles": table.area_um2.quantile([0.25, 0.5, 0.75]).to_numpy(),
        "cells_per_profile": table.n_cells.mean(),
        "mean_source_cell_area": float(c.area_um2[w.calls].mean()),
        "class_counts": table.profile_class.value_counts().to_dict(),
        "uncertain_junctions": int(table["flags"].str.contains("junction_uncertain").sum()),
        "tangential": int((table.orientation_q >= 0.60).sum()),
        "groups": {},
    }
    for k, use in [
        ("one", table.n_cells == 1),
        ("two_three", table.n_cells.between(2, 3)),
        ("four_up", table.n_cells >= 4),
    ]:
        part = table[use]
        desc["groups"][k] = {
            "profiles": len(part),
            "area_um2": part.area_um2.sum(),
            "contour_um": part.length_um.sum(),
            "median_um2": part.area_um2.median(),
        }
    bands = []
    for lo, hi in [(0, 50), (50, 150), (150, 350), (350, 500), (500, np.inf)]:
        mask = a.mask & (a.edge > lo) & (a.edge <= hi)
        x, y = np.floor(table[["anchor_x_um", "anchor_y_um"]].to_numpy() - a.grid.origin).astype(int).T
        bands.append(
            {
                "lower_um": lo,
                "area": int(mask.sum()),
                "wall": int((w.ids[mask] > 0).sum()),
                "profiles": int(mask[y, x].sum()),
            }
        )
    require(sum(b["wall"] for b in bands) == w.receipt["wall_um2"], "Distance accounting")
    observed = {r: float(np.mean(w.distance[a.mask & (a.edge > r)] <= r)) for r in (20, 50, 100)}
    compact = {
        k: m[k]
        for k in [
            "name",
            "main_um2",
            "all_um2",
            "all_cells",
            "main_cells",
            "n_nuclei",
            "islands",
            "absent_nuclei",
            "all_median",
            "empty_cells",
            "repaired",
            "nuclear_repairs",
            "grid",
            "orientation",
            "panel",
            "channels",
            "marker_totals",
            "marker_ids",
            "workbook_sha256",
        ]
    }
    compact["metadata"] = {
        k: m["metadata"][k]
        for k in [
            "rename",
            "row",
            "region_area",
            "total_cell_area",
            "median_transcripts_per_cell",
            "median_genes_per_cell",
            "fraction_transcripts_assigned",
            "total_high_quality_decoded_transcripts",
            "thickness_transcripts_high_quality",
            "panel_design_id",
            "fraction_empty_cells",
            "fraction_transcripts_decoded_q20",
            "decoded_transcripts_per_100um2",
            "segmented_cell_nuc_expansion_frac",
        ]
    }
    compact["experiment"] = {
        k: m["experiment"][k]
        for k in [
            "slide_id",
            "preservation_method",
            "pixel_size",
            "analysis_sw_version",
            "panel_num_targets_predesigned",
            "num_protein_targets",
        ]
    }
    out = {
        "intake": compact,
        "input_sha256": sha(CACHE / sample / "intake.json"),
        "molecules": mol,
        "native": native,
        "measurement": w.receipt,
        "shapes": desc,
        "membership": membership,
        "consistency": risk,
        "edge_bands": bands,
        "within_radius": observed,
        "secondary": readj(CACHE / sample / "alternative/diagnostic.json"),
        "code": hashes(ROOT, ["yummer/evidence.py", "yummer/tiles.py", "yummer/outline.py"]),
        "exports": hashes(
            OUT / sample, ["cell_groups.csv", "profile_table.tsv", "walls.geojson", "base/receipt.json"]
        ),
    }
    writej(OUT / sample / "evidence.json", out)
    print(sample, membership, risk["local"], risk["context"], desc, bands, observed)


if __name__ == "__main__":
    audit(SAMPLES[task()])
