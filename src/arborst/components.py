"""Physical section isolation. Never infer the order of serial levels from their positions."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .common import DER, MAN, RAW, output_dir, readj, readtsv, require, sha, writej
from .crosswalk import class_map
from .pairing import check_pair
from .qptiff import crop
from .xenium import DAPI, INPUTS, PREP, Grid, dapi, resample

ROI_UM = 4.0
BUFFER_UM = 128.0
PITCH = 1.0


def geospatial_cores(xy, n):
    """Retain distinct dense islands. Require agreement at two physical scales."""
    idx = np.floor(np.asarray(xy) / 12.0).astype(int)
    require((idx >= 0).all(), "Invalid XY")
    im = np.zeros(idx.max(0)[::-1] + 1, np.uint8)
    im[idx[:, 1], idx[:, 0]] = 1
    answers = []
    for gap in (200, 250):
        diam = 2 * round(gap / 24) + 1
        ncomp, comp = cv2.connectedComponents(
            cv2.dilate(im, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diam, diam)))
        )
        ids = comp[idx[:, 1], idx[:, 0]]
        big = np.argsort(-np.bincount(ids))[:n]
        sizes = np.bincount(ids)[big]
        require(
            len(big) == n and np.all(sizes > len(xy) * 0.12) and sizes.sum() > 0.88 * len(xy),
            "No clear density separation, manual review required",
        )
        centers = np.array([xy[ids == k].mean(axis=0) for k in big])
        order = np.lexsort((centers[:, 0], centers[:, 1]))
        seed = np.zeros(len(xy), np.int32)
        for j, i in enumerate(order):
            seed[ids == big[i]] = j + 1
        nearest = cKDTree(xy[seed > 0]).query(xy)
        answers.append(seed[seed > 0][nearest[1]])
    require(np.mean(answers[0] != answers[1]) < 0.01, "Unstable component split")
    return answers[1]


def identify(cells, links, plan):
    """Return membership labels, atlas endothelial sensitivity and a per-section record.

    A composite sample in the processed atlas may represent several disjoint levels.
    The common donor is known. The physical level index remains unknown.
    """
    xy = cells[["x_um", "y_um"]].to_numpy()
    seed = np.zeros(len(cells), np.int16)
    atlas = np.full(len(cells), "uncertain", object)
    records = []
    if len(links):
        require(links.cell_id.is_unique, "Ambiguous atlas membership")
        require(links.error_um.max() <= 0.001, "Unverified coordinate match")
        i = pd.Index(cells.cell_id).get_indexer(links.cell_id)
        require((i >= 0).all(), "Different segmentation")
        atlas[i] = [class_map(v) for v in links.annotation]
    if len(plan) == 1:
        require(
            len(links) == 0 or (links["sample"] == plan.atlas_sample.iloc[0]).all(), "Mismatched sample"
        )
        seed[:] = 1
        records = [
            dict(
                component=1,
                table_ids=plan.table_id.iloc[0],
                donor=plan.donor.iloc[0],
                atlas_sample=plan.atlas_sample.iloc[0],
                level_resolved=not plan.level_conflict.iloc[0],
            )
        ]
    elif plan.donor.nunique() > 1:
        require(
            plan.donor.nunique() == len(plan) and plan.atlas_sample.nunique() == len(plan),
            "No independent mixed-donor keys",
        )
        for num, item in enumerate(plan.sort_values("table_id").itertuples(), 1):
            ids = links.loc[links["sample"] == item.atlas_sample, "cell_id"]
            require(
                len(ids) > 500 and item.atlas_sample.startswith(item.donor + "-"),
                "Weak mixed-donor assignment",
            )
            seed[cells.cell_id.isin(ids)] = num
            records.append(
                dict(
                    component=num,
                    table_ids=item.table_id,
                    donor=item.donor,
                    atlas_sample=item.atlas_sample,
                    level_resolved=not item.level_conflict,
                )
            )
    else:
        require(
            len(plan) == 3 and plan.atlas_sample.nunique() == 1 and len(links) > 0,
            "Unresolved shared region",
        )
        src = cells.cell_id.isin(links.cell_id).to_numpy()
        seed[src] = geospatial_cores(xy[src], len(plan))
        for j in range(1, len(plan) + 1):
            records.append(
                dict(
                    component=j,
                    table_ids="|".join(sorted(plan.table_id)),
                    donor=plan.donor.iloc[0],
                    atlas_sample=plan.atlas_sample.iloc[0],
                    level_resolved=False,
                )
            )
    # A 128-µm quarantine around competing tissue is applied again on the pixel grid.
    assigned = seed.copy()
    if (seed == 0).any():
        d, near = cKDTree(xy[seed > 0]).query(xy[seed == 0])
        assigned[seed == 0] = np.where(d <= 220, seed[seed > 0][near], 0)
    return assigned, atlas, records


def smooth_mask(a, diam):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diam, diam))
    return cv2.morphologyEx(a.astype("uint8"), cv2.MORPH_CLOSE, k) > 0


def tissue_grids(cells, assigned, j, full_grid):
    xy = cells[["x_um", "y_um"]].to_numpy()
    use = (assigned == j) & cells.in_fov.to_numpy()
    other = (assigned != j) & cells.in_fov.to_numpy()
    require(use.sum() > 100, "No usable component")
    lo = np.maximum(0, np.floor((xy[use].min(0) - 160) / ROI_UM) * ROI_UM)
    hi = np.minimum(
        np.floor(np.array(full_grid.shape[::-1]) * full_grid.pitch / ROI_UM) * ROI_UM,
        np.ceil((xy[use].max(0) + 160) / ROI_UM) * ROI_UM,
    )
    coarse = Grid(tuple(((hi - lo) / ROI_UM).astype(int)[::-1]), ROI_UM, *lo)
    grid = Grid(tuple(((hi - lo) / PITCH).astype(int)[::-1]), PITCH, *lo)
    # Pad before computing distance, so tissue just outside the crop is also protected.
    padding = 40
    pad = Grid(tuple(n + 2 * padding for n in coarse.shape), ROI_UM, *(lo - padding * ROI_UM))

    def hits(mask):
        pt = np.floor((xy[mask] - pad.origin) / ROI_UM).astype(int)
        pt = pt[((pt >= 0) & (pt < np.array(pad.shape[::-1]))).all(1)]
        m = np.zeros(pad.shape, np.float32)
        np.add.at(m, (pt[:, 1], pt[:, 0]), 1.0)
        return m

    def distance(points):
        if not points.any():
            return np.full(pad.shape, np.inf)
        return (
            cv2.distanceTransform((points == 0).astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            * ROI_UM
        )

    own = hits(use)
    ds = distance(own)
    df = distance(hits(other))
    protected = (df < BUFFER_UM + ROI_UM) | (df <= ds)
    tissue = smooth_mask(ds <= 35, 9) & ~protected
    # Epithelial sampling screen using non-outcome expression. Unknown dermis
    # remains provisional until independent review. No compartment channel enters a model.
    epi = hits(use & cells.epi_evidence.to_numpy())
    sm = lambda a: cv2.GaussianBlur(a, (0, 0), sigmaX=20 / ROI_UM)
    frac = sm(epi) / np.maximum(sm(own), 1e-5)
    epithelial = smooth_mask(frac > 0.35, 11) & tissue
    dermis = tissue & ~epithelial
    part = np.s_[padding:-padding, padding:-padding]

    def up(a):
        return (
            cv2.resize(
                a[part].astype("uint8"),
                tuple(map(int, grid.shape[::-1])),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )

    return grid, up(tissue), up(dermis), up(protected), up(epithelial)


def rows_on_mask(df, grid, mask):
    xy = df[["x_um", "y_um"]].to_numpy()
    ok = grid.contains(xy)
    x, y = np.floor((xy[ok] - grid.origin) / grid.pitch).astype(int).T
    ok[ok] = mask[y, x]
    return ok


def section_dir(section):
    return INPUTS / section


def isolation(plan, force=False):
    """Generate Xenium-only inputs and a separate audit trail for one paired region."""
    require(
        len(plan) > 0 and plan.bundle.nunique() == 1 and plan.akoya_roi.nunique() == 1,
        "Inconsistent region",
    )
    a = plan.iloc[0]
    roi = str(a.akoya_roi)
    src = PREP / a.bundle
    if not (src / "qc.json").exists():
        from .xenium import prepare_region

        prepare_region(a.bundle)
    q = readj(src / "qc.json")
    for k, v in q["artifacts"].items():
        require(sha(src / k) == v, f"Region changed {k}")
    cells = pd.read_parquet(src / "cells.parquet")
    nuclei = pd.read_parquet(src / "nuclei.parquet")
    tx = pd.read_parquet(src / "transcripts.parquet")
    loc = DER / "audit" / "matches" / (a.bundle + ".parquet")
    matches = pd.read_parquet(loc) if loc.exists() else pd.DataFrame()
    assigned, atlas, records = identify(cells, matches, plan)
    full_grid = Grid(tuple(q["ome"]["shape"]), q["ome"]["pitch_um"])
    xenpath = RAW / "S-BIAD3788" / a.bundle / "morphology_focus" / DAPI
    im, g = dapi(xenpath)
    boxes = readtsv(MAN / "akoya_regions.tsv", dtype={"akoya_roi": str})
    b = boxes.set_index("akoya_roi").loc[roi]
    box = [float(b[k]) for k in ["x0_px", "y0_px", "x1_px", "y1_px"]]
    ak, origin, pitch = crop(a.scan, "DAPI", box)
    ag = Grid(ak.shape, pitch, *origin)
    out = []
    for r in records:
        section = f"R{roi}C{r['component']}"
        j = r["component"]
        s = plan[plan.donor == r["donor"]].iloc[0]
        grid, tissue, dermis, forbid, epi = tissue_grids(cells, assigned, j, full_grid)
        x = resample(im, g, grid)
        x[forbid] = 0
        # Repeat the consensus independently in each physical intersection.
        pair, points = check_pair(x, grid, ak, ag, mask=tissue)
        masked = ~forbid
        chosen = (assigned == j) & rows_on_mask(cells, grid, masked)
        sub = cells.loc[
            chosen,
            ["cell_id", "x_um", "y_um", "call", "nucleus_area_um2", "area_um2", "geometry", "repaired"],
        ].copy()
        sub["call"] = sub.call.astype(str)
        nu = nuclei[nuclei.cell_id.isin(sub.cell_id) & rows_on_mask(nuclei, grid, masked)]
        # Keep transcripts near this tissue component independent of cell assignment.
        keep_tx = rows_on_mask(tx, grid, tissue)
        dst = output_dir(section_dir(section))
        aux = output_dir(DER / "audit" / "sections" / section)
        sens = output_dir(DER / "sensitivity" / section)
        sub.to_parquet(dst / "cells.parquet", index=False)
        nu[["cell_id", "label_id", "geometry", "x_um", "y_um"]].to_parquet(
            dst / "nuclei.parquet", index=False
        )
        tx.loc[keep_tx].to_parquet(dst / "transcripts.parquet", index=False)
        pd.DataFrame(
            dict(
                cell_id=sub.cell_id,
                atlas_call=np.where(
                    np.isin(atlas[chosen], ["blood", "lymphatic", "uncertain"]), atlas[chosen], "other"
                ),
                mural_evidence=cells.loc[chosen, "mural_evidence"],
            )
        ).to_parquet(sens / "calls.parquet", index=False)
        np.save(dst / "dapi.npy", x, allow_pickle=False)
        np.savez_compressed(
            dst / "support.npz", tissue=tissue, dermis=dermis, forbidden=forbid, epithelial=epi
        )
        writej(
            dst / "grid.json",
            dict(
                grid=grid.to_dict(),
                measured=[k for k in ("PECAM1", "CDH5", "CLDN5") if k in q["measured"]],
                source_pitch_um=q["ome"]["pitch_um"],
                pyramid=2,
                call_source="fixed_Q20_lineage_v1",
            ),
        )
        points.to_parquet(aux / "dapi_matches.parquet", index=False)
        writej(aux / "pair.json", dict(**pair, akoya_box_px=box, akoya_grid=ag.to_dict()))
        record = dict(
            **r,
            section=section,
            bundle=a.bundle,
            scan=a.scan,
            akoya_roi=roi,
            xenium_roi=s.xenium_roi,
            slide=s.slide,
            block=s.block,
            condition=s.condition,
            time=s.time,
            level=s.level if r["level_resolved"] else "",
            publication_group="validation" if s.published_validation else "extra_levels",
            verified=pair["verified"],
            reason=pair["reason"],
            inliers=pair["inliers"],
            rotation_deg=pair.get("coarse_angle_deg"),
            scale=pair.get("coarse_scale"),
            sample_n=int(chosen.sum()),
            n_calls_blood=int(sub.call.eq("blood").sum()),
            n_calls_lymphatic=int(sub.call.eq("lymphatic").sum()),
            n_calls_uncertain=int(sub.call.eq("uncertain").sum()),
            n_matches=int(sub.cell_id.isin(matches.cell_id).sum()) if len(matches) else 0,
            excluded_competing=int(((assigned == j) & ~chosen).sum()),
            n_unresolved_region=int((assigned == 0).sum()),
            tissue_um2=int(tissue.sum()),
            dermis_proxy_um2=int(dermis.sum()),
            forbidden_um2=int(forbid.sum()),
            akoya_pitch_um=pitch,
            **dict(zip(["x0_um", "x1_um", "y1_um", "y0_um"], grid.extent)),
        )
        writej(aux / "section.json", record)
        out.append(record)
    return pd.DataFrame(out)
