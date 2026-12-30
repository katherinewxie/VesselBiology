"""Native Xenium grids, Q20 transcript streams and spatially verified components."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely
import tifffile

from .acquire import BOUNDARIES, DAPI, receipt, verify_file
from .common import DER, RAW, digest, label, output_dir, readj, require, sha, writej
from .metadata import BLOOD, ENDOTHELIAL, GENES, LYMPH, TARGETS, panel_info

cv2.setNumThreads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 2))))

# Epithelial exclusion is a provisional sampling mask. Never include these
# variables as model channels or use a transcript to construct a protein target.
EPITHELIAL = ("CDH1", "CLDN1", "COL17A1", "DSG1", "DSG3", "EPCAM", "TP63")
MURAL = ("RGS5",)
STREAM = GENES + EPITHELIAL + MURAL
PREP = DER / "audit" / "regions"
INPUTS = DER / "inputs"


@dataclass(frozen=True)
class Grid:
    """XY coordinates in physical µm. Arrays are YX. Origins are pixel corners."""

    shape: tuple[int, int]
    pitch: float
    x0: float = 0.0
    y0: float = 0.0

    def __post_init__(self):
        require(len(self.shape) == 2 and all(int(n) == n and n > 0 for n in self.shape), "Invalid grid")
        require(np.isfinite(self.pitch) and self.pitch > 0, "Bad pixel pitch")

    @property
    def origin(self):
        return np.array([self.x0, self.y0])

    def pixel(self, xy):
        return (np.asarray(xy) - self.origin) / self.pitch - 0.5

    def physical(self, index):
        return self.origin + (np.asarray(index) + 0.5) * self.pitch

    def contains(self, xy):
        a = (np.asarray(xy) - self.origin) / self.pitch
        return ((a >= 0) & (a < np.array(self.shape[::-1]))).all(axis=-1)

    def to_dict(self):
        return dict(
            shape=list(map(int, self.shape)),
            pitch=float(self.pitch),
            x0=float(self.x0),
            y0=float(self.y0),
        )

    @property
    def extent(self):
        h, w = self.shape
        return [self.x0, self.x0 + self.pitch * w, self.y0 + self.pitch * h, self.y0]


def ome(path):
    with tifffile.TiffFile(path) as f:
        page = f.pages[0]
        xml = ElementTree.fromstring(page.description)
        p = xml.find(".//{*}Pixels")
        xy = [float(p.attrib[f"PhysicalSize{k}"]) for k in "XY"]
        require(all(p.attrib[f"PhysicalSize{k}Unit"] == "µm" for k in "XY"), "OME units must be µm")
        require(xy[0] == xy[1], "Anisotropic OME")
        require(p.get("SizeZ") == p.get("SizeT") == "1", "Need focused image")
        c = p.findall("{*}Channel")
        require(
            c[0].get("Name") == "DAPI" and page.ndim == 2 and page.dtype == "uint16", "Not Xenium DAPI"
        )
        ids = [
            t.find("{*}UUID").get("FileName")
            for t in p.findall("{*}TiffData")
            if t.get("FirstC", "0") == "0"
        ]
        require(ids == [path.name], "Wrong channel")
        require(
            page.tags.valueof(274, 1) == 1 and page.shape == (int(p.get("SizeY")), int(p.get("SizeX"))),
            "Transposed, rotated or invalid OME",
        )
        planes = [dict(t.attrib) for t in p.findall("{*}Plane") if t.get("TheC", "0") == "0"]
        return dict(
            shape=list(page.shape),
            pitch_um=xy[0],
            origin_um=[0.0, 0.0],
            direction="x right, y down",
            focus_ifd=0,
            planes=planes,
            file_uuid=xml.get("UUID"),
            channels=[x.get("Name") for x in c],
            pyramid=[list(page.shape)] + [list(z.shape) for z in page.pages],
        )


def dapi(path, level=2):
    """Select only C0 in the multifile OME set. Do not ask tifffile for missing channels."""
    m = ome(path)
    with tifffile.TiffFile(path) as f:
        page = f.pages[0] if level == 0 else f.pages[0].pages[level - 1]
        im = page.asarray(maxworkers=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 2))))
    return im, Grid(im.shape, m["pitch_um"] * 2**level)


def native_window(path, xy_um, size_um):
    """Decode only the native JPEG2000 tiles intersecting a requested field."""
    m = ome(path)
    pitch = m["pitch_um"]
    tl = np.floor(np.array(xy_um) / pitch).astype(int)
    br = np.ceil((np.array(xy_um) + size_um) / pitch).astype(int)
    require((tl >= 0).all() and (br <= np.array(m["shape"][::-1])).all(), "Window outside image")
    x0, y0 = tl
    x1, y1 = br
    out = np.empty((y1 - y0, x1 - x0), np.uint16)
    n = 0
    with tifffile.TiffFile(path) as f:
        p = f.pages[0]
        w, h = p.tilewidth, p.tilelength
        nx = (p.imagewidth + w - 1) // w
        for v in range(y0 // h, (y1 - 1) // h + 1):
            for u in range(x0 // w, (x1 - 1) // w + 1):
                i = v * nx + u
                f.filehandle.seek(p.dataoffsets[i])
                tile = p.decode(f.filehandle.read(p.databytecounts[i]), i)[0]
                x, y = u * w, v * h
                l, r = max(x0, x), min(x1, x + w)
                t, b = max(y0, y), min(y1, y + h)
                out[t - y0 : b - y0, l - x0 : r - x0] = tile[0, t - y : b - y, l - x : r - x, 0]
                n += (b - t) * (r - l)
    require(n == out.size, "Incomplete region")
    return out, Grid(out.shape, pitch, x0 * pitch, y0 * pitch)


def resample(src, source: Grid, target: Grid, discrete=False):
    """Map output centres into original centres, preserving physical origins."""
    q = target.pitch / source.pitch
    dx, dy = source.pixel(target.physical([0, 0]))
    warp = np.array([[q, 0, dx], [0, q, dy]], np.float64)
    mode = cv2.INTER_NEAREST if discrete else cv2.INTER_LINEAR
    return cv2.warpAffine(
        src, warp, tuple(map(int, target.shape[::-1])), flags=mode | cv2.WARP_INVERSE_MAP
    )


def get_transcripts(p, cells, measured, grid):
    counts = np.zeros((len(cells), len(STREAM)), np.int32)
    all_q20 = np.zeros(len(cells), np.int32)
    ix = pd.Index(cells.cell_id)
    require(ix.is_unique, "Duplicate raw cell key")
    qc = np.zeros((len(STREAM), 5), np.int64)
    data = []
    n_gene = n_q20 = n_unassigned = n_error = 0
    fields = ["cell_id", "feature_name", "x_location", "y_location", "qv", "is_gene"]
    f = pq.ParquetFile(p)
    for batch in f.iter_batches(250_000, columns=fields, use_threads=False):
        gene = pc.fill_null(batch["is_gene"], False).to_numpy(zero_copy_only=False)
        q = batch["qv"].to_numpy()
        good = (q >= 20) & gene
        n_gene += gene.sum()
        n_q20 += good.sum()
        # Dictionary encode within row batches to avoid materialising all transcripts.
        ids = pc.dictionary_encode(batch["cell_id"])
        raw_index = ix.get_indexer(ids.dictionary.to_pylist())
        assigned = raw_index[ids.indices.to_numpy()]
        n_unassigned += np.sum(good & (assigned < 0))
        unassigned = np.array([s == "UNASSIGNED" for s in ids.dictionary.to_pylist()])[
            ids.indices.to_numpy()
        ]
        n_error += np.sum(good & (assigned < 0) & ~unassigned)
        all_q20 += np.bincount(assigned[good & (assigned >= 0)], minlength=len(ix)).astype(np.int32)
        names = pc.dictionary_encode(batch["feature_name"])
        lookup = pd.Index(STREAM).get_indexer(names.dictionary.to_pylist())
        feature = lookup[names.indices.to_numpy()]
        take = np.flatnonzero(gene & (feature >= 0))
        xy = np.column_stack([batch[k].to_numpy()[take] for k in ("x_location", "y_location")])
        inside = grid.contains(xy)
        known = assigned[take] >= 0
        ok = good[take] & inside
        j = feature[take]
        for col, mask in enumerate((np.ones(len(j), bool), good[take], ok, ok & known, ~inside)):
            qc[:, col] += np.bincount(j[mask], minlength=len(STREAM))
        np.add.at(counts, (assigned[take[ok & known]], j[ok & known]), 1)
        # CCL19 is counted for panel QC only and never exported to the model store.
        use = ok & (j < 3)
        data.append(
            pd.DataFrame(
                {
                    "gene": np.array(TARGETS[:3])[j[use]],
                    "x_um": xy[use, 0],
                    "y_um": xy[use, 1],
                    "qv": q[take[use]],
                }
            )
        )
    audit = []
    for j, name in enumerate(STREAM):
        if name not in measured:
            require(qc[j, 0] == 0, "Transcript outside panel")
        audit.append(
            dict(
                gene=name,
                measured=name in measured,
                n_all=qc[j, 0] if name in measured else None,
                n_q20=qc[j, 1] if name in measured else None,
                n_in_image_q20=qc[j, 2] if name in measured else None,
                n_assigned_q20=qc[j, 3] if name in measured else None,
                n_outside=qc[j, 4] if name in measured else None,
            )
        )
    stat = dict(
        n_rows=f.metadata.num_rows,
        n_genic=int(n_gene),
        n_genic_q20=int(n_q20),
        n_unassigned_q20=int(n_unassigned),
        n_invalid_cell_id_q20=int(n_error),
        n_counts_disagree=int((all_q20 != cells.transcript_counts.to_numpy()).sum()),
    )
    return (
        pd.DataFrame(counts, columns=STREAM),
        pd.concat(data, ignore_index=True),
        pd.DataFrame(audit),
        stat,
    )


def marker_calls(counts):
    """Fixed lineage evidence without using reference transfer or nonvascular outcomes."""
    core = counts[list(ENDOTHELIAL)]
    distinct = (core > 0).sum(axis=1)
    blood = counts[list(BLOOD)].sum(axis=1)
    lymph = counts[list(LYMPH)]
    l1 = (lymph.PROX1 >= 1) & (lymph.FLT4 + lymph.PDPN + lymph.LYVE1 >= 1)
    l2 = (lymph.FLT4 >= 1) & (lymph.PDPN >= 1)
    l = l1 | l2
    support = (distinct >= 2) & (core.sum(axis=1) >= 3)
    pan = core[["CDH5", "CLDN5", "ROBO4", "ADGRL4", "TIE1"]].sum(axis=1) > 0
    plausible = (distinct >= 2) | (core.sum(axis=1) >= 3) | l
    lymphatic = l & (support | (pan & (lymph.PROX1 > 0))) & (blood < 2)
    vein = support & pan & ~l & (lymph.PROX1 == 0) & ((core.sum(axis=1) >= 4) | (blood > 0))
    return np.select([lymphatic, vein, plausible], ["lymphatic", "blood", "uncertain"], default="other")


def polygons(path, ids):
    """Keep every nucleus label. Record any repair and preserve the original vertex files."""
    d = pd.read_parquet(path)
    require(set(["cell_id", "label_id", "vertex_x", "vertex_y"]) <= set(d), "Wrong polygon schema")
    require(set(d.cell_id) <= set(ids), "Unmatched vertices")
    index = d.label_id.to_numpy()
    group = np.r_[0, np.flatnonzero(index[1:] != index[:-1]) + 1]
    require(len(group) == len(np.unique(index)), "Noncontiguous polygon labels")
    lengths = np.diff(np.r_[group, len(d)])
    rows = d.iloc[group][["cell_id", "label_id"]].reset_index(drop=True)
    xy = d[["vertex_x", "vertex_y"]].to_numpy(dtype=float)
    ok = (lengths >= 3) & np.logical_and.reduceat(np.isfinite(xy).all(1), group)
    rows["invalid_ring"] = ~ok
    keep = np.repeat(ok, lengths)
    rings = shapely.linearrings(xy[keep], indices=np.repeat(np.arange(ok.sum()), lengths[ok]))
    polys = shapely.polygons(rings)
    damaged = ~shapely.is_valid(polys)
    polys[damaged] = shapely.make_valid(polys[damaged])
    g = np.full(len(rows), None, dtype=object)
    g[ok] = polys
    rows["repaired"] = False
    rows.loc[ok, "repaired"] = damaged
    rows["area_poly_um2"] = shapely.area(g)
    rows["geometry"] = shapely.to_wkb(g)
    centroid = shapely.centroid(g)
    rows["x_um"] = shapely.get_x(centroid)
    rows["y_um"] = shapely.get_y(centroid)
    return rows


def nucleus_qc(im, grid, nuclei):
    xy = nuclei[["x_um", "y_um"]].to_numpy()
    xy = xy[grid.contains(xy)]
    x, y = np.floor(grid.pixel(xy) + 0.5).astype(int).T
    n = len(x)
    require(n > 0, "No nuclei")
    s = dict(
        native=float(im[y, x].mean()),
        flip_x=float(im[y, im.shape[1] - x - 1].mean()),
        flip_y=float(im[im.shape[0] - 1 - y, x].mean()),
    )
    keep = (x < im.shape[0]) & (y < im.shape[1])
    s.update(
        xy_swapped=float(im[x[keep], y[keep]].mean()) if keep.any() else 0.0,
        nuclear_in_fov=n,
        all_nuclei=len(nuclei),
        roundtrip_error_um=float(np.abs(grid.physical(grid.pixel(xy)) - xy).max()),
    )
    s["pass_xy"] = (
        s["native"] > max(s[k] for k in ["flip_x", "flip_y", "xy_swapped"]) * 1.15
        and n / len(nuclei) > 0.98
    )
    return s


def prepare_region(bundle, force=False):
    src = RAW / "S-BIAD3788" / bundle
    dst = output_dir(PREP / bundle)
    paths = [
        src / k
        for k in (
            *BOUNDARIES,
            "experiment.xenium",
            "gene_panel.json",
            "cells.parquet",
            "transcripts.parquet",
            "morphology_focus/" + DAPI,
        )
    ]
    sources = {}
    for p in paths:
        rec = readj(receipt(p))
        verify_file(p, rec["bytes"], rec["sha256"])
        sources[label(p)] = rec["sha256"]
    key = digest([sources, sha(__file__), sha(Path(__file__).with_name("metadata.py"))])
    if (dst / "qc.json").exists() and not force:
        q = readj(dst / "qc.json")
        if q["key"] == key and all(sha(dst / k) == h for k, h in q["artifacts"].items()):
            return q
    exp = readj(src / "experiment.xenium")
    panel = panel_info(src / "gene_panel.json")
    require(panel["panel_id"] == exp["panel_design_id"], "Panel mismatch")
    m = ome(paths[-1])
    require(abs(m["pitch_um"] - exp["pixel_size"]) < 1e-7, "OME and experiment disagree")
    grid = Grid(tuple(m["shape"]), m["pitch_um"])
    cells = pd.read_parquet(src / "cells.parquet")
    require(
        len(cells) == exp["num_cells"] and cells.cell_id.is_unique,
        "Unexpected number of segmented cells",
    )
    z = readj(src / "gene_panel.json")["payload"]["targets"]
    measured = {t["type"]["data"]["name"] for t in z if t["type"]["descriptor"] == "gene"}
    counts, tx, qc, stat = get_transcripts(src / "transcripts.parquet", cells, measured, grid)
    require(
        stat["n_invalid_cell_id_q20"] == 0 and stat["n_counts_disagree"] == 0, "Q20 assignment mismatch"
    )
    seg = cells.segmentation_method.value_counts(dropna=False).to_dict()
    cells = cells.rename(
        columns={
            "x_centroid": "x_um",
            "y_centroid": "y_um",
            "cell_area": "area_um2",
            "nucleus_area": "nucleus_area_um2",
        }
    )
    cells["call"] = marker_calls(counts)
    cells["mural_evidence"] = counts.RGS5 >= 2
    cells["epi_evidence"] = (counts[list(EPITHELIAL)].sum(axis=1) >= 3) & (
        (counts[list(EPITHELIAL)] > 0).sum(axis=1) >= 2
    )
    cells["in_fov"] = grid.contains(cells[["x_um", "y_um"]])
    nuc = polygons(src / "nucleus_boundaries.parquet", cells.cell_id)
    pol = polygons(src / "cell_boundaries.parquet", cells.cell_id)
    require(pol.cell_id.is_unique, "Ambiguous cell geometry")
    cells = cells.merge(pol.drop(columns=["x_um", "y_um"]), on="cell_id", validate="1:1", how="left")
    im, g = dapi(paths[-1], 2)
    orientation = nucleus_qc(im, g, nuc)
    require(orientation["pass_xy"], "Unverified native axes")
    stat.update(
        dict(
            n_cells=len(cells),
            n_nuclei=len(nuc),
            n_cells_missing_polygons=int(cells.geometry.isna().sum()),
            n_cells_missing_nuclei=int((~cells.cell_id.isin(nuc.cell_id)).sum()),
            n_out_of_fov=int((~cells.in_fov).sum()),
            n_repaired=int(pol.repaired.sum()),
            n_nucleus_repaired=int(nuc.repaired.sum()),
            n_degenerate=int((~(pol.area_poly_um2 > 0)).sum()),
            segmentation=seg,
        )
    )
    names = []
    for frame, name in ((tx, "transcripts"), (cells, "cells"), (nuc, "nuclei"), (qc, "gene_qc")):
        frame.to_parquet(dst / (name + ".tmp"), compression="zstd", index=False)
        (dst / (name + ".tmp")).replace(dst / (name + ".parquet"))
        names.append(name + ".parquet")
    q = dict(
        ome=m,
        orientation=orientation,
        stats=stat,
        bundle=bundle,
        panel_id=panel["panel_id"],
        measured=sorted(measured & set(STREAM)),
        key=key,
        sources=sources,
        artifacts={k: sha(dst / k) for k in names},
    )
    writej(dst / "qc.json", q)
    return q
