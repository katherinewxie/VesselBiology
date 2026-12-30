"""Reconcile public normal-skin and melanoma metadata. No expression matrices or outcomes.

Only instrument feature lists, sample or cell keys, coordinate validity and public
assay flags enter this audit. The counters never export donor or cellular keys.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq

from .freeze import OUT, ROOT, read, require, sha

BASE = ROOT / "runs/cache/phase2_lit"
NORMAL = BASE / "normal"
MEL = BASE / "melanoma"
NORMAL_SHEET = "https://pmc-oa-opendata.s3.amazonaws.com/PMC13083264.1/41588_2026_2552_MOESM3_ESM.xlsx"
MEL_SHEET = (
    "https://static-content.springer.com/esm/art%3A10.1186%2Fs12943-026-02781-9/"
    "MediaObjects/12943_2026_2781_MOESM1_ESM.xlsx"
)
BIA = "https://www.ebi.ac.uk/biostudies/api/v1/studies/S-BIAD2376/files?limit=500&offset="
MERFISH = "https://zenodo.org/api/records/16795569"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE316nnn/GSE316387/soft/GSE316387_family.soft.gz"
MARKERS = set(" ".join(read(Path(__file__).with_name("markers.json")).values()).split())


def obtain(p, url, fetch, limit, span=None):
    if not p.exists() and fetch:
        p.parent.mkdir(exist_ok=True, parents=True)
        command = [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "--connect-timeout",
            "25",
            "--max-time",
            "80",
            "--max-filesize",
            str(limit),
        ]
        if span:
            command.extend(["-r", f"{span[0]}-{span[1] - 1}"])
        data = subprocess.check_output(command + [url])
        require(len(data) <= limit and (not span or len(data) == span[1] - span[0]), "Invalid response")
        p.write_bytes(data)
    require(0 < p.stat().st_size <= limit, "Unexpected file length")
    return p


def worksheet(path, number, needed):
    with zipfile.ZipFile(path) as z:
        text = ["".join(n.itertext()) for n in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        for r in ET.fromstring(z.read(f"xl/worksheets/sheet{number}.xml")).find("{*}sheetData"):
            values = {}
            for cell in r:
                k = re.sub(r"\d", "", cell.get("r"))
                v = cell.findtext("{*}v")
                if k in needed and v:
                    values[k] = text[int(v)].strip() if cell.get("t") == "s" else v
            if values:
                yield values


class Lookup(io.RawIOBase):
    """Bounded seekable access to the sample dictionary of the public H5AD file."""

    block = 65536

    def __init__(self, size, fetch):
        self.size, self.fetch = size, fetch
        self.offset, self.blocks = 0, {}

    def seek(self, offset, whence=0):
        self.offset = offset + [0, self.offset, self.size][whence]
        return self.offset

    def tell(self):
        return self.offset

    def readable(self):
        return True

    def seekable(self):
        return True

    def readinto(self, b):
        require(len(b) <= self.block, "Only dictionary reads permitted")
        st, en = self.offset, min(self.size, self.offset + len(b))
        if st >= en:
            return 0
        while self.offset < en:
            i = self.offset // self.block
            if i not in self.blocks:
                require(len(self.blocks) < 24, "Check HDF5 layout")
                start, end = i * self.block, min((i + 1) * self.block, self.size)
                p = obtain(
                    BASE / "skin" / f"rs_adata_{i}",
                    MERFISH + "/files/merfish.integrated_annotated.h5ad/content",
                    self.fetch,
                    self.block,
                    (start, end),
                )
                self.blocks[i] = p.read_bytes()
            segment = self.blocks[i][self.offset - i * self.block : en - i * self.block]
            require(segment, "Partial HDF5 block")
            b[self.offset - st : self.offset - st + len(segment)] = segment
            self.offset += len(segment)
        return en - st


def normal(fetch):
    workbook = obtain(NORMAL / "normal.xlsx", NORMAL_SHEET, fetch, 19_000_000)
    require(
        sha(workbook) == "96e5e0325414ecef5ea455180bf14f015d5b96d84fd430b6b69a416f69ecb1b9",
        "Normal cohort workbook changed",
    )
    rows = list(worksheet(workbook, 1, "ABHNQWXY"))
    require(rows[1]["A"] == "sample_barcode" and rows[1]["W"] == "gene_panel", "Wrong sample table")
    samples = {r["A"]: r for r in rows[2:]}
    features = list(worksheet(workbook, 2, "AB"))[2:]
    designs = {k: {r["A"] for r in features if r["B"] in ("Both", k)} for k in ("NSv1", "NSv2")}
    require(len(samples) == len(rows) - 2 == 116 and len(features) == 562, "Normal roster changed")
    listing = []
    for i in range(3):
        f = obtain(NORMAL / f"ebi{i:02d}.json", BIA + str(500 * i), fetch, 512_000)
        page = read(f)
        require(page["pagination"]["offset"] == len(listing), "Incomplete catalog")
        listing.extend(page["items"])
    require(
        len(listing) == len({r["path"] for r in listing}) == page["pagination"]["total"]
        and all(r["file_owner"] == "S-BIAD2376" for r in listing),
        "Wrong accession",
    )
    files = {r["path"] for r in listing if int(r["Size"]) > 0}
    record = read(obtain(NORMAL / "record.json", MERFISH, fetch, 128000))
    obj = next(f for f in record["files"] if f["key"] == "merfish.integrated_annotated.h5ad")
    require(obj["size"] == 3280003238, "Changed MERFISH data object")
    reader = Lookup(obj["size"], fetch)
    with h5py.File(reader, "r") as h:
        ids = set(h["obs/sample_barcode/categories"].asstr()[:])
        people = set(h["obs/donor_id/categories"].asstr()[:])
        ncells = int(h["obs/sample_barcode/codes"].shape[0])
    require(
        len(ids) == 114 and ids <= samples.keys() and {samples[k]["B"] for k in ids} == people,
        "Cannot reconcile normal metadata",
    )

    def has(k, name):
        row = samples[k]
        return f"nsatlas/merfish/{row['X']}/{row['Y']}/{name}" in files

    expected = [
        "detected_transcripts.csv",
        "cellpose_micron_space.parquet",
        "baysor_micron_space.parquet",
        "images/micron_to_mosaic_pixel_transform.csv",
    ]
    availability = {
        k: {name: sum(has(s, name) for s in subset) for name in expected}
        for k, subset in [("listed", samples), ("processed_labels", ids)]
    }
    groups = {p: [samples[k] for k in ids if samples[k]["W"] == p] for p in designs}
    return {
        "workbook": NORMAL_SHEET,
        "workbook_sha256": sha(workbook),
        "catalog": "https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD2376",
        "processed": "https://zenodo.org/records/16795569",
        "depositor_checksum": obj["checksum"],
        "catalog_entries": len(listing),
        "listed": len(samples),
        "processed_labels": len(ids),
        "metadata_digest": hashlib.sha256(
            json.dumps([sorted(files), sorted(ids)], sort_keys=True).encode()
        ).hexdigest(),
        "people": len(people),
        "cells_shape": ncells,
        "sites": len({samples[k]["H"] for k in ids}),
        "preservation": Counter(samples[k]["Q"] for k in ids),
        "tissue_source": Counter(samples[k]["N"] for k in ids),
        "designs": {
            p: {
                "targets": len(genes),
                "present": sorted(genes & MARKERS),
                "regions": len(groups[p]),
                "people": len({q["B"] for q in groups[p]}),
            }
            for p, genes in designs.items()
        },
        "shared_targets": len(set.intersection(*designs.values())),
        "shared_people": len(set.intersection(*[{q["B"] for q in t} for t in groups.values()])),
        "availability": availability,
        "limits": "H5AD category lookups and shape only. No cell counts by sample, geometry, registration or expression verified.",
    }


def melanoma(fetch):
    workbook = obtain(MEL / "suppl1.xlsx", MEL_SHEET, fetch, 128000)
    require(
        sha(workbook) == "ca07e49f0d84574f559c5492d89621dd4e0f0678282a370633902ac9edb8b408",
        "Melanoma supplement changed",
    )
    first, *values = list(worksheet(workbook, 1, "AHMNOP"))
    require(
        [first[x] for x in "AMNOP"]
        == ["Patient ID", "Xenium TMA1", "Xenium TMA2", "CODEX TMA1", "CODEX TMA1"],
        "Review assay flags",
    )
    rows = [v for v in values if v.get("A")]
    require(
        len(rows) == len({r["A"] for r in rows})
        and all(r.get(k) in ("1", None) for r in rows for k in "MNOP"),
        "Invalid tissue flags",
    )
    x = [r for r in rows if r.get("M") or r.get("N")]
    geo = obtain(MEL / "GSE316387_family.soft.gz", GEO, fetch, 128000)
    records = gzip.decompress(geo.read_bytes()).decode().split("^SAMPLE = ")[1:]
    files = [r.split("!Sample_supplementary_file = ")[1:] for r in records]
    require(len(files) == 15 and all(len(f) == 6 for f in files), "Changed region count")
    assays = Counter()
    barcodes = Counter()
    hashes = {p.name: sha(p) for p in [geo, workbook]}
    for region in files:
        for entry in region:
            url = entry.splitlines()[0].replace("ftp://", "https://")
            name = url.rsplit("/", 1)[1]
            match = re.fullmatch(r"(GSM\d+)_R\d+_\d+_(\w+\..+)", name)
            require(
                match
                and url
                == "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9451nnn/" + match[1] + "/suppl/" + name,
                "Unexpected file",
            )
            assays[match[2]] += 1
            if match[2] != "cells.parquet.gz" and name != "GSM9451441_R1_1_cell_feature_matrix.h5":
                continue
            path = obtain(MEL / name, url, fetch, 12_000_000)
            hashes[name] = sha(path)
            if name.endswith(".h5"):
                with h5py.File(path, "r") as h:
                    names = h["matrix/features/name"].asstr()[:]
                    genes = set(names[h["matrix/features/feature_type"].asstr()[:] == "Gene Expression"])
                    first_ids = set(h["matrix/barcodes"].asstr()[:])
            else:
                with gzip.open(path, "rb") as f:
                    t = pq.read_table(
                        f, columns=["cell_id", "x_centroid", "y_centroid"], use_threads=False
                    )
                ids = t["cell_id"].to_pylist()
                require(
                    len(set(ids)) == len(ids)
                    and None not in ids
                    and all(np.isfinite(t[k].to_numpy()).all() for k in ("x_centroid", "y_centroid")),
                    "Invalid coordinate or barcode",
                )
                if name.startswith("GSM9451441_"):
                    first_table = set(ids)
                barcodes.update(ids)
    require(first_ids == first_table and len(genes) == 5001, "First assay doesn't match")
    return {
        "workbook": MEL_SHEET,
        "geo": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE316387",
        "sha256": hashes,
        "subjects": len(rows),
        "xenium_flag": len(x),
        "tma_flags": {k: sum(bool(r.get(k)) for r in rows) for k in "MNOP"},
        "xenium_tissue": Counter(r["H"] for r in x),
        "both_xenium_arrays": sum(bool(r.get("M") and r.get("N")) for r in x),
        "also_codex": sum(bool(r.get("O") or r.get("P")) for r in x),
        "regions": len(records),
        "no_treatment": sum("treatment: No_Treatment" in r for r in records),
        "formats": assays,
        "rows": sum(barcodes.values()),
        "unique_barcodes": len(barcodes),
        "reused_twice": sum(n == 2 for n in barcodes.values()),
        "max_reuse": max(barcodes.values()),
        "first_assay": {
            "GSM": "GSM9451441",
            "targets": len(genes),
            "present": sorted(genes & MARKERS),
            "verified_cell_keys": len(first_table),
        },
        "limits": "Array flags precede exclusions. No post-QC person or outcome linkage. One H5 feature list verified.",
    }


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", choices=["normal", "melanoma"])
    cli.add_argument("--fetch", action="store_true")
    opt = cli.parse_args()
    out = (normal if opt.study == "normal" else melanoma)(opt.fetch)
    path = OUT / (opt.study + ".json")
    if path.exists():
        require(out == read(path), "Study metadata changed")
    else:
        path.write_text(json.dumps(out, sort_keys=True, indent=2) + "\n")
    print(opt.study, sha(path))
