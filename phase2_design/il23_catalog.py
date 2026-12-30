"""Check the IL23 spatial archive using metadata only.

Run with Python 3.9+ and curl. Use --fetch only to obtain missing metadata.
Rebuild an aggregate JSON inventory from a cached record and byte ranges
without opening expression matrices, images or molecule tables. Save only
the inventory to the report. Keep all partial ZIP data on local storage.
"""

import argparse
import hashlib
import io
import json
import struct
import subprocess
import zipfile
import zlib
from pathlib import Path

DOI = "10.5281/zenodo.18417998"
URL = "https://zenodo.org/api/records/18417998"
REGIONS = ("A1", "A2", "B1", "B2", "C1", "C2")
EXPECTED = (
    "cell_boundaries.parquet",
    "cell_feature_matrix.h5",
    "cells.parquet",
    "gene_panel.json",
    "experiment.xenium",
    "morphology.ome.tif",
    "nucleus_boundaries.parquet",
    "transcripts.csv.gz",
    "transcripts.parquet",
)
TAIL_SIZE, META_SIZE = 65536, 10000
MARKERS = [
    "CDH5",
    "CLDN5",
    "ERG",
    "TIE1",
    "ADGRL4",
    "PDGFRA",
    "VWF",
    "PLVAP",
    "ICAM1",
    "SELP",
    "VCAM1",
    "SELE",
    "COL1A1",
    "DCN",
    "LUM",
    "HIF1A",
    "PKM",
    "PGK1",
    "C7",
    "ABCA6",
    "ABCA8",
    "THBS1",
    "ACTA2",
    "CD3E",
    "CD3G",
    "CCR7",
    "IL13",
    "PROX1",
    "FLT4",
    "PDPN",
    "LYVE1",
    "ACKR1",
    "CCL21",
    "CCL19",
    "PECAM1",
    "SOD2",
    "RGCC",
    "APLN",
    "EMCN",
    "TRAC",
    "CD3D",
    "CD4",
    "CD8A",
    "IL17A",
    "PTPRC",
    "CD1C",
    "LAMP3",
    "IL34",
    "C3",
    "APOE",
    "CXCL12",
    "ADRA2B",
    "CCL26",
    "CCL17",
    "LEPR",
    "MYH11",
    "RGS5",
    "PDGFRB",
    "MCAM",
    "COL4A1",
    "SELENOP",
    "KDR",
    "F13A1",
    "MRC1",
    "CD68",
    "CD163",
    "SIGLEC6",
    "TAGLN",
    "COL6A1",
]


MARKERS.extend(
    " ".join(json.loads(Path(__file__).with_name("markers.json").read_bytes()).values()).split()
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class ZipTail(io.BytesIO):
    """Use original ZIP offsets even when only the final block is cached."""

    def __init__(self, data, file_size):
        super().__init__(data)
        self.start = file_size - len(data)

    def tell(self):
        return self.start + super().tell()

    def seek(self, offset, whence=0):
        pos = offset - self.start if whence == 0 else offset
        return self.start + super().seek(pos, whence)


def read_block(path, url, fetch, offset=0, n=None):
    if not path.is_file() and fetch:
        args = [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "--connect-timeout",
            "25",
            "--max-time",
            "60",
            "--max-filesize",
            str(n or 262144),
        ]
        if n:
            args += ["-r", f"{offset}-{offset + n - 1}"]
        data = subprocess.check_output([*args, url])
        require(n is None or len(data) == n, f"Bad range for {path.name}")
        path.write_bytes(data)
    result = path.read_bytes()
    require(n is None or len(result) == n, f"Bad cache for {path.name}")
    return result


def extract(data, start, info):
    """Cross-check local ZIP header, central directory, decompressed length and CRC."""
    require(
        info.compress_type == zipfile.ZIP_DEFLATED and info.file_size < 500000,
        "Unexpected metadata storage",
    )
    i = info.header_offset - start
    signature, _, _, method, _, _, crc, compressed, raw, name, extra = struct.unpack_from(
        "<IHHHHHIIIHH", data, i
    )
    require(signature == 0x04034B50 and method == info.compress_type, "Bad local header")
    require(
        (crc, compressed, raw) == (info.CRC, info.compress_size, info.file_size),
        "Disagreement with central directory",
    )
    require(data[i + 30 : i + 30 + name].decode("utf-8") == info.filename, "Bad member name")
    j = i + 30 + name + extra
    payload = zlib.decompress(data[j : j + compressed], -15)
    require(len(payload) == raw and zlib.crc32(payload) == crc, "Bad member content")
    return payload


def audit(cache, fetch=False):
    record = json.loads(read_block(cache / "jiang_record.json", URL, fetch))
    require(record["metadata"]["doi"] == DOI, "Unexpected DOI")
    names = {f["key"]: f for f in record["files"]}
    require(len(record["files"]) == len(names) == len(REGIONS), "Unexpected release")
    rows, slides, panels, genes = [], set(), set(), set()
    for region in REGIONS:
        key = f"ROI_10391-JF-1_ROI_{region}.zip"
        obj = names[key]
        url = f"{URL}/files/{key}/content"
        size = int(obj["size"])
        tail = read_block(cache / f"{region}_tail", url, fetch, size - TAIL_SIZE, TAIL_SIZE)
        with zipfile.ZipFile(ZipTail(tail, size)) as archive:
            entries = archive.infolist()
        require(entries[0].header_offset == 0, "Unsupported archive offset")
        top = entries[0].filename
        index = {
            entry.filename[len(top) :]: entry for entry in entries if entry.filename.startswith(top)
        }
        require(len(index) == len(entries), "Unexpected directory layout")
        start = index["experiment.xenium"].header_offset
        data = read_block(cache / f"{region}_meta", url, fetch, start, META_SIZE)
        experiment = json.loads(extract(data, start, index["experiment.xenium"]))
        panel_bytes = extract(data, start, index["gene_panel.json"])
        panel = json.loads(panel_bytes)["payload"]
        require(experiment["region_name"].endswith("_ROI_" + region), "Unexpected ROI")
        require(
            experiment["preservation_method"] == "ffpe"
            and experiment["panel_design_id"] == panel["panel"]["identity"]["design_id"] == "G9P69P",
            "Unexpected assay",
        )
        slides.add(experiment["slide_id"])
        panels.add(sha256(panel_bytes))
        genes.update(
            t["type"]["data"]["name"] for t in panel["targets"] if t["type"]["descriptor"] == "gene"
        )
        rows.append(
            {
                "roi": region,
                "archive_bytes": size,
                "instrument_cells": int(experiment["num_cells"]),
                "listing": [key for key in EXPECTED if key in index and index[key].file_size > 0],
                "tail_sha256": sha256(tail),
                "metadata_offset": start,
                "metadata_sha256": sha256(data),
            }
        )
    require(len(panels) == 1 and len(genes) == 480, "Recheck panels")
    return {
        "source": f"https://zenodo.org/records/{record['id']}",
        "citation": "Dey P (2026), IL23, Zenodo, " + DOI,
        "method": "ZIP directory listing and CRC-checked experiment.xenium and gene_panel.json only",
        "limits": "No donor, biopsy or visit linkage inferred. No image, matrix or transcript records examined.",
        "slide_count": len(slides),
        "preservation": "FFPE",
        "panel_id": "G9P69P",
        "panel_sha256": next(iter(panels)),
        "target_count": len(genes),
        "selected_present": sorted(set(MARKERS) & genes),
        "selected_absent": sorted(set(MARKERS) - genes),
        "metadata_bytes_per_region": META_SIZE,
        "tail_bytes_per_region": TAIL_SIZE,
        "instrument_cells": sum(r["instrument_cells"] for r in rows),
        "region_count": len(rows),
        "archive_bytes": sum(r["archive_bytes"] for r in rows),
        "files_present": {name: sum(name in row["listing"] for row in rows) for name in EXPECTED},
        "inputs_sha256": sha256(json.dumps(rows, sort_keys=True).encode()),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path("runs/cache/phase2_lit/skin"))
    cli.add_argument("--fetch", action="store_true", help="Download missing catalog and metadata ranges")
    args = cli.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    print(json.dumps(audit(args.cache, args.fetch), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
