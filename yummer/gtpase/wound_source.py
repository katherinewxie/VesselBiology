"""Cache and inventory only the control skin libraries of GSE280067 and GSE297449.

From the ArborST checkout run these in order with XHX_LAB CPU resources.

  sbatch --parsable --wait --array=0-19%3 yummer/run.sbatch yummer.gtpase.wound_source fetch
  sbatch --parsable --wait yummer/run.sbatch yummer.gtpase.wound_source

The second step verifies the local files without a network connection. Cell Ranger
filtered counts precede the authors' additional QC. No target expression is queried.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from arborst.common import require, sha

from ..core import private
from .base import TARGETS, WORK, finish, tab

FOLDER = WORK / "wound_source"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/"
MOUSE = "GSE280067"
POOLED = "GSE297449"
SOFT = {
    MOUSE: "01dfbdd0efd3433ee040b798cf16c459d0e06da875dab2906517d337ac898f66",
    POOLED: "7a817012f20c9306c1652ee1947a6dc0940194857a2f20e226c6448645fbe152",
}
LITERATURE = {
    MOUSE: "https://pmc.ncbi.nlm.nih.gov/articles/PMC11665584/",
    "methods": "https://pmc-oa-opendata.s3.amazonaws.com/PMC11665584.1/jciinsight-9-182844-s158.pdf",
    POOLED: "https://pmc.ncbi.nlm.nih.gov/articles/PMC12680048/",
}
PINS = {
    "GSM8586882_8w_Skin_D0_Female_Control_1_filtered_barcodes.tsv.gz": "95257a65e311f9db4fbac1e82e9a8bea3cfc5464109a851e9f84b91e84e819bc",
    "GSM8586882_8w_Skin_D0_Female_Control_1_filtered_features.tsv.gz": "de34a0eb49b8767c9e7e9e7ffe07f66e0120965a7954d4c13098a7c112837567",
    "GSM8586882_8w_Skin_D0_Female_Control_1_filtered_matrix.mtx.gz": "4aa989fb094894d3b61b1b228cdb991082bf92f67c8dc28d551c07a0a3c92ca3",
    "GSM8586883_8w_Skin_D0_Female_Control_2_filtered_barcodes.tsv.gz": "ef932433e44186f4b94f7fa642ed9019efce252b4bed2e2b817581634136f9ad",
    "GSM8586883_8w_Skin_D0_Female_Control_2_filtered_features.tsv.gz": "94279d7197eba83aaf74cd91a447ff64d031527341e46d3ceae0105a24a7364e",
    "GSM8586883_8w_Skin_D0_Female_Control_2_filtered_matrix.mtx.gz": "0240349bc138941891ffc0deee11f940b9bac7290d9d05f7688728c32fd40b19",
    "GSM8586884_8w_Skin_D0_Female_Control_3_filtered_barcodes.tsv.gz": "1f93b4ae2f4daa452b32c13d622f0fe88770dea3868f46338e2eca7d9661d1f4",
    "GSM8586884_8w_Skin_D0_Female_Control_3_filtered_features.tsv.gz": "d2e251639ddb61ff1579d1f19e96c70db06da837ee17143aba2303578835bea1",
    "GSM8586884_8w_Skin_D0_Female_Control_3_filtered_matrix.mtx.gz": "d238dfd36b7394cc91a453c50e29fd46bf320fb916da0df98624c5c7ac87bc98",
    "GSM8586885_8w_Skin_D0_Female_Control_4_filtered_barcodes.tsv.gz": "7b84b5f698544996f85623b864ab5c14f4e4e7277b9a9bf9a2be85f08ac57412",
    "GSM8586885_8w_Skin_D0_Female_Control_4_filtered_features.tsv.gz": "1e98024760d8841d598eae5bb06d881b94d8ae9b85185a35d051a0b407c98405",
    "GSM8586885_8w_Skin_D0_Female_Control_4_filtered_matrix.mtx.gz": "54efe3bf777c38836c90c4c0d625d4fa0ebcda75c70ad19ac73c68f85d7ee3c7",
    "GSM8586886_8w_Skin_D0_Female_Control_5_filtered_barcodes.tsv.gz": "aec9079854c683087d7ca5476aadfe33bd0165d7081a761b3e42f9bb3ec72b1c",
    "GSM8586886_8w_Skin_D0_Female_Control_5_filtered_features.tsv.gz": "e8473285d9d4db4be99565fc66a8f9b13d99ed600c8248aa81b97a1609b3d385",
    "GSM8586886_8w_Skin_D0_Female_Control_5_filtered_matrix.mtx.gz": "180370371589e18710ca90cc1012cb62fa7b214091e9386f26aff2d198a20009",
    "GSM8586891_8w_Skin_D0_Male_Control_1_filtered_barcodes.tsv.gz": "c440bfa577e8fc2e953721a0168509e559924a9f21083876dd1e1b6155610f59",
    "GSM8586891_8w_Skin_D0_Male_Control_1_filtered_features.tsv.gz": "87645f1b871fe4707aeb013653d9d9735c0d9c17d62b98f6f468dc474ca595b5",
    "GSM8586891_8w_Skin_D0_Male_Control_1_filtered_matrix.mtx.gz": "4ff8b9e46ef72ce59b7924bdd77505c7c92a112b189722a7773734fc504167d5",
    "GSM8586892_8w_Skin_D0_Male_Control_2_filtered_barcodes.tsv.gz": "0d218a81f53240920f69dbad6ecfbc1325fcfd136626f45d38a0109576563a4a",
    "GSM8586892_8w_Skin_D0_Male_Control_2_filtered_features.tsv.gz": "c16086b4d942f31b4aac492ae97c627839de7d43ec4a780c34d126808e0a524c",
    "GSM8586892_8w_Skin_D0_Male_Control_2_filtered_matrix.mtx.gz": "f8f1654bb7e84b089160bd373f284c2182730d5ee9ad327b811f7437068c513b",
    "GSM8586893_8w_Skin_D0_Male_Control_3_filtered_barcodes.tsv.gz": "c3cba8233aeaefa3f3a122557f2c4aa657e88ae73fe61c59eecda1303a3f00ad",
    "GSM8586893_8w_Skin_D0_Male_Control_3_filtered_features.tsv.gz": "450f4f1dd867cd5d529eb46c08d7e544576da6ab8d81394c61a1949ce9d15ce9",
    "GSM8586893_8w_Skin_D0_Male_Control_3_filtered_matrix.mtx.gz": "fb3d18a7467536658e3a73fbd529ed6115f42d88aa553dc7b1b12f97abf618a4",
    "GSM8586898_8w_Skin_D4_Female_Control_1_filtered_barcodes.tsv.gz": "a12e2934f0479122042d86800fa0d93e6256ba037189b49d4ec1c607364f87eb",
    "GSM8586898_8w_Skin_D4_Female_Control_1_filtered_features.tsv.gz": "62bfe2512bf2d657a415e32048c8865de5a65a3bc91399d182820d27d3f4298c",
    "GSM8586898_8w_Skin_D4_Female_Control_1_filtered_matrix.mtx.gz": "38441b39f31fbcc9a3f969656dd3396a31ff5dc6ce45b03e74f4f6979944463e",
    "GSM8586899_8w_Skin_D4_Female_Control_2_filtered_barcodes.tsv.gz": "fbc14bc9c113cd0bc7b170143fe1b996b6988e999196f84df184be680c38100b",
    "GSM8586899_8w_Skin_D4_Female_Control_2_filtered_features.tsv.gz": "33f409139a9aa9ac41fa01c987bfbca2e351924bd8da61bf17fed959a7a0ad2c",
    "GSM8586899_8w_Skin_D4_Female_Control_2_filtered_matrix.mtx.gz": "18ce340a8be55170bc9fb2323adb5610db23ab2d452229e9b96634a7faf36dbb",
    "GSM8586900_8w_Skin_D4_Female_Control_3_filtered_barcodes.tsv.gz": "3172ba8bd8c74e1d2f7b99b12c37602a750ba1c997aa162cad637f8ad16fecd5",
    "GSM8586900_8w_Skin_D4_Female_Control_3_filtered_features.tsv.gz": "6009fd7981e40315a2bb2c32e3c57445b6fb01dbcc89acf58f61644ef5fd9820",
    "GSM8586900_8w_Skin_D4_Female_Control_3_filtered_matrix.mtx.gz": "ca19175a14a839053f6df625d0db481fc52a44329c9990827b4d58d0f6a5e574",
    "GSM8586901_8w_Skin_D4_Female_Control_4_filtered_barcodes.tsv.gz": "2c913e82e6b1b4a0fd95bd9a106a9d71f7400d5cd022be5716ff83d026ada0ad",
    "GSM8586901_8w_Skin_D4_Female_Control_4_filtered_features.tsv.gz": "46ea1a1fe7f6f736f218ee73d373d68435cf8acda2461dfae7239872c2f80b3d",
    "GSM8586901_8w_Skin_D4_Female_Control_4_filtered_matrix.mtx.gz": "72fccb6bc18d30838021e3e9334bd9e014bd08a2bf9780b29ad36b97aae506dd",
    "GSM8586906_8w_Skin_D4_Male_Control_1_filtered_barcodes.tsv.gz": "991cdb06d634c701280d5a49e43c009c665c91d1c237ead0a7a74e06da3c8931",
    "GSM8586906_8w_Skin_D4_Male_Control_1_filtered_features.tsv.gz": "4718be3aa5f9899660978dcf70527e996f47566bb952ca82055f50175e2ec749",
    "GSM8586906_8w_Skin_D4_Male_Control_1_filtered_matrix.mtx.gz": "ea79eae2c24fb903ce4e0eb77c106941418decac5176e660d6f68bc900c3f774",
    "GSM8586907_8w_Skin_D4_Male_Control_2_filtered_barcodes.tsv.gz": "bb0a520397b1e6481839b25dc7b27d7b1f9aa53b5af6e88f283479a7244681a3",
    "GSM8586907_8w_Skin_D4_Male_Control_2_filtered_features.tsv.gz": "118b426e436d3e0588b7f131f93d4724fc4f029313563133851a3d4c80a7101a",
    "GSM8586907_8w_Skin_D4_Male_Control_2_filtered_matrix.mtx.gz": "633e02c61ab5bce4a23c0c6ff43529d5bb8a87b9e0fb5128bddfec34117336a6",
    "GSM8991927_WTMD0_filtered_feature_bc_matrix.h5": "d64618e2f392867a928e104ad48b16483811c27a346aa66bf46ed4119c53ff74",
    "GSM8991928_WTFD0_filtered_feature_bc_matrix.h5": "e6f12c7bd00718beca39249d2e9e61b4f2a0812b4b8d44ae2edc43a59016d5ec",
    "GSM8991931_WTMD3_filtered_feature_bc_matrix.h5": "41849fd12ce4525f8e5855610a3fd127fbd9c24697ad67e33aa385cf55c03425",
    "GSM8991932_WTFD3_filtered_feature_bc_matrix.h5": "dd3e791a87c3e92d40e6a30f2278224696bc03bfbf56c6ac4185ab0e2cad2ff4",
    "GSM8991935_WTMD7_filtered_feature_bc_matrix.h5": "a006aa0e3887dfd9ec04cbb693b59fdf4e9f1c411b18f3bc1ce3632ca2e3ff82",
    "GSM8991936_WTFD7_filtered_feature_bc_matrix.h5": "066df4407822279d34487bb32fcf9b5799ec9263171950f23396c4bc1a550c65",
}


def soft_url(study):
    return f"{GEO}series/{study[:-3]}nnn/{study}/soft/{study}_family.soft.gz"


def fetch(url, pin):
    path = private(FOLDER) / Path(url).name
    if not path.exists():
        tmp = path.with_suffix(f".{os.environ['SLURM_ARRAY_TASK_ID']}.{os.getpid()}.part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--connect-timeout",
                "25",
                "--max-time",
                "720",
                "--max-filesize",
                "1250000000",
                url,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        require(sha(tmp) == pin, f"New GEO release, review {url}")
        tmp.replace(path)
    digest = sha(path)
    require(digest == pin, f"Bad cached file {path.name}")
    print(path.name, path.stat().st_size, digest, flush=True)


def accession_groups():
    """Control accessions in fixed request order, with the independent mice first."""
    for first, n, day, sex in (
        (8586882, 5, 0, "Female"),
        (8586891, 3, 0, "Male"),
        (8586898, 4, 4, "Female"),
        (8586906, 2, 4, "Male"),
    ):
        for j in range(n):
            yield MOUSE, f"GSM{first + j}", day, sex, j + 1
    for day, first in ((0, 8991927), (3, 8991931), (7, 8991935)):
        for j, sex in enumerate(("Male", "Female")):
            yield POOLED, f"GSM{first + j}", day, sex, j + 1


def study_records(study):
    path = FOLDER / Path(soft_url(study)).name
    require(sha(path) == SOFT[study], f"Changed series metadata {study}")
    with gzip.open(path, "rt") as f:
        head, *records = f.read().split("^SAMPLE = ")
    n, pmid = (36, 39480496) if study == MOUSE else (12, 41348119)
    require(
        len(records) == n and f"^SERIES = {study}" in head and f"!Series_pubmed_id = {pmid}" in head,
        "Wrong wound series",
    )
    if study == POOLED:
        require(
            "4-5 animals for each sex" in head
            and "pooled separately based on sex" in head
            and "Cell Ranger Version 7.0.0" in head,
            "Check pool metadata",
        )
    return {entry.splitlines()[0]: entry for entry in records}


def sample(study, gsm, day, sex, replicate, entry):
    """Verify selected GSMs against metadata and exact Cell Ranger filenames."""
    (title,) = re.findall(r"^!Sample_title = (.+)$", entry, re.MULTILINE)
    fields = dict(re.findall(r"^!Sample_characteristics_ch1 = (.+?): (.+)$", entry, re.MULTILINE))
    require(
        "!Sample_organism_ch1 = Mus musculus" in entry
        and "!Sample_geo_accession = " + gsm in entry
        and "!Sample_library_source = transcriptomic single cell" in entry,
        "Wrong assay or species",
    )
    prefix = f"{GEO}samples/{gsm[:-3]}nnn/{gsm}/suppl/"
    recorded = [
        s.replace("ftp://", "https://")
        for s in re.findall(r"^!Sample_supplementary_file_\d+ = (.+)$", entry, re.MULTILINE)
    ]
    if study == MOUSE:
        stage = "Unwounded" if not day else "Post-Wounding"
        tissue = "Dorsal skin, healthy" if not day else "Dorsal skin, POD 4 Wounded"
        require(
            title == f"Day {day} {stage} Skin {sex} Control {replicate}"
            and fields["tissue"] == tissue
            and fields["treatment"] == "Vehicle"
            and fields["genotype"] == "Control"
            and fields["cell type"] == "Mixed"
            and "Cell Ranger v7.1" in entry
            and "live cells were sorted from Day 4 Wound Skin" in entry,
            "Unexpected control mouse",
        )
        group, unit, n, age = "Control, vehicle", "mouse", "1", "8"
        chem = "10x 5 prime"
        coverage = (
            "Three 3.5 mm dorsal wounds excised with 6 mm punches per mouse including adjacent skin"
            if day
            else "Two 6 mm dorsal skin punches per mouse"
        )
        root = f"{gsm}_8w_Skin_D{day}_{sex}_Control_{replicate}_filtered_"
        urls = {
            "matrix": prefix + root + "matrix.mtx.gz",
            "barcodes": prefix + root + "barcodes.tsv.gz",
            "features": prefix + root + "features.tsv.gz",
        }
    else:
        stage = f"D{day} post-wounding" if day else "D0 (Normal Skin - uninjured)"
        require(
            title == f"WTD{day}-{replicate}"
            and fields["Sex"] == sex
            and fields["age"] == "8-10 weeks"
            and fields["treatment"] == stage
            and fields["genotype"] == "Mfap5+/+ (WT)"
            and fields["cell type"] == "All",
            "Unexpected wild-type pool",
        )
        group, unit, n, age = "Mfap5+/+", "pool", "4-5", "8-10"
        chem = "10x 3 prime v3"
        tissue = "Dorsal skin, healthy" if not day else f"Dorsal skin, day {day} wound"
        coverage = (
            "5 mm full-thickness dorsal wounds. Amount of surrounding skin unspecified"
            if day
            else "Uninjured dorsal tissue excised at 5 mm wound creation"
        )
        urls = {"matrix": prefix + f"{gsm}_WT{sex[0]}D{day}_filtered_feature_bc_matrix.h5"}
    require(
        {u for u in recorded if "_filtered_" in u} == set(urls.values()),
        f"Unrecognized count files for {gsm}",
    )
    row = {
        "study": study,
        "gsm": gsm,
        "title": title,
        "day": day,
        "sex": sex,
        "condition": group,
        "tissue": tissue,
        "unit": unit,
        "mice_per_library": n,
        "coverage": coverage,
        "age_weeks": age,
        "chemistry": chem,
        "strain_as_recorded": fields.get("strain", ""),
        "assembly": "mm10",
    }
    for k, url in urls.items():
        row[k] = Path(url).name
    return row, urls


def worker(index):
    params = list(accession_groups())[index]
    study, gsm = params[:2]
    fetch(soft_url(study), SOFT[study])
    row, urls = sample(*params, study_records(study)[gsm])
    print(row)
    for key, url in urls.items():
        fetch(url, PINS[row[key]])


def _read(row):
    """Keep all barcodes and count entries, indexed separately for each GEO sample."""
    if hasattr(row, "_asdict"):
        row = row._asdict()
    channels = ["matrix", "features", "barcodes"] if row["study"] == MOUSE else ["matrix"]
    paths = {}
    for key in channels:
        f = row[key]
        require(
            Path(f).name == f and f.startswith(row["gsm"] + "_") and "_filtered_" in f,
            "Unexpected control-library path",
        )
        paths[key] = FOLDER / f
    path = paths["matrix"]
    if row["study"] == MOUSE:
        features = pd.read_csv(paths["features"], sep="\t", header=None, keep_default_na=False)
        with gzip.open(paths["barcodes"], "rt") as stream:
            barcodes = pd.Index(stream.read().splitlines())
        # The Matrix Market file is genes by cells in 1-origin indexing.
        with gzip.open(path, "rb") as stream, threadpool_limits(limits=2):
            require(
                stream.readline().strip() == b"%%MatrixMarket matrix coordinate integer general",
                "Unexpected Matrix Market type",
            )
            version = re.search(rb'"software_version":\s*"([^"]+)"', stream.readline())
            software = version[1].decode() if version else "unspecified"
            stream.seek(0)
            mat = mmread(stream)
            require(
                mat.dtype.kind in "ui" and mat.nnz > 0 and mat.data.max() < 2**31,
                "Expected positive integer counts",
            )
            # Cast after COO conversion. SciPy otherwise sorts a second, full COO array.
            x = mat.T.tocsr().astype(np.int32, copy=False)
            require(mat.nnz == x.nnz, "Duplicate cell by gene coordinate")
            del mat
    else:
        require(row["study"] == POOLED, "Unknown skin cohort")
        # Original matrix is column-compressed. Use its transpose as row-compressed.
        with h5py.File(path, "r") as src:
            matrix = src["matrix"]
            features = pd.DataFrame(
                {
                    i: matrix["features"][k].asstr()[:]
                    for i, k in enumerate(["id", "name", "feature_type"])
                }
            )
            barcodes = pd.Index(matrix["barcodes"].asstr()[:])
            parts = tuple(matrix[k][:] for k in ["data", "indices", "indptr"])
            require(parts[0].dtype.kind in "ui" and parts[0].max() < 2**31, "Invalid 10x count type")
            x = sparse.csr_matrix(parts, shape=tuple(matrix["shape"][:][::-1])).astype(
                np.int32, copy=False
            )
            version = src.attrs.get("software_version", "unspecified")
            software = version.decode() if isinstance(version, bytes) else str(version)
    x.check_format(full_check=True)
    require(
        x.shape == (len(barcodes), len(features))
        and x.has_canonical_format
        and x.data.min() > 0
        and barcodes.is_unique
        and features.shape[1] == 3
        and features[0].is_unique
        and features[2].eq("Gene Expression").all()
        and features[1].ne("").all(),
        "Invalid public matrix or barcode annotation",
    )
    repeated = features[1].duplicated(keep=False)
    genes = pd.Index(features[1].where(~repeated, features[1] + "|" + features[0]), name="gene")
    # Check availability by symbol only. Never consult expression of these features.
    require(genes.is_unique and set(TARGETS).issubset(genes), "Check symbol map")
    quality = {
        "software_header": software,
        "feature_sha256": hashlib.sha256(
            features.to_csv(index=False, header=False, sep="\t").encode()
        ).hexdigest(),
        "ambiguous_features": int(repeated.sum()),
        "unique_symbols": int((~repeated).sum()),
        "targets_on_matrix": len(TARGETS),
    }
    return x, genes, quality


def read_library(row):
    """Return cell-by-gene CSR integer counts and a unique pandas Index for a TSV row.

    Row can be a dict, Series or itertuples named tuple. Ambiguous symbols have a
    vertical bar and an Ensembl ID appended to *every* instance of the symbol.
    """
    return _read(row)[:2]


def quality_metrics(x, genes):
    """Return per-barcode UMI, detected genes and mitochondrial percent on the 0–100 scale."""
    umi = np.asarray(x.sum(axis=1)).ravel()
    found = np.diff(x.indptr)
    mt = genes.str.startswith("mt-")
    require(mt.sum() >= 10 and np.all(umi > 0), "Check mitochondrial features and all barcodes")
    fraction = (x @ mt.astype(np.int64)) * 100.0 / umi
    return umi, found, fraction


def inventory(row):
    x, genes, stats = _read(row)
    umi, found, mt = quality_metrics(x, genes)
    require(
        int(umi.sum()) == int(x.data.sum())
        and int(found.sum()) == x.nnz
        and np.all((mt >= 0) & (mt <= 100)),
        "Matrix QC reconciliation failed",
    )
    stats.update(
        cells=x.shape[0],
        features_total=x.shape[1],
        nonzero=x.nnz,
        umi=int(umi.sum()),
        qc=int(((found >= 200) & (mt <= 10)).sum()),
        strict=int(((found >= 200) & (found <= 5000) & (mt <= 5)).sum()),
    )
    for k, a in (("umi", umi), ("genes", found), ("mt_pct", mt)):
        q = np.quantile(a, [0.10, 0.50, 0.90])
        for suffix, value in zip(("p10", "median", "p90"), q, strict=True):
            stats[f"{k}_{suffix}"] = float(value)
    print(row["gsm"], stats, flush=True)
    return stats


def main():
    records = {s: study_records(s) for s in SOFT}
    sources = {soft_url(k): v for k, v in SOFT.items()}
    checked = []
    for args in accession_groups():
        study, gsm = args[:2]
        row, urls = sample(*args, records[study][gsm])
        for k, url in urls.items():
            f = row[k]
            require(sha(FOLDER / f) == PINS[f], f"Unverified library {f}")
            sources[url] = PINS[f]
            row[f"{k}_url"] = url
            row[f"{k}_sha256"] = PINS[f]
        checked.append(row)
    files = [FOLDER / Path(url).name for url in sources]
    require(len(files) == len(set(files)) == 50 and len(PINS) == 48, "Wrong skin file set")
    for row in checked:
        row.update(inventory(row))
    frame = pd.DataFrame(checked)
    expected = {(MOUSE, 0): 8, (MOUSE, 4): 6, (POOLED, 0): 2, (POOLED, 3): 2, (POOLED, 7): 2}
    require(
        frame.gsm.is_unique
        and frame.groupby(["study", "day"]).size().to_dict() == expected
        and (frame.strict <= frame.qc).all()
        and (frame.qc <= frame.cells).all()
        and (frame.strict > 0).all(),
        "Wrong study sizes or QC",
    )
    path = tab("wound_source", frame)
    replay = pd.read_csv(path, sep="\t")
    require(
        replay.gsm.tolist() == frame.gsm.tolist()
        and np.array_equal(
            replay[["cells", "umi", "qc", "strict"]], frame[["cells", "umi", "qc", "strict"]]
        ),
        "Check wound inventory readback",
    )
    finish(
        "wound_source",
        [path],
        [Path(__file__)],
        cache=files,
        source_sha256=sources,
        publications=LITERATURE,
        libraries=len(frame),
        cells=frame.cells.sum(),
        qc=frame.qc.sum(),
        strict=frame.strict.sum(),
        groups=frame.groupby(["study", "day", "sex"], as_index=False)
        .agg(
            libraries=("gsm", "size"), cells=("cells", "sum"), qc=("qc", "sum"), strict=("strict", "sum")
        )
        .to_dict("records"),
        control=(
            "GSE280067 dorsal skin, vehicle controls only. Eight day 0 mice and six day 4 mice. "
            "The two 6 mm healthy samples or three wounds are from the same animal within each GSM. "
            "The paper and supplemental methods clarify that a 6 mm punch around each 3.5 mm wound "
            "included surrounding tissue. Wound-only viable-cell sorting. No pairing across days assumed. "
            "GEO reports Cell Ranger v7.1. See individual software headers for version discrepancies."
        ),
        pools=(
            "GSE297449 uninjured 5 mm excisions and wound tissue on days 3 or 7. Wild-type Mfap5+/+ "
            "only. Each sex, day and genotype was pooled separately. One library per sex and day, "
            "4–5 mice per pool. Wound margin unknown. GEO strain labels increment by row whereas "
            "the paper identifies control mice as C57BL/6. Preserve submitted labels, no strain comparison."
        ),
        processing=(
            "Original Cell Ranger filtered counts for both studies. No barcode pooling across libraries. "
            "qc counts cells with >=200 genes and <=10% mt- counts. strict counts 200–5000 genes and "
            "<=5% mt-. Both precede any ambient RNA or doublet correction. Neither reproduces the "
            "authors' full filtering. Quantiles cover all retained Cell Ranger barcodes. Gene symbol "
            "availability was checked without querying target expression. Ambiguous symbols retain "
            "all counts and receive a vertical bar plus the Ensembl ID for unique indexing."
        ),
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        worker(int(os.environ["SLURM_ARRAY_TASK_ID"]))
    else:
        require(len(sys.argv) == 1, "Expected fetch or no arguments")
        main()
