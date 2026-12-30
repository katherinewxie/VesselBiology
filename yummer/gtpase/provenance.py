"""Recover the public source of each skin library and independently check its counts.

From a CPU allocation (16 GiB) at the repository root run
`python -B -m yummer.gtpase.provenance` with SKIN_H5AD set.  The only requests
are GETs to public NCBI locations.  No atlas identifiers enter a URL or a
result. Unmodified public source files stay in a private working directory.

Read the source chemistry from GEO and the collection and pooling information
from the cited publications plus their series matrices. Audit identity by the
combination of library, cell barcode and per-batch Ensembl identifiers. Check
all retained entries, including zeros, against the corresponding public layer.
Source-layer totals include only the cells retained in this atlas. For the six
Phan libraries also regroup the total (matrix) loom layer by cell lineage, so
the upstream decision to retain only spliced counts can be assessed separately.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import re
import subprocess
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from arborst.common import require, sha, tsv

from ..core import private
from .base import LOOKUP, TARGETS, WORK, finish, native_path, tab

# GEO series titles and original methods take precedence over the transposed
# Haensel accession (GSE142721) in the integrated publication.  For Abbasi use
# the sorted tdTomato-positive samples, not a second alignment of the same cells.
STUDIES = {
    "H20": (142471, "10.1016/j.celrep.2020.02.091", "v1"),
    "P20": (153596, "10.7554/eLife.60066", "v2"),
    "GJ19": (113854, "10.1038/s41467-018-08247-x", "v2"),
    "A20": (108677, "10.1016/j.stem.2020.07.008", "v2"),
    "G20": (141814, "10.1126/sciadv.aay3704", "v2"),
}
LIBRARIES = {
    # sub_sample, study-specific sample number, collection, experimental unit
    **{f"UW_{i}_P20": (4647787 + i, "P21 dorsal skin", "individual mouse") for i in (1, 2, 3)},
    **{f"UW_{i}_H20": (4230075 + i, "P49 back skin", "biological replicate") for i in (1, 2)},
    **{
        f"SW_PWD4_{i}_H20": (4230077 + i, "day 4 wound and margin", "biological replicate")
        for i in (1, 2, 3)
    },
    **{f"SW_PWD7_{i}_P20": (4647793 + i, "day 7 wound edge", "individual mouse") for i in (1, 2, 3)},
    "LW_PWD12_GJ19": (3121363, "day 12 dermis", "one pool of 12 mice"),
    "LW_C_PWD14_A20": (2910017, "day 14 Hic1-lineage center", "one region pool of 2 mice"),
    "LW_P_PWD14_A20": (2910018, "day 14 Hic1-lineage periphery", "one region pool of 2 mice"),
    "FIB_PWD18_G20": (4213632, "day 18 fibrotic dermis", "one pool of 6–8 wounds"),
    "REG_PWD18_G20": (4213633, "day 18 regenerative dermis", "one pool of 6–8 wounds"),
}
FTP = "https://ftp.ncbi.nlm.nih.gov/geo"
GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc="
ROOT = WORK / "provenance"


def public_urls():
    """Build a closed list of public filenames, never from local sample IDs."""
    urls = {}
    for key, (number, doi, chemistry) in STUDIES.items():
        series = f"GSE{number}"
        path = f"{FTP}/series/{series[:-3]}nnn/{series}"
        urls[key] = {"metadata": f"{path}/matrix/{series}_series_matrix.txt.gz"}
        if key == "G20":
            urls[key]["features"] = f"{path}/suppl/{series}_features.tsv.gz"
    for lib, (number, _, _) in LIBRARIES.items():
        s = f"GSM{number}"
        path = f"{FTP}/samples/{s[:-3]}nnn/{s}/suppl/{s}_"
        study = lib.split("_")[-1]
        if study == "P20":
            suf = f"P21_{number - 4647787}" if number <= 4647790 else f"P21{number - 4647793}Wound"
            urls[lib] = {"loom": f"{path}{suf}.loom.gz"}
        elif study == "G20":
            tag = "Fibrotic" if number == 4213632 else "Regenerative"
            urls[lib] = {
                "barcodes": f"{path}{tag}barcodes.tsv.gz",
                "matrix": f"{path}{tag.lower()}_matrix.mtx.gz",
                "features": urls[study]["features"],
            }
        elif study == "H20":
            tag = (
                f"Un-Wounded_{number - 4230075}" if number <= 4230077 else f"Wounded_{number - 4230077}"
            ) + "_scRNA-Seq"
            urls[lib] = {
                "barcodes": f"{path}barcodes_{tag}.tsv.gz",
                "matrix": f"{path}{tag}.mtx.gz",
                "features": f"{path}genes_{tag}.tsv.gz",
            }
        else:
            if study == "A20":
                path += f"sample_{number - 2910016}_"
            urls[lib] = {
                "barcodes": path + "barcodes.tsv.gz",
                "matrix": path + "matrix.mtx.gz",
                "features": path + "genes.tsv.gz",
            }
    return urls


def retrieve(offline):
    private(ROOT)
    urls = public_urls()
    files = {}
    sources = {}
    for group, roles in urls.items():
        for url in roles.values():
            path = ROOT / url.rsplit("/", 1)[1]
            if path.name in sources:
                require(sources[path.name]["url"] == url, "Duplicate filename")
                continue
            if not path.exists():
                require(not offline, f"Need public input {path.name}")
                print("Fetching", path.name, flush=True)
                with tempfile.NamedTemporaryFile(dir=ROOT, prefix=".incoming-") as tmp:
                    subprocess.run(
                        [
                            "curl",
                            "-fsSL",
                            "--retry",
                            "3",
                            "--connect-timeout",
                            "25",
                            "--max-time",
                            "480",
                            "--proto",
                            "=https",
                            url,
                            "-o",
                            tmp.name,
                        ],
                        check=True,
                    )
                    digest = sha(tmp.name)
                    require(digest == KNOWN[path.name], f"Changed download {path.name}")
                    # Link only complete files, leaving interrupted downloads uninstalled.
                    os.link(tmp.name, path)
            digest = sha(path)
            require(digest == KNOWN[path.name], f"Changed public input {path.name}")
            sources[path.name] = {"url": url, "sha256": digest, "bytes": path.stat().st_size}
        files[group] = {k: ROOT / v.rsplit("/", 1)[1] for k, v in roles.items()}
    require(set(sources) == set(KNOWN), "Input inventory changed")
    return files, sources


# SHA-256 of the original compressed GEO files as used for this audit.
KNOWN = {
    "GSE108677_series_matrix.txt.gz": "b0ecd878a03fdbb10483bda69a3b5cb89d4da422b05ab28323ffbb49461e939c",
    "GSE113854_series_matrix.txt.gz": "11ebc5aa8f19f5bb6715ac4f9939fcb265d971142ebd47f7dad4c4b6695c709a",
    "GSE141814_features.tsv.gz": "86db482a3ab565c3cf317764c4731e133ce0565cd6cc3861efb32e458015e666",
    "GSE141814_series_matrix.txt.gz": "15ee55eb4a48d822c70c99a87f5025e1b30f2736f15f151342f9119efb5202d2",
    "GSE142471_series_matrix.txt.gz": "9ceb2095759f29c0a6e81491bda057c2cf6417c301088e442ce42c3ba17d0f7f",
    "GSE153596_series_matrix.txt.gz": "ae134a3fecb276b5ac7fe2611eabba0a4e224cbf2c24c8cc77e55335daa61674",
    "GSM2910017_sample_1_barcodes.tsv.gz": "eb0057b22438aa1ea2ad6e35b58a89337e9cf394b12154a79edea3cefd78a079",
    "GSM2910017_sample_1_genes.tsv.gz": "28a4cc3bbc53a30581009ecde0566a04c98c6d56f6b06970dcef5a35c249b0dc",
    "GSM2910017_sample_1_matrix.mtx.gz": "b4db18006f5067dd248dd7a809a6f6e3de725fb30c2b6acf9c009683013a1d14",
    "GSM2910018_sample_2_barcodes.tsv.gz": "95580982500a25ca7cceb729e1e70f1b9afde466870ff18188672f18310cf61a",
    "GSM2910018_sample_2_genes.tsv.gz": "861de0ea06739a181485693433caadccda7893344f05680c26b41e02bbcdc058",
    "GSM2910018_sample_2_matrix.mtx.gz": "722051a4814a459bb9ea39315a309fe5706d9b374cdd8fa662c191c0381ce2a6",
    "GSM3121363_barcodes.tsv.gz": "38210fadd9959196ffe1a0551798558e1d26eaf2a499179381c205072bc2dda0",
    "GSM3121363_genes.tsv.gz": "aa779d1e27c0a89da4ae00c2a2718a8dfa4077795f74f4d87c0d2b102a8b4c54",
    "GSM3121363_matrix.mtx.gz": "aab8a126c9dc1e066681a0845563a0a980d55ce42f31a79e64cbb5a1987bbc2c",
    "GSM4213632_Fibroticbarcodes.tsv.gz": "dbafd30f842e9386d6dccc5476ff8c680066e2368b505cffd7c7e128dc3ed8c3",
    "GSM4213632_fibrotic_matrix.mtx.gz": "50e1eff74deda8bb12b9c240c2fb01c2524331564a3fd5984e145dc2143fb714",
    "GSM4213633_Regenerativebarcodes.tsv.gz": "5e8c0e884c4e35dcaca99b2798d7b62e58cb929232433fe5c0d1c87845c7b953",
    "GSM4213633_regenerative_matrix.mtx.gz": "4b186515be070a142f2a6655fc029081d90a3549056451e7e321369e34aee1f7",
    "GSM4230076_Un-Wounded_1_scRNA-Seq.mtx.gz": "50328e8fddd45d38b719dc8d0c480060b3ee796bd20c1df6f51d6380026111e2",
    "GSM4230076_barcodes_Un-Wounded_1_scRNA-Seq.tsv.gz": "07e819adba07262fd67447e025dc2ce8c7b9be7c44fa3e2b3a58b3f3a3f7961d",
    "GSM4230076_genes_Un-Wounded_1_scRNA-Seq.tsv.gz": "e07ca0562a771c6eb5ab5c284ec49d0304a596f4e17222d8bcee2eff341d4678",
    "GSM4230077_Un-Wounded_2_scRNA-Seq.mtx.gz": "70cf38f0c30254ca9f9a3da179213544f73738547a706728f636cbf2126bc6e3",
    "GSM4230077_barcodes_Un-Wounded_2_scRNA-Seq.tsv.gz": "c83ef88cbfc681ae456d99b8380ec98caddc093857378fce60143ab3ea89cd07",
    "GSM4230077_genes_Un-Wounded_2_scRNA-Seq.tsv.gz": "e5ef9df97c4354b9f5c43d06a9db18c11112298e0df3be9e7d9b6ff2fac9ee7b",
    "GSM4230078_Wounded_1_scRNA-Seq.mtx.gz": "7b923ef68372e42c84ca88e9b308ea7d51724328c4e944dcd314440c22f3fb70",
    "GSM4230078_barcodes_Wounded_1_scRNA-Seq.tsv.gz": "26241ac3158b8ff15b1f6cfbe987982aecff1ef6c9165d42bc20b45c23bc85d2",
    "GSM4230078_genes_Wounded_1_scRNA-Seq.tsv.gz": "d83dd4c00e3cc4eaba7c40cbc3b192b737e8f30eec4797f71790d558ac43aa7e",
    "GSM4230079_Wounded_2_scRNA-Seq.mtx.gz": "40dad21d20be573bbd8bd5331c8bbb9c279511cf9c524b39db2290a985e4c3fb",
    "GSM4230079_barcodes_Wounded_2_scRNA-Seq.tsv.gz": "cd22eb46c9e3238256122cf01610fbd63cf8e4e326c646ac1bd6e9153cb06536",
    "GSM4230079_genes_Wounded_2_scRNA-Seq.tsv.gz": "f408b75749db4371670c7903483143dd705960366ab2046aad36d57c118b9a8e",
    "GSM4230080_Wounded_3_scRNA-Seq.mtx.gz": "8aa66ae844fcdc64a66c2471b317726dfea3ac5a9adc66a0da7de9a7d04cbdb2",
    "GSM4230080_barcodes_Wounded_3_scRNA-Seq.tsv.gz": "c9460aa00e83dd789677dec4a797ff92471df61183574b5040f522db21744a25",
    "GSM4230080_genes_Wounded_3_scRNA-Seq.tsv.gz": "ff73d0274a1de3648af8c1f5203e1c15e74f478abcd3fcc81ab74837568f44f5",
    "GSM4647788_P21_1.loom.gz": "b2302d9b739840c96fd08e4ada42d0a223a38dfd5d1b1ecaef9bdb950e1d648d",
    "GSM4647789_P21_2.loom.gz": "effff5f6c49c4c40ba7d3fd04494a4a4d04ad5b2008d3eb403d1c3c84257d4fd",
    "GSM4647790_P21_3.loom.gz": "6b91683116ab494f771749d0da815ba634612edb75f81318d894d368b70bb0d7",
    "GSM4647794_P211Wound.loom.gz": "c43b833af31b586dd1494915f187c09a4050d7a2ba08b94cfe9d0f3dbfbb62ca",
    "GSM4647795_P212Wound.loom.gz": "ba5891d626caa49514f645f93a96a48dc75a0c253dbc61f088a2db755ab2f161",
    "GSM4647796_P213Wound.loom.gz": "6ef8dbad5ae29ae1dcc42ddda1e6e635daed1d69c9502c02cac0ad7f96a9a2cb",
}


def metadata(path, gse):
    """Read only the deposition fields relevant to the study assignments."""
    lines = gzip.decompress(path.read_bytes()).decode().split("\n")
    cols = {}
    for key in (
        "Series_geo_accession",
        "Sample_geo_accession",
        "Sample_title",
        "Sample_organism_ch1",
        "Sample_extract_protocol_ch1",
    ):
        cols[key] = [
            [v.strip().strip('"') for v in line.split("\t")[1:]]
            for line in lines
            if line.startswith("!" + key + "\t")
        ]
    require(cols["Series_geo_accession"] == [[gse]], "Wrong GEO series")
    samples = cols["Sample_geo_accession"][0]
    require(set(cols["Sample_organism_ch1"][0]) == {"Mus musculus"}, "Species changed")
    for i in range(len(samples)):
        require(
            any("10x" in row[i].lower() for row in cols["Sample_extract_protocol_ch1"]),
            "Missing 10x protocol",
        )
    return dict(zip(samples, cols["Sample_title"][0], strict=True)), "\n".join(lines)


def bare(names):
    """Only if the library is already known, strip prefixes and index suffixes."""
    pattern = re.compile(r"(?:[^:]+:)?([ACGT]{10,})(?:x|-1)?(?:_\d+)?")
    hits = [pattern.fullmatch(x) for x in names]
    require(all(hits), "Unknown cell name format")
    return pd.Index([m[1] for m in hits])


def read_obs(adata, key):
    column = adata["obs/" + key]
    codes = column["codes"][:]
    require((codes >= 0).all(), "Missing H5AD categories")
    return column["categories"].asstr()[:][codes]


def source_values(paths):
    """Yield public data with cells in columns. Stream the dense loom arrays."""
    if "loom" in paths:
        data = io.BytesIO(gzip.decompress(paths["loom"].read_bytes()))
        with h5py.File(data, "r") as loom:
            ids = pd.Index(loom["row_attrs/Accession"].asstr()[:])
            genes = loom["row_attrs/Gene"].asstr()[:]
            cells = bare(loom["col_attrs/CellID"].asstr()[:])
            # Confirm the interpretation of the alternate public matrix for
            # each target and every deposited cell before regrouping.
            selected = np.flatnonzero(np.isin(genes, TARGETS))
            require(len(selected) == len(TARGETS), "Missing or repeated target")
            expected = sum(
                loom["layers/" + layer][selected].astype("i8")
                for layer in ("spliced", "unspliced", "ambiguous")
            )
            require(np.array_equal(expected, loom["matrix"][selected]), "Unexpected loom matrix")
            for kind in ("layers/spliced", "matrix"):
                x = loom[kind]
                # Simultaneously holding two full dense gene-by-cell arrays would
                # exceed the memory budget for a standard CPU worker.
                chunks = []
                for i in range(0, len(ids), 512):
                    block = x[i : i + 512]
                    if block.dtype.kind == "f":
                        require(np.array_equal(block, np.floor(block)), "Noninteger loom data")
                    chunks.append(sparse.csr_matrix(block, dtype="i4"))
                y = sparse.vstack(chunks, format="csr")
                del chunks
                yield ids, genes, cells, y, kind
                del y
    else:
        features = pd.read_csv(paths["features"], sep="\t", header=None, keep_default_na=False)
        with gzip.open(paths["barcodes"], "rt") as src:
            cells = bare([line.strip() for line in src])
        with threadpool_limits(limits=1):
            matrix = mmread(paths["matrix"], spmatrix=True)
        require(matrix.dtype.kind in "iu" and matrix.data.min() >= 0, "Noninteger matrix")
        yield (
            pd.Index(features[0]),
            features[1].to_numpy(),
            cells,
            matrix.tocsr().astype("i4"),
            "Cell Ranger",
        )


def read_atlas(h):
    """Reopen the supplied H5AD independent of the analysis cache."""
    g = pd.Index(h["var/_index"].asstr()[:])
    sr = h["layers/counts"]
    require(sr.attrs["encoding-type"] == "csr_matrix", "Wrong count encoding")
    x = sparse.csr_matrix(
        tuple(sr[k][:] for k in ("data", "indices", "indptr")), shape=sr.attrs["shape"]
    )
    require(
        g.is_unique
        and set(TARGETS) <= set(g)
        and x.data.min() > 0
        and np.array_equal(x.data, np.floor(x.data)),
        "Unexpected count support",
    )
    x = x.astype("i4")
    x.sort_indices()
    require(x.has_canonical_format, "Duplicate retained measurements")
    obs = pd.DataFrame({k: read_obs(h, k) for k in ["batch", "sub_sample", "sample", "leiden_sub"]})
    obs["stored_total"] = h["obs/n_counts"][:].astype("i8")
    obs["lineage"] = [LOOKUP[s.split("-")[0]] for s in obs.leiden_sub]
    require(set(obs["sub_sample"]) == set(LIBRARIES), "Unexpected skin library")
    all_cells = bare(h["obs/_index"].asstr()[:])
    index = {lib: np.flatnonzero(obs.sub_sample == lib) for lib in LIBRARIES}
    keys = {lib: all_cells[idx] for lib, idx in index.items()}
    require(all(s.is_unique for s in keys.values()), "Within-library collision")
    batches = sorted(obs.batch.unique())
    retained = np.vstack([np.isfinite(h["var/n_cells-" + k][:]) for k in batches])
    shared = retained.all(0)
    gene_ids = {}
    masks = {}
    for k, keep in zip(batches, retained, strict=True):
        raw_ids = h["var/gene_ids-" + k]
        codes = raw_ids["codes"][:]
        ids = raw_ids["categories"].asstr()[:][codes]
        require((codes[keep] >= 0).all() and pd.Index(ids[keep]).is_unique, "Invalid source identifiers")
        gene_ids[k] = ids
        masks[k] = keep
    stable = (np.stack(list(gene_ids.values())) == gene_ids[batches[0]]).all(0)
    require((shared & stable)[g.get_indexer(TARGETS)].all(), "Unstable target gene IDs")
    return obs, g, x, index, keys, gene_ids, masks, shared, stable


def totals(matrix):
    return np.asarray(matrix.sum(axis=0, dtype=np.int64)).ravel()


def inspect(lib, paths, atlas, aggregate):
    obs, genes, x, index, keys, gene_ids, masks, shared, _stable = atlas
    rows = index[lib]
    info = obs.iloc[rows]
    (batch,) = info.batch.unique()
    (sample,) = info["sample"].unique()
    keep = masks[batch]
    ids = gene_ids[batch]
    local = x[rows]
    target = genes.get_indexer(TARGETS)
    number, collection, unit = LIBRARIES[lib]
    study = lib.split("_")[-1]
    gs, doi, chemistry = STUDIES[study]
    gsm, gse = f"GSM{number}", f"GSE{gs}"
    titles, meta = metadata(paths[study]["metadata"], gse)
    require(
        gsm in titles and all(p.name in meta for p in paths[lib].values()),
        "Sample accession and source files disagree",
    )
    info_line = {
        "sample": sample,
        "sub_sample": lib,
        "study": study,
        "batch": batch,
        "gse": gse,
        "gsm": gsm,
        "title": titles[gsm],
        "collection": collection,
        "unit": unit,
        "technology": "10x Chromium 3′ " + chemistry,
        "publication": "https://doi.org/" + doi,
        "geo": GEO + gsm,
    }
    for src_id, src_name, src_cell, public, kind in source_values(paths[lib]):
        require(
            src_id.is_unique and src_cell.is_unique and public.shape == (len(src_id), len(src_cell)),
            "Nonunique or unaligned input",
        )
        cell_map = src_cell.get_indexer(keys[lib])
        require((cell_map >= 0).all(), f"Missing barcodes in {gsm}")
        feature_map = src_id.get_indexer(ids[keep])
        require((feature_map >= 0).all(), f"Missing feature IDs in {gsm}")
        ii = src_id.get_indexer(ids[target])
        require(np.array_equal(src_name[ii], TARGETS), "Gene aliases must be reviewed")
        # Exclude genes removed during atlas assembly when auditing the count
        # matrix. Separately keep original totals and the same common panel.
        public = public[:, cell_map].tocsr()
        counts = public[feature_map]
        common = totals(counts[shared[keep]])
        target_counts = public[ii].toarray().T
        raw = totals(public)
        rp = totals(public[np.char.startswith(src_name.astype(str), "Rp")])
        values = pd.DataFrame(
            dict(
                cells=1,
                raw=raw,
                Rp=rp,
                common=common,
                **dict(zip(TARGETS, target_counts.T, strict=True)),
            )
        )
        values["lineage"] = info.lineage.to_numpy()
        by_lineage = values.groupby("lineage").sum().reset_index()
        by_lineage["sub_sample"] = lib
        by_lineage["source"] = kind
        aggregate.append(by_lineage)
        if kind == "matrix":
            # The Phan total loom matrix is a sensitivity analysis on the
            # identical retained barcodes. The H5AD count layer uses spliced.
            info_line.update(
                loom_total_common=int(common.sum()),
                **{
                    "loom_total_" + k: int(v) for k, v in zip(TARGETS, target_counts.sum(0), strict=True)
                },
            )
            continue
        diff = local[:, keep] - counts.T
        target_diff = np.count_nonzero(target_counts != local[:, target].toarray())
        if study == "P20":
            # The day-7 atlas preparation removes every gene beginning with
            # Rp before recording n_counts. Reconstruct this at single-cell
            # resolution without changing the all-source count sensitivity.
            without_removed = raw - rp if sample == "SW PWD7" else raw
            require(np.array_equal(without_removed, info.stored_total), "Phan QC mismatch")
        wrong_matches = max(
            len(src_cell.intersection(v)) / len(v) for key, v in keys.items() if key != lib
        )
        require(wrong_matches < 1.0, "Ambiguous sample identity")
        info_line.update(
            source=kind,
            deposited_cells=len(src_cell),
            atlas_cells=len(rows),
            matched_cells=int((cell_map >= 0).sum()),
            max_other_fraction=float(wrong_matches),
            retained_genes=int(keep.sum()),
            atlas_nnz=local.nnz,
            checked_entries=int(len(rows) * keep.sum()),
            differences=diff.nnz,
            raw_Rp=int(rp.sum()),
            raw_counts=int(raw.sum()),
            common_counts=int(common.sum()),
            atlas_counts=int(local.sum()),
            target_differences=int(target_diff),
            **dict(zip(TARGETS, target_counts.sum(0), strict=True)),
        )
        print(
            lib,
            gsm,
            "matched",
            len(rows),
            "differences",
            diff.nnz,
            "target differences",
            target_diff,
            flush=True,
        )
        require(
            local[:, ~keep].nnz == 0 and diff.nnz == 0 and target_diff == 0,
            f"Source count mismatch {gsm}",
        )
    return info_line


def audit(files, sources):
    # Sequential read on the shared filesystem and then random access in memory.
    # Request 16 GiB or more for this operation.
    print("Verifying input H5AD", flush=True)
    data = io.BytesIO(native_path().read_bytes())
    digest = hashlib.sha256(data.getbuffer()).hexdigest()
    with h5py.File(data, "r") as h:
        atlas = read_atlas(h)
    data.close()
    chunks = []
    rows = pd.DataFrame([inspect(lib, files, atlas, chunks) for lib in LIBRARIES])
    require(
        len(rows) == 16
        and rows.atlas_cells.sum() == rows.matched_cells.sum() == 107778
        and rows.atlas_counts.sum() == atlas[2].sum()
        and rows.atlas_nnz.sum() == atlas[2].nnz,
        "Atlas accounting changed",
    )
    aggregates = ROOT / "source_layers.tsv"
    grouped = pd.concat(chunks, ignore_index=True)
    tsv(grouped, aggregates)
    for col in [k for k in rows if k.startswith("loom_total_")]:
        rows[col] = rows[col].astype("Int64")
    atlas_tsv = tab("atlas_origin", rows)
    common, stable = atlas[-2:]
    finish(
        "provenance",
        [atlas_tsv],
        [Path(__file__)],
        cache=[aggregates, *(ROOT / name for name in sorted(sources))],
        input_sha256=digest,
        n_cells=int(rows.atlas_cells.sum()),
        n_matched=int(rows.matched_cells.sum()),
        checked_entries=int(rows.checked_entries.sum()),
        checked_targets=len(TARGETS) * int(rows.atlas_cells.sum()),
        n_differences=int(rows.differences.sum()),
        common_genes=int(common.sum()),
        common_stable_ids=int((common & stable).sum()),
        targets=TARGETS,
        public_sources=sources,
        layer_counts=grouped.to_dict("records"),
        atlas="https://doi.org/10.5281/zenodo.10198892",
        publication="https://doi.org/10.1016/j.jid.2024.06.1281",
        scope="All stored counts on batch-retained IDs. No test of cell labels or treatment effects.",
    )


def main():
    os.umask(0o077)
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--offline", action="store_true", help="require cached GEO inputs")
    options.add_argument("--fetch-only", action="store_true", help="only populate private cache")
    args = options.parse_args()
    files, sources = retrieve(args.offline)
    if args.fetch_only:
        print("Cached", len(sources), "public inputs")
    else:
        audit(files, sources)


if __name__ == "__main__":
    main()
