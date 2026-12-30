"""Independent perturbation context, GSE298488. This drug label belongs only to that series."""

import gzip
import io
import os
import re
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require, sha

from .base import HERE, PANEL, TARGETS, bh, finish, tab
from .references import BASE
from .skin import designs, loo

SOURCE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE298nnn/GSE298488/"
PIN = {
    "soft/GSE298488_family.soft.gz": "a7cf395eb526127e58cc9f7b56ae28c89b088bd11aa1ba03e1426c36aacef821",
    "suppl/GSE298488_RAW.tar": "c888d2f6d28017ea9621877f5456b2c985777be7a68debfecc571be7d61eec19",
}


def sources():
    BASE.mkdir(exist_ok=True)
    files = []
    for key, digest in PIN.items():
        f = BASE / Path(key).name
        if not f.exists():
            tmp = f.with_suffix(f".{os.getpid()}.part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "25",
                    "--retry",
                    "2",
                    "--max-time",
                    "180",
                    "--max-filesize",
                    "35000000",
                    SOURCE + key,
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            require(sha(tmp) == digest, "Public source changed")
            tmp.replace(f)
        require(sha(f) == digest, "File digest mismatch")
        files.append(f)
    return files


def load(soft, data):
    with gzip.open(soft, "rt") as f:
        t = f.read()
    require("!Series_pubmed_id = 40950721" in t and "one week" in t, "Measure window")
    cols = []
    meta = []
    with tarfile.open(data) as tar:
        for j, entry in enumerate(t.split("^SAMPLE = ")[1:]):
            gsm = entry.splitlines()[0]
            label = "12 mg/kg (ARN22089)" if j >= 4 else "0 mg/kg (vehicle)"
            require(
                gsm == f"GSM{9015328 + j}"
                and f"!Sample_characteristics_ch1 = treatment: {label}" in entry
                and "genotype: wildtype" in entry
                and "tissue: skin" in entry,
                "GEO treatment",
            )
            path = Path(re.search(r"!Sample_supplementary_file_1 = (.*)", entry)[1]).name
            require(
                Path(path).name == path and path.startswith(gsm) and tar.getmember(path).isfile(),
                "Member",
            )
            run = re.search("trimmed_(nR[0-9]+)-", path)[1]
            with gzip.open(io.BytesIO(tar.extractfile(path).read())) as h:
                frame = pd.read_csv(
                    h, sep="\t", comment="#", index_col=0, usecols=[0, 6], keep_default_na=False
                )
            x = frame.iloc[:, 0]
            require(
                x.index.is_unique and len(x) > 15000 and x.min() >= 0 and x.dtype.kind in "iu",
                "Raw counts",
            )
            meta.append(
                {
                    "sample": gsm,
                    "condition": "exposed" if j >= 4 else "vehicle",
                    "run": run,
                    "counts": x.sum(),
                    "positive": (x > 0).sum(),
                }
            )
            cols.append(x.rename(gsm))
    a = pd.concat(cols, axis=1)
    m = pd.DataFrame(meta)
    require(
        not a.isna().any().any() and m.run.tolist() == ["nR315", "nR315", "nR348", "nR348"] * 2,
        "Check processing cohorts",
    )
    return a.loc[~a.index.str.startswith("ERCC-")], m


def test(a):
    # Each of two sequencing batches has two controls and two exposed samples.
    design = designs(2, 2)
    sets = [a[[0, 1, 4, 5]], a[[2, 3, 6, 7]]]
    parts = [design @ b for b in sets]
    null = (parts[0][:, None] + parts[1][None, :]).reshape(36, -1) / 2
    omit = np.vstack([(loo(sets[k], 2) + parts[1 - k][0]) / 2 for k in [0, 1]])
    observed = null[0]
    return {
        "delta": observed,
        "run1": parts[0][0],
        "run2": parts[1][0],
        "omit_min": omit.min(0),
        "omit_max": omit.max(0),
        "p": (np.abs(null) >= abs(observed) - 1e-10).mean(axis=0),
    }


def main():
    files = sources()
    raw, m = load(*files)
    keep = raw[(raw > 0).all(axis=1)]
    norm = keep.div(np.exp(np.log(keep).mean(axis=1)), axis=0).median()
    vals = raw / norm
    cpm = raw / raw.sum(0) * 1e6
    m["relative_depth"] = norm.to_numpy()
    r = pd.DataFrame(test(np.log2(1 + vals.T.to_numpy())), index=raw.index)
    r["cpm_delta"] = test(np.log2(1 + cpm.T.to_numpy()))["delta"]
    r["vehicle_cpm"] = cpm.iloc[:, :4].mean(axis=1)
    r["exposed_cpm"] = cpm.iloc[:, 4:].mean(axis=1)
    r["eligible"] = (cpm >= 1).sum(axis=1) >= 4
    r.loc[r.eligible, "q"] = bh(r.p[r.eligible])
    require(np.isfinite(r.loc[TARGETS, "q"]).all(), "Target support")
    paths = [Path(__file__), HERE / "skin.py"]
    print(r.loc[TARGETS + ["Pecam1", "Cdh5", "Ccl2"]].round(3).to_string())
    selected = raw[raw.index.isin(PANEL)].copy()
    outputs = [
        tab("probe_profiles", m),
        tab("probe_counts", selected.rename_axis("gene").reset_index()),
        tab("probe_genes", r.rename_axis("gene").reset_index()),
    ]
    finish(
        "probe_skin",
        outputs,
        paths,
        files,
        urls={SOURCE + k: v for k, v in PIN.items()},
        permutations=36,
        reference_genes=len(keep),
        eligible=r.eligible.sum(),
        interpretation="GSE298488 whole wildtype mouse skin. Four libraries per arm. Conditional on two filename batch labels. Smallest two-sided tail 2/36. No assignment to either local tumor.",
    )


if __name__ == "__main__":
    main()
