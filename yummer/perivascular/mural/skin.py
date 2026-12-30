"""Skin-only diagnostic after discovery of a second unmatched symbol in the myeloid gate.

Use no immune or tumor calls in this challenge. Measure mural and fibroblast rules
using shared exact symbols, and test the RNA evidence in all non-endothelial cells.
Skin lacks an exact Gucy1a1 in the mural gate and an exact Itgam in a competing
myeloid gate. Neither missing symbol is imputed.
"""

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from arborst.common import readj, require, sha, tsv

from ...core import CALL_GENES, calls, private, task
from ...response.base import GATES as PRIOR
from ...response.base import finish
from ...tumor.matrices import PUBLIC, REF, M, O
from .base import GATES, HERE, SAVE, WORK
from .public import CROSS, UNMEASURED, gate


def run(age):
    out = private(SAVE / "public")
    work = private(WORK / "public")
    reference = readj(O / "reference.json")
    require(
        sha(O / "reference.json") == readj(O / "verification.json")["inputs"]["reference.json"],
        "Skin sources changed",
    )
    paths = {
        REF / Path(k).name: v for d in reference["sources"] for k, v in d.items() if "_" + age + "." in k
    }
    require(len(paths) == 3 and all(sha(k) == v for k, v in paths.items()), "Unexpected skin files")

    def path(key):
        (item,) = [k for k in paths if key in k.name]
        return item

    features = pd.Index(pd.read_csv(path("genes"), sep="\t", header=None)[1])
    barcodes = pd.Index(pd.read_csv(path("barcodes"), header=None)[0])
    with threadpool_limits(limits=2), gzip.open(path("matrix"), "rb") as f:
        x = mmread(f, spmatrix=True).T.tocsr()
    require(barcodes.is_unique and x.shape == (len(barcodes), len(features)), "Skin keys")
    panel = pd.Index(readj(M / PUBLIC[0] / "receipt.json")["panel"])
    good = ~features.duplicated(keep=False)
    shared = features.isin(panel) & good
    wanted = {
        *UNMEASURED,
        *CROSS,
        *CALL_GENES,
        *PRIOR["endothelial"]["genes"].split(),
        *(g for s in GATES.values() for g in s["genes"].split()),
    }
    missing = wanted - set(features[good])
    require(missing == {"Gucy1a1"} and "Itgam" not in features[good], "Review skin symbols")
    require(not (set(UNMEASURED) & set(panel)), "Marker available locally")
    lib = np.asarray(x[:, shared].sum(1)).ravel()
    total = np.asarray(x.sum(1)).ravel()
    ndet = x.getnnz(axis=1)
    mt = np.asarray(x[:, features.str.lower().str.startswith("mt-")].sum(1)).ravel()
    qc = (lib >= 200) & (ndet >= 500) & (ndet <= 7500) & (mt <= 0.15 * total)
    cols = good & features.isin(wanted)
    z = pd.DataFrame(x[qc][:, cols].toarray(), columns=features[cols])
    depth = lib[qc]
    allowed = ~((calls(z) == "blood") | gate(z, depth, PRIOR["endothelial"]))
    gates = {k: gate(z, depth, spec) & allowed for k, spec in GATES.items()}
    labels = {
        "all": np.ones(len(z), bool),
        "eligible": allowed,
        **gates,
        "excluded": ~allowed,
        "Rgs5": (z.Rgs5.to_numpy() > 0) & allowed,
        "fibro_off": ((z.Dcn > 0) & (z.Col3a1 > 0)).to_numpy() & allowed,
    }
    data = []
    for key, sel in labels.items():
        a = z.loc[sel, UNMEASURED + CROSS]
        data.append(
            dict(
                library=age,
                source="GSE129218",
                shared=int(shared.sum()),
                omitted="Gucy1a1",
                group=key,
                n=int(sel.sum()),
                panel_genic=int(depth[sel].sum()),
                genic=int(total[qc][sel].sum()),
                mural=int((sel & gates["mural"]).sum()),
                fibro=int((sel & gates["fibro"]).sum()),
                **{k + "_positive": int(v) for k, v in (a > 0).sum(0).items()},
                **a.sum(0).to_dict(),
            )
        )
    table = pd.DataFrame(data)
    tsv(table, out / (age + ".tsv"))
    finish(
        work / (age + ".json"),
        [out / (age + ".tsv")],
        [
            *paths,
            M / PUBLIC[0] / "receipt.json",
            O / "reference.json",
            O / "verification.json",
            HERE / "public.py",
            HERE / "skin.py",
            HERE / "plan.json",
            HERE / "challenge.json",
            HERE / "base.py",
            HERE.parent.parent / "response/plan.json",
            HERE.parent.parent / "plan.json",
            HERE.parent.parent / "core.py",
        ],
    )
    print(
        age,
        table[
            [
                "group",
                "n",
                "Rgs5_positive",
                "Acta2_positive",
                "Dcn_positive",
                "Col3a1_positive",
                "mural",
                "fibro",
            ]
        ].to_string(index=False),
    )


if __name__ == "__main__":
    run(["5w", "9w"][task()])
