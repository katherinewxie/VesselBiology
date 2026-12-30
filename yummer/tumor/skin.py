"""Retrieve a public normal skin challenge, independent of the six tumors."""

from arborst.common import sha, writej

from .fetch import GEO, REF, get

SKIN = ("5w", "9w")
URL = GEO + "series/GSE129nnn/GSE129218/suppl/GSE129218_"


def intake():
    names = [
        f"{k}_{t}.{ext}.gz"
        for t in SKIN
        for k, ext in [("barcodes", "tsv"), ("genes", "tsv"), ("matrix", "mtx")]
    ]
    names.append("assigned_barcodes.txt.gz")
    writej(REF / "skin.json", {URL + n: sha(get(URL + n)) for n in names})


if __name__ == "__main__":
    intake()
