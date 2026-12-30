"""Fetch and authenticate the public count matrices for the Stage I RNA review.

The small native matrices support actual inference. The larger atlas matrix
supplies the external training counts, checked against the matching raw cells.
"""

from concurrent.futures import ThreadPoolExecutor

from arborst import acquire
from arborst.common import RAW, readj, require, sha, writej
from discovery import atlas_data
from renewal.base import sections
from visual_review.extract import Frozen

STORE = RAW / "steele_rna"
ATLAS = STORE / "atlas.h5ad"
SHA256 = "8b58e25b460afa1ed61249c97b7f2ec99e91781047dabf6d2c101cf597766c8a"
MATRIX = "cell_feature_matrix.h5"


def inventory():
    source = Frozen()
    roster = {s: r for s, r in atlas_data.roster(source).items() if r["group"] in atlas_data.NEW}
    fit = {r["bundle"] for r in roster.values()}
    donors = {r["donor"] for r in roster.values()}
    target = sections()
    test = set(target.bundle)
    require(
        len(donors) == 9
        and len(roster) == 22
        and len(fit) == 19
        and len(test) == 14
        and not fit & test
        and donors.isdisjoint({"BK22", "BK25", *target.donor}),
        "Unexpected training roster",
    )
    panel = {r["bundle"]: r["panel_id"] for r in source.rows("manifests/bundles.tsv")}
    require({panel[b] for b in fit | test} == {"hAtlas_v1.1"}, "Panel mismatch")
    return roster, target, source


def matrix_path(bundle):
    return STORE / bundle / MATRIX


def fetch():
    roster, target, _ = inventory()
    bundles = {r["bundle"] for r in roster.values()} | set(target.bundle)
    needed = {b + "/" + MATRIX for b in bundles}
    rows = [r for r in acquire.rows() if r["path"] in needed]
    require(
        len(rows) == 33 and sum(int(r["Size"]) for r in rows) == 194573680,
        "Changed native matrix inventory",
    )

    def one(row):
        url = acquire.fileurl(row)
        out = STORE / row["path"]
        return acquire.get(url, out, size=int(row["Size"]))

    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(one, rows))
    acquire.get(acquire.ATLAS, ATLAS, size=acquire.ATLAS_SIZE, etag=acquire.ATLAS_ETAG, expected=SHA256)
    writej(
        STORE / "download.json",
        {
            "atlas": {
                "url": acquire.ATLAS,
                "sha256": SHA256,
                "bytes": acquire.ATLAS_SIZE,
                "etag": acquire.ATLAS_ETAG,
            },
            "matrices": {p.parent.name: readj(acquire.receipt(p)) for p in paths},
        },
    )


def verify_matrix(bundle):
    p = matrix_path(bundle)
    rec = readj(acquire.receipt(p))
    [entry] = [r for r in acquire.rows() if r["path"] == bundle + "/" + MATRIX]
    require(
        p.stat().st_size == rec["bytes"] == entry["Size"]
        and sha(p) == rec["sha256"]
        and rec["url"] == acquire.fileurl(entry),
        "Changed count matrix",
    )
    return p


if __name__ == "__main__":
    fetch()
