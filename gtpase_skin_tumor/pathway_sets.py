"""Verify the inputs to the archived 43-module Xenium screen.

The two external sets files are supplied via MSIGDB_SETS or common.sets_dir().
Only provenance, panel coverage and hashes are stored here. Run this file
after extract.py to check the installed copies against pathway_coverage.json.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import common
else:
    import common

MANIFEST = Path(__file__).with_name("pathway_coverage.json")


def _hash(symbols):
    # Order matters for the panel and for reproducing the draw stream.
    return hashlib.sha256(("\n".join(symbols) + "\n").encode()).hexdigest()


def coverage(genes, mods):
    """Summarize external and manual modules without redistributing their members."""
    sources = {}
    sizes = {}
    folder = common.sets_dir()
    for filename, wanted, collection in [
        ("mouse.sets.tsv", common.HALLMARK, "MH"),
        ("human.sets.tsv", common.REACTOME, "C2:CP:REACTOME"),
    ]:
        raw = (folder / filename).read_bytes()
        sources[filename] = hashlib.sha256(raw).hexdigest()
        prefix = "Hallmark: " if collection == "MH" else "Reactome: "
        for line in raw.decode().splitlines():
            key, *symbols = line.split("\t")
            if key in wanted:
                label = common.pretty(key[9:].lower(), prefix)
                sizes[label] = (collection, len(symbols))
    for name, symbols in common.CUSTOM.items():
        sizes[name] = ("manual", len(set(symbols.split())))
    if set(sizes) != set(mods):
        raise ValueError("Missing or unexpected panel module")
    if len({s.upper() for s in genes}) != len(genes):
        raise ValueError("Mouse symbols collide after conversion to uppercase")
    if not set(common.GENES).issubset(genes):
        raise ValueError("Missing focal gene in the Xenium panel")
    modules = []
    for name, idx in mods.items():
        members = genes[idx].tolist()
        if len(members) != len(set(members)) or set(members).intersection(common.GENES):
            raise ValueError(f"Duplicate or focal gene in {name}")
        collection, n = sizes[name]
        modules.append(
            {
                "module": name,
                "source": collection,
                "source_genes": n,
                "panel_genes": len(members),
                "panel_members_sha256": _hash(members),
            }
        )
    return {
        "source": "MSigDB v2024.1 as identified in the installed expression/SETS.md",
        "url": "https://www.gsea-msigdb.org/gsea/msigdb/",
        "mapping": {
            "MH": "Mouse Hallmark symbols intersected with mouse panel symbols.",
            "C2:CP:REACTOME": "Human Reactome symbols matched to uppercase mouse symbols. Orthology unverified.",
            "manual": "Hand-curated lists in common.CUSTOM. Unsigned transcript pools.",
        },
        "source_sha256": sources,
        "panel_genes": len(genes),
        "panel_sha256": _hash(genes),
        "excluded": list(common.GENES),
        "minimum_genes": common.MIN_SET,
        "hash_order": "UTF-8 symbols in input order, each followed by LF. Modules retain source order.",
        "modules": modules,
    }


def checked_modules(genes):
    """Reject changed databases, panel order, module order or membership."""
    mods = common.modules(genes)
    if coverage(genes, mods) != json.loads(MANIFEST.read_text()):
        raise ValueError("Module provenance changed. Check MSIGDB_SETS and the Xenium panel.")
    return mods


if __name__ == "__main__":
    panel = np.load(common.CACHE / "genes.npy")
    print("Verified", len(checked_modules(panel)), "modules against", MANIFEST.name)
