"""Count records, possible overlaps and verified file availability, never subject effects."""

import csv
from collections import Counter
from pathlib import Path

from arborst.common import digest, writej
from biology import extension
from visual_review.extract import Frozen

from .freeze import OUT, ROOT, check, read, require, sha
from .support import roster

LEDGER = ROOT / "results/biology/direction2/candidates.tsv"
STUDY = ROOT / "results/biology/extension.json"
BRANCHES = ("S-BIAD3788", "steele_rna", "stage2_review")
MARKERS = Path(__file__).with_name("markers.json")


def panels(source, sections):
    result = {}
    genes = set(" ".join(read(MARKERS).values()).split())
    for q in source.rows("manifests/panels.tsv"):
        names = sorted({r["bundle"] for r in sections if r["panel_sha256"] == q["panel_sha256"]})
        path = ROOT / "data/raw/S-BIAD3788" / names[0] / "gene_panel.json"
        require(sha(path) == q["panel_sha256"], "Altered panel")
        panel = {
            t["type"]["data"]["name"]
            for t in read(path)["payload"]["targets"]
            if t["type"]["descriptor"] == "gene"
        }
        require(len(panel) == int(q["gene_count"]), "Wrong panel size")
        require(
            all((k in panel) == (v == "True") for k, v in q.items() if v in {"True", "False"}),
            "Panel conflict",
        )
        result[q["panel_id"]] = {"n": len(panel), "present": sorted(genes & panel), "sha256": sha(path)}
    return result


def available(files, bundles):
    verified, missing, checksums = Counter(), Counter(), {}
    required = remaining = full = 0
    for b in sorted(bundles):
        complete = True
        for filename, (size, _) in sorted(files[b].items()):
            sub = "morphology_focus" if filename.endswith(".ome.tif") else ""
            part = Path(b) / sub / filename
            copies = set()
            required += size
            for pool in BRANCHES:
                path = ROOT / "data/raw" / pool / part
                receipt = Path(str(path) + ".receipt.json")
                if path.is_file() and receipt.is_file():
                    ticket = read(receipt)
                    require(
                        ticket["url"].endswith("/S-BIAD3788/Files/" + part.as_posix()), "URL mismatch"
                    )
                    require(
                        size == ticket["bytes"] == path.stat().st_size and ticket["sha256"] == sha(path),
                        "Changed file",
                    )
                    copies.add(ticket["sha256"])
            require(len(copies) <= 1, "Inconsistent duplicate")
            if copies:
                verified[filename] += 1
                checksums[str(part)] = copies.pop()
            else:
                complete = False
                missing[filename] += 1
                remaining += size
        full += int(complete)
    return {
        "regions": len(bundles),
        "verified": sum(verified.values()),
        "missing": sum(missing.values()),
        "complete_regions": full,
        "verified_by_name": dict(verified),
        "missing_by_name": dict(missing),
        "total_bytes": required,
        "missing_bytes": remaining,
        "content_digest": digest(checksums),
    }


def donors(rows, **match):
    return {r["donor"] for r in rows if all(r[k] == v for k, v in match.items())}


def support(rows, key, a, b, sites=False):
    x, y = ([r for r in rows if r[key] == v] for v in (a, b))
    pair = donors(x) & donors(y)
    result = {
        "left": a,
        "right": b,
        "rows": [len(x), len(y)],
        "people": [len(donors(x)), len(donors(y))],
        "both": len(pair),
    }
    if sites:

        def shared(donor):
            def locations(r):
                return {s["site"] for s in r if s["donor"] == donor and s["site"]}

            return locations(x) & locations(y)

        result["same_site_label"] = sum(bool(shared(d)) for d in pair)
        result["broad_only"] = sum(shared(d) == {"Lower back/buttock"} for d in pair)
    return result


def collect():
    check()
    source = Frozen()
    published = source.rows("manifests/published_sections.tsv")
    links = source.rows("manifests/section_map.tsv")
    held = [q for q in links if q["section"] and not q["exclusion_reason"]]
    files = extension.inventory(source)
    options, _ = extension.scan(source, files)
    original = read(STUDY)
    with LEDGER.open() as f:
        ledger = list(csv.DictReader(f, delimiter="\t"))
    allowed = donors(ledger, metadata_holds="none_detected")
    extra = [r for r in options if r["donor"] in allowed and r["state"] == "concordant"]
    bundles = {q["bundle"] for q in extra}
    cached = available(files, bundles)
    old = original["acquisition_scenarios"]["all_single_and_shared"]
    require(
        len(extra) == old["visit_rows"]
        and cached["regions"] == old["distinct_regions"]
        and cached["verified"] + cached["missing"] == old["files"]
        and cached["total_bytes"] == old["total_bytes"],
        "Extension changed",
    )
    rows, _ = roster()
    people = donors(rows, state="W12") & donors(rows, state="L")
    require(people == allowed, "Review timepoint interpretation")
    record = {
        "purpose": "Metadata overlaps only. Rows may be technical replicates or serial levels. A repeated donor ID or an identical site string does not verify treatment, anatomical pairing or usability.",
        "published": {
            "rows": len(published),
            "people": len(donors(published)),
            "psoriasis": support(published, "time", "lesional", "nonlesional_unspecified", True),
            "withdrawal": support(published, "time", "remission", "relapse", True),
            "exact_ad_label": support(
                published, "condition", "AD_Non-lesional_remission", "AD_Relapse", True
            ),
            "pre_recurrence": len([q for q in published if q["time"] == "pre_recurrence"]),
        },
        "paired_imaging_links": {
            k: len(donors(held, time=k))
            for k in ("remission", "relapse", "lesional", "nonlesional_unspecified")
        },
        "atlas_selection": {
            "rows": len(rows),
            "people": len(donors(rows)),
            "panel_label_conflicts": sum(r["panel_mismatch"] for r in rows),
            "state_overlap": [
                support(rows, "state", a, b)
                for a, b in [
                    ("L", "NL"),
                    ("L", "W12"),
                    ("L", "Never"),
                    ("L", "NL_res"),
                    ("L", "W8"),
                    ("PastL", "Relapse"),
                ]
            ],
            "week12_table_labels": dict(
                Counter(r["therapy_table2"] for r in ledger if r["donor"] in people)
            ),
        },
        "panels": panels(source, links),
        "extension": {
            "cache_roots": list(BRANCHES),
            "snapshot": cached,
            "recorded_in_frozen_inventory": old,
            "limits": "Eight archived inventory items per region only. Region sharing, registration, scale, eligibility, tissue exclusions and blinded reference checks remain separate.",
        },
        "inputs": {
            str(p.relative_to(ROOT)): sha(p)
            for p in (
                LEDGER,
                STUDY,
                MARKERS,
                Path(__file__),
                ROOT / "biology/extension.py",
                ROOT / "phase2_design/support.py",
            )
        },
        "frozen_metadata": digest(source.inputs),
        "patient_effects": False,
    }
    return record


if __name__ == "__main__":
    data = collect()
    writej(OUT / "local.json", data)
    print(data["extension"]["snapshot"])
