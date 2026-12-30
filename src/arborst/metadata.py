"""Published sampling ledger. Keep plan, archive regions and images separate."""

from __future__ import annotations

import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .acquire import (
    ATLAS,
    ATLAS_ETAG,
    ATLAS_SIZE,
    SCANS,
    catalog,
    fileurl,
    raw,
    receipt,
    rows,
    scan_of,
    verify_file,
)
from .common import CAT, MAN, RAW, digest, label, readj, require, sha, tsv, writej
from .qptiff import bounds, roi_features

CANDIDATES = ("BK18", "BK20", "BK21", "BK22", "BK23", "BK24", "BK25", "BK27", "BK30", "BK39")
TARGETS = ("PECAM1", "CDH5", "CLDN5", "CCL19")
ENDOTHELIAL = ("PECAM1", "CDH5", "CLDN5", "ERG", "KDR", "TIE1", "TEK", "ROBO4", "ADGRL4", "EGFL7")
BLOOD = ("PLVAP", "GJA5", "CA4", "SOX17")
LYMPH = ("PROX1", "FLT4", "PDPN", "LYVE1", "CCL21")
GENES = tuple(dict.fromkeys(TARGETS + ENDOTHELIAL + BLOOD + LYMPH))
TIMES = {
    "AD_Lesional": "baseline_L",
    "AD_Non-lesional": "baseline_N",
    "AD_Week 12": "week12",
    "AD_Non-lesional_remission": "remission",
    "AD_Pre-recurrence": "pre_recurrence",
    "AD_Relapse": "relapse",
    "Relapse": "relapse",
    "AD": "postRx_other",
    "PSO_Lesional": "lesional",
    "PSO_Non-lesional": "nonlesional_unspecified",
    "Healthy": "healthy",
}


def normalize(s):
    # No interpretation of underscores, sequential numbers, combined sections or absent levels.
    return re.sub(r"\s+", "", str(s).strip()).replace("–", "-").upper()


def paper_tables():
    import pymupdf

    # Use the vector table grid in the pinned supplement. No OCR/model inference.
    pymupdf._layout_enabled = False
    with pymupdf.open(CAT / "supplement.pdf") as doc:

        def table(page):
            tabs = doc[page - 1].find_tables().tables
            require(len(tabs) == 1, f"Check supplement page {page}")
            return [[(s or "").replace("\n", "").strip() for s in r] for r in tabs[0].extract()]

        treatments = {r[0]: r[1] for r in table(46)[1:]}
        require(
            set(CANDIDATES) <= set(treatments) and treatments["BK27"] == "Methotrexate",
            "Check therapy source",
        )
        rows3 = []
        for page in range(47, 56):
            for i, (s, path, site, donor, cond, lib, storage) in enumerate(table(page)):
                if s == "sample_id":
                    continue
                require(
                    s.startswith(donor + "-") and cond in TIMES,
                    f"Unexpected participant or condition: {s}/{cond}",
                )
                rows3.append(
                    dict(
                        table_id=f"T3p{page}r{i + 1:02}",
                        page=page,
                        sample_raw=s,
                        sample_key=normalize(s),
                        path_raw=path,
                        site=site.replace("Lowerback", "Lower back")
                        .replace("upperback", "upper back")
                        .replace("lowerback", "lower back")
                        .replace("Leftbuttock", "Left buttock")
                        .replace("upperarm", "upper arm"),
                        donor=donor,
                        condition=cond,
                        time=TIMES[cond],
                        panel=lib.replace("XeniumhSkin", "Xenium hSkin").replace(
                            "5K+ 100custom", "5K + 100 custom"
                        ),
                        preservation=storage,
                        therapy=treatments.get(donor, ""),
                        therapy_source="Steele Table 2 p46" if donor in treatments else "unreported",
                    )
                )
        markers = [s.strip() for s in doc[57].get_text().splitlines()[1:] if s.strip()]
        require(
            {"CD31", "CD34", "Collagen IV", "Podoplanin", "SMA"} <= set(markers), "Check panel source"
        )
        require(len(markers) == 60 and len(rows3) == 151, "Unexpected supplement release")
    d = pd.DataFrame(rows3)
    d["replicate"] = d.sample_key.str.endswith("REPLICATE")
    d["level"] = d.sample_key.str.extract(r"-S(\d+)", expand=False).fillna("")
    d["block"] = d.sample_key.str.replace(r"REPLICATE$|-S\d+.*", "", regex=True)
    return d, treatments, markers


def therapy(donor, drug, atlas_drugs):
    if not drug or len(set(atlas_drugs) - {"", drug}):
        return "unresolved"
    if donor == "BK27":
        return "exclude_methotrexate" if drug == "Methotrexate" else "unresolved"
    return "candidate_only" if donor in CANDIDATES and drug == "Dupilumab" else "outside_candidate_set"


def cohort(paper, atlas):
    ledger = []
    for (donor, block, cond), g in paper.groupby(["donor", "block", "condition"]):
        # Biopsy keys operationally group levels and repeat runs, never separate patients.
        raw = g.therapy.iloc[0]
        sub = atlas[atlas.donor == donor]
        observed = sorted(set(sub.drug) - {""})
        state = therapy(donor, raw, observed)
        flag = sub.loc[sub.site_status.isin(["Lesional", "Non-lesional"])]
        flip = flag.loc[
            ((flag.site_status == "Lesional") & (flag.timepoint == "Non-lesional Baseline"))
            | ((flag.site_status == "Non-lesional") & (flag.timepoint == "Lesional Baseline"))
        ]
        if state == "candidate_only" and len(flip):
            state = "hold_time_conflict"
        conflict = paper[(paper.block == block) & (paper.condition != cond)]
        if state == "candidate_only" and len(conflict):
            state = "hold_block_conflict"
        if cond not in ("AD_Lesional", "AD_Non-lesional", "AD_Week 12") and state == "candidate_only":
            state = "outside_time_window"
        ledger.append(
            dict(
                donor=donor,
                biopsy_id=block + "_" + g.time.iloc[0],
                block=block,
                time=g.time.iloc[0],
                condition=cond,
                site="|".join(sorted(set(g.site))),
                therapy_table2=raw,
                therapy_source=g.therapy_source.iloc[0],
                therapy_atlas="|".join(observed),
                therapy_disposition=state,
                atlas_time_conflict=bool(len(flip)),
                block_conflict=bool(len(conflict)),
                conflicting_records="|".join(conflict.table_id),
                n_table_rows=len(g),
                n_replicates=g.replicate.sum(),
                section_records="|".join(g.table_id),
                paired_site_verified=False,
                stage2_eligible=False,
            )
        )
    c = pd.DataFrame(ledger)
    require(c.biopsy_id.is_unique, "Ambiguous biopsy key")
    return c


def panel_info(path):
    d = readj(path)["payload"]
    genes = {t["type"]["data"]["name"] for t in d["targets"] if t["type"]["descriptor"] == "gene"}
    return dict(
        panel_id=d["panel"]["identity"]["design_id"],
        gene_count=len(genes),
        gene_set_sha256=digest(sorted(genes)),
        **{g: g in genes for g in GENES},
    )


def regions():
    out = []
    for scan in SCANS:
        for f in roi_features(scan):
            k = f["properties"]
            a, b, c, d = bounds(f)
            out.append(
                dict(
                    scan=scan,
                    akoya_roi=str(k["roi_id"]),
                    name=k["name"],
                    region_key=normalize(k["name"]),
                    x0_px=a,
                    y0_px=b,
                    x1_px=c,
                    y1_px=d,
                )
            )
    df = pd.DataFrame(out)
    require(df.akoya_roi.is_unique and df.region_key.is_unique, "Ambiguous ROI names")
    return df


def index_release():
    catalog()
    release = readj(CAT / "info.json")
    version = datetime.fromtimestamp(release["modified"] / 1000, timezone.utc).isoformat()
    files = []
    parts = []
    for p in sorted((RAW / "ranges").rglob("*.receipt.json")):
        r = readj(p)
        target = p.with_name(p.name.removesuffix(".receipt.json"))
        verify_file(target, r["bytes"], r["sha256"])
        parts.append({**r, "path": label(target)})
    byte_ranges = pd.DataFrame(parts)
    byte_ranges.to_parquet(MAN / "ranges.parquet", index=False)
    files_by_url = byte_ranges.groupby("url") if len(parts) else {}
    partial = {}
    if len(parts):
        for url, g in files_by_url:
            require(g.etag.nunique() == 1, "Mixed range versions")
            partial[url] = dict(
                range_set_sha256=digest(list(zip(g.start, g.end, g.sha256))),
                n_ranges=len(g),
                bytes_cached=int(g.bytes.sum()),
                etag=g.etag.iloc[0],
            )
    for f in rows():
        p = raw(f)
        url = fileurl(f)
        q = dict(
            url=url,
            version=version,
            source="S-BIAD3788",
            license="CC0",
            size_bytes=f["Size"],
            path=f["path"],
            file_id=f["file_position"],
            scan=scan_of(f) or "",
            donor_raw=f.get("Donor", ""),
            condition_raw=f.get("Disease_status", ""),
            site=f.get("Anatomical_site", ""),
            panel=f.get("Library_type", ""),
            preservation=f.get("Sample_preservation", ""),
            n_sections_reported=f.get("Sections_in_file", ""),
            bundle=f["path"].split("/")[0],
            name=f["Name"],
            sha256="",
            status="catalogued",
            bytes_cached=0,
            range_set_sha256="",
            n_ranges=0,
            etag="",
        )
        if p.exists():
            rec = readj(receipt(p))
            require(rec["url"] == url, "Source mismatch")
            verify_file(p, f["Size"], rec["sha256"])
            q.update(
                sha256=rec["sha256"], status="verified", bytes_cached=f["Size"], etag=rec.get("etag", "")
            )
        elif url in partial:
            q.update(**partial[url], status="ranges_verified")
        elif p.with_name(p.name + ".part").exists():
            q.update(status="incomplete")
        files.append(q)
    df = pd.DataFrame(files)
    df.to_parquet(MAN / "files.parquet", index=False)
    writej(
        MAN / "atlas_source.json",
        dict(
            url=ATLAS,
            etag=ATLAS_ETAG,
            size_bytes=ATLAS_SIZE,
            portal_revision=readj(CAT / "atlas.json")["data"]["attributes"]["updatedAt"],
            **{k: v for k, v in partial.get(ATLAS, {}).items() if k != "etag"},
        ),
    )
    return df


def bundle_index():
    result = []
    panel_cache = {}
    for f in rows():
        if f["Name"] != "experiment.xenium":
            continue
        p = raw(f)
        stem = p.parent.name
        inst, slide, region, date, clock = stem.split("__")
        r = dict(
            bundle=stem,
            run=inst[7:] + "_" + date + "_" + clock,
            slide_folder=slide,
            region_raw=region,
            region_key=normalize(region),
            donor_raw=f["Donor"],
            condition_raw=f["Disease_status"],
            n_reported=int(f["Sections_in_file"]),
            panel_raw=f["Library_type"],
            site_raw=f["Anatomical_site"],
            scan=scan_of(f) or "",
            experiment_status="missing",
            pitch_um=np.nan,
            software="",
            panel_id="",
            slide="",
            xenium_roi="",
            segmenter="",
            n_cells_reported=None,
        )
        if p.exists():
            meta = readj(p)
            require(float(meta["pixel_size"]) > 0, "Invalid Xenium pitch")
            r.update(
                experiment_status="verified",
                run_name=meta["run_name"],
                slide=meta["slide_id"],
                xenium_roi=meta["roi_uuid"],
                region_meta=meta["region_name"],
                pitch_um=meta["pixel_size"],
                software=meta["analysis_sw_version"],
                panel_id=meta["panel_design_id"],
                segmenter=meta.get("segmentation_stain", "unreported"),
                n_cells_reported=meta["num_cells"],
            )
        gene_file = p.parent / "gene_panel.json"
        if gene_file.exists():
            h = sha(gene_file)
            if h not in panel_cache:
                panel_cache[h] = panel_info(gene_file)
            info = panel_cache[h]
            r["panel_sha256"] = h
            r["panel_concordant"] = info["panel_id"] == r["panel_id"]
        result.append(r)
    df = pd.DataFrame(result).fillna("")
    require(df.bundle.is_unique, "Duplicate bundle key")
    tsv(df, MAN / "bundles.tsv")
    tsv(pd.DataFrame([{"panel_sha256": k, **v} for k, v in panel_cache.items()]), MAN / "panels.tsv")
    return df


def match_table(s, bundles):
    """Source-supported candidates only. A metadata link alone never authorises training."""
    path = normalize(s.path_raw)
    if s.donor.startswith("CE") and not path:
        # Same slide names in two release runs. Keep both until XY evidence separates repeats.
        b = bundles[bundles.region_key.str.contains(re.escape(s.block) + r"-S22(?:-|$)", regex=True)]
        return b, "replicate_candidate"
    if s.donor == "AX21":
        return bundles[bundles.region_key == s.sample_key], "exact_sample"
    target = bundles[bundles.region_key == path]
    if not target.empty:
        return target, "exact_table_path"
    # Older Region_# bundles lack the sample stem. Use donor and condition jointly.
    mask = bundles.donor_raw.str.split(";").apply(lambda z: s.donor in z)
    cond = bundles.condition_raw.str.split(";").apply(lambda z: s.condition in z)
    named = bundles.region_key.str.startswith("REGION_")
    if "5K" in s.panel and s.sample_key.endswith("-S6"):
        return bundles[mask & cond & named], "metadata_only"
    return target, "no_bundle"


def map_records(d, bundles, rois, atlas, match=None):
    out = []
    for s in d.itertuples():
        candidates, reason = match_table(s, bundles)
        if candidates.empty:
            out.append(dict(table_id=s.table_id, bundle="", link=reason))
        for b in candidates.itertuples():
            out.append(dict(table_id=s.table_id, bundle=b.bundle, link=reason))
    m = pd.DataFrame(out)
    m = m.merge(bundles, how="left", on="bundle", validate="m:1").fillna("")
    m = m.merge(
        rois[["scan", "akoya_roi", "region_key"]], on=["scan", "region_key"], how="left", validate="m:1"
    ).fillna("")
    m = m.merge(d, how="left", on="table_id", validate="m:1")
    m["atlas_sample"] = ""
    m["n_atlas_xy"] = 0
    if match is not None and len(match):
        bybundle = {k: v for k, v in match.groupby("bundle")}
        for ix, s in m.iterrows():
            if s.bundle not in bybundle:
                continue
            a = bybundle[s.bundle]
            a = a[(a.donor == s.donor) & (a.n_exact >= 20)]
            if s.link == "replicate_candidate":
                a = a[a["sample"].str.contains("replicate") == s.replicate]
            if len(a) > 1 or s.link == "metadata_only":
                site = {
                    "AD_Lesional": "Lesional",
                    "AD_Non-lesional": "Non-lesional",
                    "AD_Week 12": "Week 12",
                }
                if s.condition in site:
                    a = a[a.site_status == site[s.condition]]
            if len(a) == 1:
                m.loc[ix, ["atlas_sample", "n_atlas_xy"]] = [a.iloc[0]["sample"], a.iloc[0].n_exact]
    m["n_candidates"] = m.groupby("table_id").bundle.transform("size")
    m["n_plan_per_bundle"] = m.groupby("bundle").table_id.transform("nunique")
    m["published_validation"] = m.atlas_sample.isin(
        atlas.loc[atlas.site_status == "Validation_dataset", "sample"]
    )
    m["level_conflict"] = m.sample_key == "CE3-SKI-28-FO-1-S31-E1"
    m["replicate_label_conflict"] = (
        (m.link == "replicate_candidate")
        & (m.n_atlas_xy > 0)
        & ~pd.Series(
            [b in normalize(a) for a, b in zip(m.atlas_sample, m.block, strict=True)], index=m.index
        )
    )
    m["biopsy_id"] = m.block + "_" + m.time
    m["link_evidence"] = np.select(
        [
            m.replicate_label_conflict,
            m.level_conflict,
            m.n_atlas_xy > 0,
            m.n_candidates > 1,
            m.bundle == "",
        ],
        ["check_atlas_stem", "check_level", "barcode_and_XY", "ambiguous_release", "no_bundle"],
        default="metadata_only",
    )
    return m
