"""Stage 01. Audit records, resolve crosswalks, isolate physical tissue and check DAPI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shapely

from . import metadata as meta
from .acquire import CAT, DAPI, PILOT, RAW, RECORDS, SCANS, receipt, rows
from .common import (
    DER,
    MAN,
    REP,
    RES,
    atomic,
    digest,
    hash_files,
    output_dir,
    readj,
    readtsv,
    require,
    sha,
    tsv,
    verify,
    writej,
)
from .components import isolation, section_dir
from .crosswalk import OBS, match_regions
from .qptiff import crop, header, page_info, partpath, plan
from .runner import Result
from .xenium import PREP, Grid, native_window, prepare_region

PILOT_ID = "R67770C1"


def paths(mode):
    if mode == "pilot":
        return output_dir(MAN / "pilot"), output_dir(REP / "pilot"), output_dir(RES / "pilot")
    return MAN, REP, RES


def select_fields(section=PILOT_ID, width=192):
    require(section == PILOT_ID, "Development field selection is confined to BK22 S17")
    p = section_dir(section)
    g = Grid(**readj(p / "grid.json")["grid"])
    c = pd.read_parquet(p / "cells.parquet")
    dermis = np.load(p / "support.npz")["dermis"]
    ix = np.floor((c[["x_um", "y_um"]].to_numpy() - g.origin) / width).astype(int)
    candidates = []
    for y in range(dermis.shape[0] // width):
        for x in range(dermis.shape[1] // width):
            mask = dermis[y * width : (y + 1) * width, x * width : (x + 1) * width]
            if mask.mean() < 0.75:
                continue
            sub = c[(ix[:, 0] == x) & (ix[:, 1] == y)]
            candidates.append(
                dict(
                    x_um=g.x0 + x * width,
                    y_um=g.y0 + y * width,
                    section=section,
                    width_um=width,
                    n_blood=int(sub.call.eq("blood").sum()),
                    n_lymph=int(sub.call.eq("lymphatic").sum()),
                    n_cells=len(sub),
                    n_uncertain=int(sub.call.eq("uncertain").sum()),
                    dermal_fraction=mask.mean(),
                )
            )
    f = pd.DataFrame(candidates)
    pos = f.sort_values(["n_blood", "n_cells"], ascending=False).iloc[0]
    hard = (
        f[(f.n_blood > 0) & (f.n_blood < 6)]
        .sort_values(["n_lymph", "n_uncertain", "n_cells"], ascending=False)
        .iloc[0]
    )
    neg = (
        f[(f.n_blood + f.n_lymph) == 0].sort_values(["n_cells", "n_uncertain"], ascending=False).iloc[0]
    )
    fields = pd.DataFrame([pos, hard, neg])
    fields["purpose"] = ["positive_candidate", "challenging_candidate", "negative_candidate"]
    return fields


def pilot_montage(fields, dst):
    from .plotting import CYAN, ORANGE, VIOLET, bar, outline, plt, save, view

    p = section_dir(PILOT_ID)
    s = readj(DER / "audit" / "sections" / PILOT_ID / "section.json")
    src = RAW / "S-BIAD3788" / s["bundle"] / "morphology_focus" / DAPI
    c = pd.read_parquet(p / "cells.parquet")
    nu = pd.read_parquet(p / "nuclei.parquet")
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.55))
    for item, ax, bx, title in zip(
        fields.itertuples(),
        axes[0],
        axes[1],
        ["A   Blood-rich candidate", "B   Mixed evidence", "C   Negative candidate"],
        strict=True,
    ):
        x, y, w = item.x_um, item.y_um, item.width_um
        im, g = native_window(src, [x, y], w)
        use = lambda a: a[
            (a.x_um > x - 20) & (a.x_um < x + w + 20) & (a.y_um > y - 20) & (a.y_um < y + w + 20)
        ]
        for a in (ax, bx):
            a.imshow(view(im), extent=g.extent, cmap="gray", vmin=0, vmax=1)
            a.set_xlim(x, x + w)
            a.set_ylim(y + w, y)
            a.axis("off")
        ax.set_title(title)
        cells = use(c)
        outline(bx, shapely.from_wkb(use(nu).geometry.to_numpy()), "#b8d8ed", 0.34, 0.6)
        for k, color, lw in (
            ("other", "#99b4bf", 0.36),
            ("uncertain", VIOLET, 0.65),
            ("lymphatic", ORANGE, 1.25),
            ("blood", CYAN, 1.25),
        ):
            outline(
                bx, shapely.from_wkb(cells.loc[cells.call == k, "geometry"].to_numpy()), color, lw, 0.9
            )
        bx.set_title(
            f"{item.n_cells} cells   ·   {item.n_blood} blood   ·   {item.n_lymph} lymphatic",
            fontsize=8.5,
        )
        bar(ax, 50)
        bar(bx, 50)
    fig.subplots_adjust(hspace=0.07, wspace=0.02)
    fig.text(
        0.125,
        0.085,
        "Native Xenium DAPI above. Below, cyan marks blood calls, amber lymphatic calls and purple uncertain calls.",
        fontsize=9,
    )
    return save(fig, dst / "pilot_montage.png")


def qc_plot(q, dst):
    from .plotting import BLUE, RUST, TEAL, plt, save

    fig, ax = plt.subplots(1, 3, figsize=(10, 3.1))
    cells = pd.read_parquet(section_dir(PILOT_ID) / "cells.parquet")
    ax[0].hist(cells.area_um2.clip(upper=300), bins=np.arange(0, 310, 10), color=TEAL)
    ax[0].set(xlabel="Area (µm², capped at 300)", ylabel="Raw cells")
    ax[0].set_title("A   Pilot cell polygons")
    m = q.iloc[0]
    a = [m[k] for k in ["native", "flip_x", "flip_y", "xy_swapped"]]
    ax[1].bar(["native", "flip x", "flip y", "swap"], a, color=[TEAL, RUST, RUST, RUST])
    ax[1].set(ylabel="Mean DAPI at nuclear centroids")
    ax[1].set_title("B   Pilot axes")
    if len(q) > 1:
        ax[2].hist(100 * q.n_unassigned_q20 / q.n_genic_q20, color=BLUE, bins=9)
        ax[2].set(xlabel="Unassigned Q20 genes (%)", ylabel="Paired regions")
        ax[2].set_title("C   Transcript assignment")
    else:
        genes = pd.read_parquet(PREP / m.bundle / "gene_qc.parquet").iloc[:3]
        ax[2].bar(genes.gene, 100 * genes.n_q20 / genes.n_all, color=BLUE)
        ax[2].set(ylabel="Fraction at Q20 (%)", ylim=(0, 100))
        ax[2].set_title("C   Transcript quality")
    fig.tight_layout()
    return save(fig, dst / "xenium_qc.png")


def catalog_tables(mode):
    """Make one link row per evidence relation. Ambiguous alternatives are retained."""
    d, therapies, markers = meta.paper_tables()
    c = readtsv(MAN / "atlas_samples.tsv", keep_default_na=False)
    b = meta.bundle_index()
    r = meta.regions()
    ch = pd.DataFrame([z for scan in SCANS for z in page_info(scan)])
    tsv(ch, MAN / "akoya_channels.tsv")
    tsv(r, MAN / "akoya_regions.tsv")
    co = meta.cohort(d, c)
    root, _, _ = paths(mode)
    tsv(co, root / "cohort.tsv")
    tsv(d, root / "published_sections.tsv")
    links = match_regions(b, mode)
    tsv(links, root / "atlas_crosswalk.tsv")
    m = meta.map_records(d, b, r, c, links)
    # Preserve 1-to-many when the publication and release do not identify the same level.
    tsv(m, root / "section_map.tsv")
    pairs = m[m.scan != ""].copy()
    if mode == "pilot":
        pairs = pairs[pairs.region_raw == PILOT]
    require(len(pairs) == (1 if mode == "pilot" else 29), "Unresolved pairing count in metadata")
    tsv(pairs, root / "paired_plan.tsv")
    return d, co, b, r, c, links, m, pairs


def work_plan(mode):
    root, _, _ = paths(mode)
    return readtsv(
        root / "paired_plan.tsv",
        keep_default_na=False,
        dtype={"akoya_roi": str, "slide": str, "level": str, "slide_folder": str},
    )


def isolate_one(group, force=False):
    bundle = group.bundle.iloc[0]
    scan = group.scan.iloc[0]
    roi = group.akoya_roi.iloc[0]
    dst = output_dir(DER / "audit" / "isolation") / f"R{roi}.json"
    prep = prepare_region(bundle, force)
    from . import components, pairing

    link = DER / "audit" / "matches" / (bundle + ".parquet")
    fingerprint = digest(
        [
            sha(components.__file__),
            sha(pairing.__file__),
            prep["key"],
            group.to_csv(index=False),
            sha(link) if link.exists() else None,
            sha(header(scan)),
        ]
    )
    if dst.exists() and not force:
        z = readj(dst)
        if z["key"] == fingerprint:
            verify(z["hashes"])
            return pd.DataFrame(z["records"])
    result = isolation(group, force=force)
    artifacts = []
    for s in result.section:
        for folder in (section_dir(s), DER / "audit" / "sections" / s, DER / "sensitivity" / s):
            artifacts.extend(p for p in folder.iterdir() if p.is_file())
    writej(
        dst,
        dict(key=fingerprint, records=result.to_dict(orient="records"), hashes=hash_files(artifacts)),
    )
    return result


def isolate_job(args):
    pairs = work_plan(args.mode)
    groups = list(pairs.groupby("bundle", sort=True))
    if args.index is not None:
        groups = [groups[args.index]]
    for _, group in groups:
        print(isolate_one(group, args.force).to_string(index=False), flush=True)


def diagnostic_windows(s):
    """Windows for native resolution inspection, chosen without protein signal."""
    import cv2

    from .qptiff import channels

    src = DER / "audit" / "sections" / s
    a = readj(src / "section.json")
    pair = readj(src / "pair.json")
    if not pair["verified"]:
        return []
    transform = cv2.invertAffineTransform(np.asarray(pair["matrix_akoya_um_to_xenium_um"]))
    scan = a["scan"]
    pix = channels(scan)[0, "DAPI"]["pixel_um"]
    out = []

    def add(center, width, tag):
        corners = center + np.array([[i, j] for i in [-1, 1] for j in [-1, 1]]) * (width / 2 + 32)
        u = (corners @ transform[:, :2].T + transform[:, 2]) / pix
        box = np.r_[np.floor(u.min(0)), np.ceil(u.max(0))].astype(int)
        out.append(
            dict(
                section=s,
                scan=scan,
                tag=tag,
                center_x_um=float(center[0]),
                center_y_um=float(center[1]),
                width_um=width,
                box_native_px=box.tolist(),
            )
        )

    if s == PILOT_ID:
        for r in select_fields().itertuples():
            add(np.array([r.x_um, r.y_um]) + r.width_um / 2, r.width_um, r.purpose)
    else:
        pts = pd.read_parquet(src / "dapi_matches.parquet")[["x_um", "y_um"]].to_numpy()
        p = section_dir(s)
        g = Grid(**readj(p / "grid.json")["grid"])
        pts = pts[(g.contains(pts - 60)) & (g.contains(pts + 60))]
        require(len(pts) > 0, "No native diagnostic location")
        _, _, v = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
        axis = v[0] if v[0, 0] > 0 else -v[0]
        z = pts @ axis
        for q in (0.2, 0.5, 0.8):
            add(pts[np.argmin(abs(z - np.quantile(z, q)))], 64, f"axis_{q:.1f}")
    return out


def native_material(mode, plan_only=False):
    from .qptiff import MARKERS, fetch_group, groups, snippet_plan

    if mode == "pilot":
        sids = [PILOT_ID]
    else:
        ids = work_plan(mode).akoya_roi.unique()
        sids = [
            r["section"]
            for roi in ids
            for r in readj(DER / "audit" / "isolation" / f"R{roi}.json")["records"]
        ]
    windows = [z for s in sorted(sids) for z in diagnostic_windows(s)]
    ranges = []
    for scan in SCANS:
        batches = []
        for m in MARKERS:
            selected = [
                r["box_native_px"]
                for r in windows
                if r["scan"] == scan and (m == "DAPI" or r["section"] == PILOT_ID)
            ]
            if selected:
                batches.extend(snippet_plan(scan, m, selected))
        ranges.extend(batches)
        print(
            scan,
            len(batches),
            "native tile ranges",
            sum(k["end"] - k["start"] for k in batches),
            "bytes",
            flush=True,
        )
        if not plan_only:
            for g in groups(batches):
                fetch_group(g)
    if not plan_only:
        writej(paths(mode)[0] / "native_windows.json", dict(windows=windows, ranges=ranges))


def extra_qc():
    """Use released symbols to count transcript evidence, even for old schema lacking is_gene."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from .acquire import acquisition_plan
    from .xenium import STREAM

    tables = []
    for _, path, _ in acquisition_plan("panel-qc", "full"):
        if path.suffix != ".parquet":
            continue
        panel = readj(path.parent / "gene_panel.json")["payload"]
        symbols = {
            t["type"]["data"]["name"] for t in panel["targets"] if t["type"]["descriptor"] == "gene"
        }
        counts = np.zeros((len(STREAM), 3), int)
        idx = pd.Index(STREAM)
        for batch in pq.ParquetFile(path).iter_batches(
            250000, columns=["feature_name", "qv", "cell_id"]
        ):
            genes = pc.dictionary_encode(batch["feature_name"])
            j = idx.get_indexer(genes.dictionary.to_pylist())[genes.indices.to_numpy()]
            inlist = j >= 0
            q20 = inlist & (batch["qv"].to_numpy() >= 20)
            known = pc.not_equal(batch["cell_id"], "UNASSIGNED").to_numpy(zero_copy_only=False)
            for k, use in enumerate([inlist, q20, q20 & known]):
                counts[:, k] += np.bincount(j[use], minlength=len(STREAM))
        for gene, (total, high, assigned) in zip(STREAM, counts, strict=True):
            measured = gene in symbols
            require(measured or total == 0, "Absent gene has counts")
            tables.append(
                dict(
                    panel_id=panel["panel"]["identity"]["design_id"],
                    bundle=path.parent.name,
                    scope="smallest_file_panel_check",
                    gene=gene,
                    measured=measured,
                    n_all=total if measured else None,
                    n_q20=high if measured else None,
                    n_assigned_q20=assigned if measured else None,
                )
            )
    return pd.DataFrame(tables)


def qc_tables(frame):
    q, genes = [], []
    for k in sorted(frame.bundle.unique()):
        m = readj(PREP / k / "qc.json")
        summary = m["stats"].copy()
        seg = summary.pop("segmentation")
        q.append(
            dict(
                bundle=k,
                panel_id=m["panel_id"],
                **summary,
                **m["orientation"],
                pitch_um=m["ome"]["pitch_um"],
                segmentation=str(seg),
            )
        )
        genes.append(
            pd.read_parquet(PREP / k / "gene_qc.parquet").assign(
                panel_id=m["panel_id"], bundle=k, scope="paired"
            )
        )
    return pd.DataFrame(q), pd.concat(genes, ignore_index=True)


def physical_map(m, frame):
    """A section key identifies a tissue component. Preserve candidate levels as a set."""
    keep = []
    for r in frame.itertuples():
        for i in r.table_ids.split("|"):
            keep.append(
                dict(
                    table_id=i,
                    bundle=r.bundle,
                    section=r.section,
                    physical_pair_verified=r.verified,
                    level_resolved=r.level_resolved,
                    rotation_deg=r.rotation_deg,
                    fit_inliers=r.inliers,
                    akoya_native_um=r.akoya_pitch_um / 2,
                )
            )
    links = pd.DataFrame(keep)
    mapping = m.merge(links, on=["table_id", "bundle"], how="left", validate="m:m")
    mapping["xenium_unit"] = "um"
    mapping["akoya_unit"] = np.where(mapping.scan != "", "pixel_0", "")
    mapping["transform_status"] = np.select(
        [mapping.scan == "", mapping.section.isna(), mapping.physical_pair_verified.eq(True)],
        ["no_scan", "outside_pilot", "verified_pair_only"],
        default="unverified",
    )
    mapping["exclusion_reason"] = np.select(
        [
            mapping.scan == "",
            mapping.section.isna(),
            ~mapping.physical_pair_verified.eq(True),
            mapping.section.isin(frame.loc[~frame.handoff, "section"]),
        ],
        ["no_paired_protein", "outside_pilot", "no_DAPI_consensus", "donor_conflict"],
        default="",
    )
    return mapping


def summarize_sections(d, m):
    cols = [
        "bundle",
        "run",
        "slide_folder",
        "slide",
        "xenium_roi",
        "region_raw",
        "software",
        "segmenter",
        "panel_id",
        "scan",
        "akoya_roi",
        "atlas_sample",
        "level_conflict",
        "link_evidence",
        "section",
        "pitch_um",
        "akoya_native_um",
        "transform_status",
        "exclusion_reason",
        "biopsy_id",
    ]

    def unique(s):
        return "|".join(sorted({str(z) for z in s.dropna() if z != ""}))

    rel = m.groupby("table_id")[cols].agg(unique).reset_index()
    return d.merge(rel, on="table_id", validate="1:1")


def md_table(df):
    return "\n".join(
        ["| " + " | ".join(map(str, df.columns)) + " |", "|" + ("---|" * len(df.columns))]
        + [
            "| " + " | ".join(str(x).replace("|", ", ") for x in row) + " |"
            for row in df.itertuples(index=False, name=None)
        ]
    )


def components_plot(frame, dst):
    from .plotting import BLUE, RUST, TEAL, bar, plt, save

    subset = frame[frame.bundle.duplicated(keep=False)]
    if subset.empty:
        return []
    fig, axes = plt.subplots(2, 2, figsize=(7.7, 7.5))
    for ax, (k, g) in zip(axes.ravel(), subset.groupby("bundle"), strict=True):
        cells = pd.read_parquet(PREP / k / "cells.parquet", columns=["x_um", "y_um"])
        ax.scatter(cells.x_um, cells.y_um, s=0.22, c="#8a9296", linewidth=0)
        ax.set_title(f"Region {g.akoya_roi.iloc[0]}    ·    {g.scan.iloc[0]}")
        for r, c in zip(g.itertuples(), [TEAL, RUST, BLUE]):
            sub = pd.read_parquet(section_dir(r.section) / "cells.parquet", columns=["x_um", "y_um"])
            ax.scatter(sub.x_um, sub.y_um, s=0.25, c=c, linewidth=0, label=f"{r.donor}  C{r.component}")
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(
            markerscale=9,
            frameon=False,
            fontsize=7,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.002),
            handletextpad=0.1,
            columnspacing=0.9,
            ncol=len(g),
        )
        for sp in ax.spines.values():
            sp.set_visible(False)
        bar(ax, 500)
    fig.tight_layout()
    return [save(fig, dst / "composite_regions.png")]


def donor_blind_check(b, atlas, mode):
    """Reconcile against every sample, including possible donor mislabelling.

    Keep the atlas' declared donor in a separate column. Tiny overlaps are logged,
    not interpreted as section assignments.
    """
    from .crosswalk import atlas_donor

    records = []
    for bundle in b.itertuples():
        if mode == "pilot" and bundle.region_raw != PILOT:
            continue
        path = RAW / "S-BIAD3788" / bundle.bundle / "cells.parquet"
        frame = pd.read_parquet(path, columns=["cell_id", "x_centroid", "y_centroid"])
        frame["bundle"] = bundle.bundle
        require(
            len(frame) == bundle.n_cells_reported and frame.cell_id.is_unique, "Segmentation keys failed"
        )
        records.append(frame)
    raw = pd.concat(records, ignore_index=True)
    del records
    obs = pd.read_parquet(OBS, columns=["sample", "x_um", "y_um", "cell_id", "annotation"])
    stats = dict(
        atlas_n=len(obs),
        atlas_unique_barcodes=obs.cell_id.nunique(),
        atlas_missing_class=int(obs.annotation.isna().sum()),
        atlas_duplicate_within=int(obs.duplicated(["sample", "cell_id"]).sum()),
        raw_n=len(raw),
        raw_unique_barcodes=raw.cell_id.nunique(),
    )
    for d, suffix in ((raw, "_centroid"), (obs, "_um")):
        for k in "xy":
            d[k] = np.rint(d[k + suffix] * 1000).astype(np.int32)
        d["cell_id"] = d.cell_id.astype(str)
    keys = ["cell_id", "x", "y"]
    raw_ambiguous = raw.duplicated(keys, keep=False)
    obs_ambiguous = obs.duplicated(keys, keep=False)
    stats.update(raw_ambiguous=int(raw_ambiguous.sum()), atlas_ambiguous=int(obs_ambiguous.sum()))
    m = raw.loc[~raw_ambiguous].merge(obs.loc[~obs_ambiguous], on=keys, how="inner", validate="1:1")
    m["error_um"] = np.hypot(m.x_centroid - m.x_um, m.y_centroid - m.y_um)
    m = m[m.error_um <= 0.001]
    cross = (
        m.groupby(["bundle", "sample"], observed=True)
        .agg(n_exact=("cell_id", "size"), max_error_um=("error_um", "max"))
        .reset_index()
    )
    donors = {r.sample: atlas_donor(r.sample, r.donor) for r in atlas.itertuples()}
    rawdonors = b.set_index("bundle").donor_raw.to_dict()
    cross["donor_raw"] = cross.bundle.map(rawdonors)
    cross["donor_atlas"] = cross["sample"].map(donors).astype(str)
    cross["consistent"] = [
        donor in source.split(";")
        for donor, source in zip(cross.donor_atlas, cross.donor_raw, strict=True)
    ]
    cross["group_supported"] = cross.n_exact >= 20
    cross["quarantine"] = ~cross.consistent & cross.group_supported
    stats.update(
        n_exact=int(cross.n_exact.sum()),
        n_links=len(cross),
        n_conflicts=int(cross.quarantine.sum()),
        n_conflicting_cells=int(cross.loc[cross.quarantine, "n_exact"].sum()),
        n_concordant=int(cross.loc[cross.consistent & cross.group_supported, "n_exact"].sum()),
    )
    return cross, stats


def table_coverage(d, section):
    z = d.groupby(["condition", "time"]).agg(table3=("table_id", "size"), donors=("donor", "nunique"))
    g = section.groupby(["condition", "time"]).agg(
        components=("section", "size"), paired_donors=("donor", "nunique"), handoff=("handoff", "sum")
    )
    return z.join(g).fillna(0).astype(int).reset_index()


def handoff_summary(frame, donors, co, cross):
    c = co.copy()
    conflicts = set(cross.loc[cross.quarantine, "donor_atlas"])
    for value in cross.loc[cross.quarantine, "donor_raw"]:
        conflicts.update(value.split(";"))
    c["donor_label_conflict"] = c.donor.isin(conflicts)
    c["any_block_conflict"] = c.groupby("donor").block_conflict.transform("max")
    c["donor_hold"] = c.any_block_conflict | c.donor_label_conflict | c.atlas_time_conflict
    c["therapy_disposition"] = np.where(
        c.donor_label_conflict & c.therapy_disposition.eq("candidate_only"),
        "hold_donor_conflict",
        c.therapy_disposition,
    )
    c["record_links"] = c.biopsy_id.map(frame.groupby("biopsy_id").bundle.nunique()).fillna(0)
    c["psoriasis_stem_conflict"] = c.biopsy_id.isin(
        frame.loc[frame.replicate_label_conflict, "biopsy_id"]
    )
    c["method_components"] = (
        c.biopsy_id.map(frame.loc[frame.exclusion_reason == ""].groupby("biopsy_id").section.nunique())
        .fillna(0)
        .astype(int)
    )
    c["technical_repeat_only"] = c.n_replicates > 0
    c["therapy_atlas_source"] = "CellAtlas.io obs/Drug (public validation cells lack drug metadata)"
    ad = []
    for k in donors:
        d = c[c.donor == k]
        triad = {"baseline_L", "baseline_N", "week12"}
        ad.append(
            dict(
                donor=k,
                therapy_table2=d.therapy_table2.iloc[0],
                therapy_atlas=d.therapy_atlas.iloc[0],
                triad_present=triad.issubset(set(d.time)),
                block_hold=d.any_block_conflict.any(),
                time_hold=d.atlas_time_conflict.any(),
                donor_hold=d.donor_label_conflict.any(),
                drug_candidate=(d.therapy_table2 == "Dupilumab").all()
                and (d.therapy_atlas == "Dupilumab").all(),
                eligible=False,
            )
        )
    return c, pd.DataFrame(ad)


def verify_diagnostics(manifest):
    native = readj(manifest)
    for run in native["ranges"]:
        p = partpath(run)
        require(
            p.stat().st_size == run["end"] - run["start"] and sha(p) == readj(receipt(p))["sha256"],
            "Tile integrity failed",
        )
    sample = []
    for w in native["windows"]:
        if w["section"] != PILOT_ID:
            continue
        from .qptiff import MARKERS

        for m in MARKERS:
            a, _, pitch = crop(w["scan"], m, w["box_native_px"], level=0, runs=native["ranges"])
            sample.append(
                dict(
                    section=w["section"],
                    field=w["tag"],
                    marker=m,
                    pitch_um=pitch,
                    height_px=a.shape[0],
                    width_px=a.shape[1],
                    p01=np.percentile(a, 1),
                    p50=np.median(a),
                    p99=np.percentile(a, 99),
                    max_adu=int(a.max()),
                )
            )
    require(len(sample) == 18, "Incomplete native pilot")
    return pd.DataFrame(sample)


def report_audit(z, frame, q, adt, coverage, genes, links, mode):
    from .acquire import GIT

    panel = (
        genes[genes.gene.isin(meta.TARGETS)]
        .groupby(["panel_id", "gene", "measured"])
        .agg(files=("bundle", "size"), Q20=("n_q20", lambda a: a.sum(min_count=1)))
        .reset_index()
    )
    panel.Q20 = panel.Q20.apply(lambda v: f"{int(v):,}" if pd.notna(v) else "unmeasured")
    validation = frame[frame.publication_group == "validation"]
    extra = frame[frame.publication_group == "extra_levels"]
    p = q.iloc[0]
    held = links[links.quarantine][["donor_raw", "donor_atlas", "sample", "n_exact"]]
    provisional = mode == "pilot"
    message = (
        ""
        if provisional
        else f"""
Across the 17 validation labels, {z["validation_cells"]:,} cells link back to the raw segmentation. Two composite regions hold distinct donors, BK21 with CE3 (68086) and BK21 with BK51 (68085). Each of two further regions holds three separated components under one atlas label (68088 and 68091). That explains the difference between 15 validation regions, 17 labels and 21 physical components. The three-way splits agree at two grouping distances. Their level order is unresolved. Table 3 CE3 E1 S31 and release E1 S25 also disagree. Identity for reconstruction rests on the physical tissue, not level order. The X0072869 scan corresponds to folder and experiment slide 00728669 by GeoJSON, atlas XY and DAPI. All X0056853 levels belong to the development series in the raw ledger.

The donor-blind check found the following supported discrepancies.

{md_table(held)}

The D2 atlas label also matches 19,251 cells in BK25 S51. Exclude conflicting tissues from supervision and hold both donors for clinical reconciliation. No section is reassigned. Keep all BK22 data in development. Confirm the block reused for BK21 baseline and week 12 and that reused for BK30 baseline and day 14. BK30 also has reversed atlas time versus site labels. The four psoriasis donors CE3–CE6 each have five planned original and five technical repeat rows, plus extra validation levels for CE3 and CE4. The two March and April 2025 runs on the corresponding slides are retained separately. Match the replicate suffix only in conjunction with XY. Some atlas stems disagree even then. Table 3 non-lesional labels cannot resolve baseline versus week 8 by themselves.

{md_table(adt)}

All ten baseline sets have candidate triads. Table 2 and atlas drug metadata agree on methotrexate for BK27. At most nine drug candidates remain before other holds. No site-matched course has been independently verified. Clinical eligibility is disabled.
"""
    )
    return f"""# 01 · Steele data audit · {mode}

## Handoff

{z["handoff"]} verified same-tissue candidates proceed to independent registration checks from {frame.scan.nunique()} scans. Nothing is registered or authorized for supervised use at this step. The audit covers {len(q)} Xenium regions, {len(frame)} components, {frame.donor.nunique()} donors and {frame.block.nunique()} distinct raw block stems. The validation subset in scope contains {len(validation)} components from {validation.bundle.nunique()} regions and {validation.donor.nunique()} donors. The separate BK22 series contributes {len(extra)} components. Each remains a two-dimensional section. No serial links are estimated.

## Provenance and coverage

[Steele et al.](https://doi.org/10.1038/s41591-026-04738-3) and [Tables 2, 3 and 6](https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-026-04738-3/MediaObjects/41591_2026_4738_MOESM1_ESM.pdf) supply the sampling plan, clinical source and antigen names. Pages 46–55 and 58 were checked in the pinned supplement. [S-BIAD3788](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3788) lists {z["archive_files"]:,} objects, {z["archive_bytes"] / 1e9:.2f} GB, including {z["scan_bytes"] / 1e9:.2f} GB of QPTIFF. Archive metadata declares CC0. The [processed atlas](https://cellatlas.io/spatial-skin-atlas) and article retain their own terms. No raw slide or atlas redistribution. Original notebooks at [revision {GIT[:10]}](https://github.com/haniffalab/spatial_skin_atlas/tree/{GIT}) were inspected only. No author transform, aligned protein crop, independent vascular contour or independently verified dermal exclusion mask was found among the inventoried files. There was no access denial for the requested public subset.

The full release has {z["bundles"]} Xenium bundles, {z["slides"]} slide IDs, {z["runs"]} instrument/date/time keys and {z["published"]} Table 3 rows for {z["donors"]} donors and {z["blocks"]} block stems. The {z["biopsies"]} operational biopsy keys include condition to keep conflicting stems distinct pending review. They are provisional. Counts are not independent patient totals across rows.

{md_table(coverage)}
{message}
## Coordinate and segmentation checks

The atlas contains {z["atlas_n"]:,} observations in {z["atlas_labels"]} sample labels with {z["atlas_duplicate_within"]} excess within-label barcodes and {z["atlas_n"] - z["atlas_unique_barcodes"]} excess barcodes overall. Across the {z["raw_n"]:,} raw cells checked in this run, {z["n_concordant"]:,} links survive donor, region and coordinate checks. Audit all regions for conflicts without preselecting the donor. Accept a unique barcode and both centroids rounded to 0.001 µm, Euclidean difference ≤0.001 µm and at least 20 matches in the group. Smaller matches remain visible as isolated collisions. Separate dropout from unknown calls. Do not impute a missing class from a reused barcode.

Every focused 2D Xenium DAPI plane has zero-based crop corner (0,0), positive x right and positive y down. OME C0 supplies 0.2125 µm pixels, compared against experiment metadata. SubIFD level 2 has 0.85 µm pitch. Arrays are indexed y then x. Map an index to its centre by adding 0.5 before scaling and adding the absolute crop corner. The worst inverse-coordinate error was {q.roundtrip_error_um.max():.3g} µm. At pilot nuclear centroids the mean level-2 intensity was {p.native:.2f}, versus {p.flip_x:.2f}, {p.flip_y:.2f} and {p.xy_swapped:.2f} after x reversal, y reversal or exchange. Cell and nuclear outlines are overlaid at native resolution with 50 µm bars. The other scans were checked from their original XML Biomarker tags, TIFF resolution and orientation. The native Akoya pitch is 0.505345 µm. Level 1 is 1.010690 µm. The common analysis lattice uses 1 µm.

Among {q.n_cells.sum():,} cells, {q.n_cells_missing_polygons.sum():,} lack polygons, {q.n_cells_missing_nuclei.sum():,} lack nuclear polygons and {q.n_nuclei.sum():,} nuclear rings were read. Geometry validity repair affected {q.n_repaired.sum():,} cell and {q.n_nucleus_repaired.sum():,} nuclear rings. Original vertices are preserved. The raw stream has {q.n_rows.sum():,} records, {q.n_genic_q20.sum():,} Q20 gene transcripts, {q.n_unassigned_q20.sum():,} unassigned and {q.n_counts_disagree.sum():,} per-cell count mismatches. Explicit unassigned transcripts can inform point densities. {z["unresolved_region"]:,} cells lacked component support and {frame.excluded_competing.sum():,} were excluded at component boundaries or outside coverage. Retained cells number {frame.sample_n.sum():,} before whole-region conflict exclusions.

Mixed-donor components are seeded by matched cells. Other cells require a seed within 220 µm. Separate dense islands must agree under 200 and 250 µm grouping distances. A padded 4 µm lattice excludes competing or unassigned tissue within at least 128 µm. A 35 µm cell support with morphological closing proposes tissue. The dermal sampling proxy subtracts epithelial areas by a 20 µm Gaussian-smoothed fraction above 0.35 with two epithelial genes and at least three Q20 counts per positive cell. This may miss glands, tears or epidermal edges. It is a sampling aid pending review. RootSIFT matches confined on the fixed side to fitting blocks confirm orientation and area overlap. Consensus requires 12 inliers in at least five blocks, spread over 400 µm per axis and scale between 0.92 and 1.08. The {int(frame.inliers.min()):,}–{int(frame.inliers.max()):,} inliers per region component are identity evidence only. Held-out accuracy is a separate task.

## Label provenance and molecular availability

The atlas integrates expression across samples with scVI/scANVI and manual review. Expression inputs are broad and cohort-derived, so transferred classes could leak test information or include forbidden marker effects. The article and processing notebook also differ in the low-expression filter description. Primary calls therefore use frozen per-cell Q20 lineage rules in xenium.marker_calls without model fitting or outcome genes. The common pan-endothelial evidence, blood support and lymphatic conjunctions are explicit in code. Uncertain evidence is excluded from primary masks. The reviewed class dictionary maps VE subtypes and LE, flags unfamiliar VE calls, and reserves T, dendritic and fibroblast labels for later work. The separate sensitivity directory contains only coarse call and mural evidence. CCL19 is counted for availability only. Neither that gene nor immune, niche, treatment or disease variables enter prediction.

{md_table(panel)}

The paired panel uses all checked files. For nonpaired designs the smallest transcript file per design is a schema and quality check only. Some older exports lack is_gene, so the two ancillary checks use exact symbols in the corresponding gene panel. Missing rows are unmeasured. A measured zero remains zero. See panel_gene_qc.tsv for lineage evidence.

## Reproduction

Run the acquisition sequence and audit command in README.md. The source manifest pins URLs and catalog hashes. Files and byte ranges have separate checksums, source entity tags and byte counts. Join files by bundle to the many-to-many section map, then by table_id to sections.tsv or by section to physical_sections.tsv. The raw scan relation uses scan and akoya_roi. See region_qc.tsv, atlas_crosswalk.tsv, global_crosswalk.tsv, classes.tsv and the figures in results. The pilot fields are development-only positive, challenging and negative candidates selected from cells. None is a reader-confirmed negative.

Only required archive objects were transferred. Unused full scans, other morphology channels and expression matrices remain catalogued. HTTP interruptions resumed with byte-range validation. The CPU controller records resource limits and peak usage in the run log. HPC3 provides standard and large-memory CPU nodes plus V100, A30, A100, L40S and RTX6000 GPU options. TeX tools are available locally. Registration consumes DAPI pair records, Xenium grids and the original Akoya tile ranges. Supervised use requires the next spatial audit.
"""


def execute(args):
    from .acquire import acquisition_plan
    from .common import resolve
    from .qptiff import MARKERS

    mode = args.mode
    root, reports, results = paths(mode)
    figs = output_dir(results / "figures")
    meta.catalog()
    raw_inputs = [CAT / k for k in RECORDS] + [MAN / "sources.json", OBS, MAN / "atlas_samples.tsv"]
    managed = []

    def save_table(name, t, folder=root):
        path = folder / (name + ".tsv")
        tsv(t, path)
        managed.append(path)

    for action in ["headers", "metadata", "fields"] + (
        ["crosswalk", "panel-qc"] if mode == "full" else []
    ):
        raw_inputs.extend(p for _, p, _ in acquisition_plan(action, mode))
    for scan in SCANS:
        raw_inputs.extend(partpath(r) for r in plan(scan, 1, mode))
    if mode == "full":
        print("Verifying files and byte ranges", flush=True)
        files = meta.index_release()
        require(not (files.status == "incomplete").any(), "Interrupted acquisitions")
        inputs = readj(MAN / "atlas_source.json")
        raw_inputs.extend(resolve(p) for p in pd.read_parquet(MAN / "ranges.parquet").path)
        managed.extend(MAN / k for k in ["atlas_source.json", "files.parquet", "ranges.parquet"])
    else:
        raw_inputs.extend((RAW / "ranges" / "atlas").glob("*.bin"))
    native = root / "native_windows.json"
    if not native.exists():
        native_material(mode)
    raw_inputs.extend([native, *[partpath(r) for r in readj(native)["ranges"]]])
    save_table("native_qc", verify_diagnostics(native))
    raw_inputs.extend(
        receipt(p) for p in list(set(raw_inputs)) if p.is_relative_to(RAW) and receipt(p).exists()
    )
    print("Resolving section relationships", flush=True)
    d, co, b, r, c, links, m, p = catalog_tables(mode)
    managed.extend(
        root / (k + ".tsv")
        for k in ["published_sections", "atlas_crosswalk", "section_map", "paired_plan"]
    )
    managed.extend(
        MAN / (k + ".tsv") for k in ["bundles", "classes", "panels", "akoya_channels", "akoya_regions"]
    )
    cross, stats = donor_blind_check(b, c, mode)
    save_table("global_crosswalk", cross)
    print("Unrestricted ID audit", stats, flush=True)
    require(b.experiment_status.eq("verified").all(), "Unverified experiment metadata")
    require(b.loc[b.panel_sha256 != "", "panel_concordant"].all(), "Inconsistent gene annotation")
    require(set(MARKERS) <= set(readtsv(MAN / "akoya_channels.tsv").marker), "Missing markers")
    groups = work_plan(mode)
    isolated = []
    for bundle, group in groups.groupby("bundle", sort=True):
        t = isolate_one(group, args.force)
        isolated.append(t)
        cache = DER / "audit" / "isolation" / f"R{group.akoya_roi.iloc[0]}.json"
        managed.extend([cache, *[resolve(k) for k in readj(cache)["hashes"]]])
        managed.extend([DER / "audit" / "matches" / (bundle + ".parquet"), PREP / bundle / "qc.json"])
        managed.extend(PREP / bundle / k for k in readj(PREP / bundle / "qc.json")["artifacts"])
    frame = pd.concat(isolated, ignore_index=True)
    require(frame.section.is_unique and len(frame) == len(p), "Missing or duplicate section")
    frame["donor_conflict"] = frame.bundle.isin(cross.loc[cross.quarantine, "bundle"])
    frame["handoff"] = frame.verified & ~frame.donor_conflict
    frame["role"] = np.select(
        [~frame.handoff, frame.donor == "BK22"], ["exclude", "development"], default="outer_candidate"
    )
    frame["transform_status"] = np.where(
        frame.verified, "pair_verified_registration_pending", "unverified"
    )
    save_table("physical_sections", frame)
    rels = physical_map(m, frame)
    save_table("section_map", rels)
    save_table("sections", summarize_sections(d, rels))
    co, adt = handoff_summary(rels, meta.CANDIDATES, co, cross)
    save_table("cohort", co)
    save_table("therapy", adt)
    coverage = table_coverage(d, frame)
    save_table("coverage", coverage)
    q, genes = qc_tables(frame)
    if mode == "full":
        genes = pd.concat([genes, extra_qc()], ignore_index=True)
    save_table("region_qc", q)
    save_table("panel_gene_qc", genes)
    fields = select_fields()
    save_table("development_fields", fields)
    managed.extend([pilot_montage(fields, figs), qc_plot(q, figs), *components_plot(frame, figs)])
    z = dict(
        **stats,
        archive_files=len(rows()),
        archive_bytes=sum(r["Size"] for r in rows()),
        scan_bytes=sum(f["Size"] for f in rows() if f["Name"].endswith("qptiff")),
        bundles=len(b),
        slides=b.slide.nunique(),
        runs=b.run.nunique(),
        published=len(d),
        blocks=d.block.nunique(),
        donors=d.donor.nunique(),
        biopsies=len(co),
        atlas_labels=len(c),
        validation_cells=int(
            links.loc[links.accepted & (links.site_status == "Validation_dataset"), "n_exact"].sum()
        ),
        paired_regions=len(q),
        components=len(frame),
        handoff=int(frame.handoff.sum()),
        evaluable_donors=frame.loc[frame.role == "outer_candidate", "donor"].nunique(),
        unresolved_region=int(frame.groupby("bundle").n_unresolved_region.max().sum()),
        q20=int(q.n_genic_q20.sum()),
        n_cells=int(q.n_cells.sum()),
        retained=int(frame.sample_n.sum()),
        n_unassigned_q20=int(q.n_unassigned_q20.sum()),
        nuclei=int(q.n_nuclei.sum()),
        max_roundtrip_um=float(q.roundtrip_error_um.max()),
    )
    if mode == "full":
        z.update(
            cached_archive_bytes=int(files.bytes_cached.sum()),
            cached_atlas_bytes=inputs["bytes_cached"],
            n_complete_files=int(files.status.eq("verified").sum()),
            n_partial_files=int(files.status.eq("ranges_verified").sum()),
        )
    report = reports / "data_audit.md"
    atomic(report, report_audit(z, frame, q, adt, coverage, genes, cross, mode))
    managed.append(report)
    return Result(
        raw_inputs,
        managed,
        z,
        exclusions=list(frame.loc[~frame.handoff, "section"])
        + [
            "Unpaired bundles",
            "BK27 excluded from dupilumab candidates",
            "No reserved development donor in evaluation",
        ],
        deviations=[
            "Fixed marker-only primary calls because atlas transfer was joint and expression-wide",
            "Dermal mask is provisional",
            "Identity inferred from paired DAPI plus spatial evidence",
        ],
        needs=[
            "Independent dermal review",
            "Reconcile disputed donor, level, site and time metadata before any biological work",
        ],
        next_task="Register only verified, donor-consistent intersections using DAPI.",
        commands=[
            "python -m arborst.acquire " + k
            for k in [
                "catalog",
                "headers",
                "metadata",
                "atlas",
                "fields --mode " + mode,
                "protein --mode " + mode,
            ]
            + (["crosswalk", "panel-qc"] if mode == "full" else [])
        ]
        + [
            "python -m arborst.cli index --mode " + mode,
            "python -m arborst.cli isolate --mode " + mode,
            "python -m arborst.acquire native --mode " + mode,
        ],
    )
