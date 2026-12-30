"""Stage 03. Weak training targets, stratified field sampling and donor splits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import weak
from .audit import PILOT_ID, md_table, paths
from .common import (
    CFG,
    atomic,
    digest,
    hash_files,
    load_yaml,
    readj,
    readtsv,
    require,
    sha,
    tsv,
    writej,
)
from .components import section_dir
from .registration import BASE, CHANNELS, roster
from .runner import Result
from .xenium import Grid


def field_slice(f):
    return np.s_[int(f.y_px) : int(f.y_px + f.width_um), int(f.x_px) : int(f.x_px + f.width_um)]


def plot_examples(section, fields, dst):
    from .plotting import bar, plt, save, view

    g = Grid(**readj(section_dir(section) / "grid.json")["grid"])
    reg = BASE / section
    w = np.load(weak.root(section) / "weak.npz")
    state = w["state"]
    mask = w["domain"]
    weights = w["registration"]
    images = {m: np.load(reg / (k + ".npy"), mmap_mode="r") for m, k in CHANNELS.items()}
    fig, axes = plt.subplots(len(fields), 6, figsize=(12, 2.08 * len(fields) + 0.65), squeeze=False)
    for j, field in enumerate(fields.itertuples()):
        x, y = (np.asarray([field.x_um, field.y_um]) - g.origin).astype(int)
        sl = np.s_[y : y + field.width_um, x : x + field.width_um]
        m = mask[sl]
        z = state[(slice(None), *sl)]
        for col, (ax, name) in enumerate(
            zip(
                axes[j],
                ["CD31", "CD34", "Collagen IV", "Podoplanin", "Weak labels", "Supervision"],
                strict=True,
            )
        ):
            if col < 4:
                ax.imshow(view(images[name][sl], 0.1, 99.9, 0.65), cmap="gray", vmin=0, vmax=1)
            elif col == 4:
                a = np.repeat(view(images["DAPI"][sl])[:, :, None], 3, axis=-1) * 0.55
                for head, color in enumerate(
                    ([0.28, 0.82, 0.88], [0.92, 0.99, 1], [1, 0.55, 0.12], [1, 0.85, 0.5])
                ):
                    a[z[head] == 1] = color
                ax.imshow(a)
            else:
                a = np.zeros((*m.shape, 3))
                a[m] = np.array([0.41, 0.32, 0.55])
                use = z[0] >= 0
                a[use] = np.stack(
                    [
                        0.08 + 0.12 * weights[sl][use],
                        0.35 + 0.5 * weights[sl][use],
                        0.33 + 0.47 * weights[sl][use],
                    ],
                    axis=1,
                )
                a[z[0] == 1] = [0.97, 0.97, 0.99]
                ax.imshow(a)
            if not j:
                ax.set_title(name)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_xlim(-0.5, field.width_um - 0.5)
            ax.set_ylim(field.width_um - 0.5, -0.5)
            bar(ax, 50, pitch=1.0)
        axes[j, 0].set_ylabel(field.title, fontsize=8.5)
    fig.subplots_adjust(left=0.03, right=0.994, bottom=0.09, top=0.935, hspace=0.04, wspace=0.03)
    fig.text(
        0.033,
        0.045,
        "Cyan marks blood wall, orange lymphatic wall and lighter tones visible lumen candidates. All labels are protein-derived proxies.",
        fontsize=8.5,
    )
    fig.text(
        0.033,
        0.017,
        "Blood wall supervision shows positives in white, evidence of absence in teal, uncertainty in purple and excluded area in black. Scale bars span 50 µm.",
        fontsize=8.5,
    )
    return save(fig, dst, dpi=170)


def eligible(mode):
    q = readtsv(
        paths(mode)[2] / "registration_qc.tsv", required=["section", "passing", "valid_dermis_um2"]
    )
    r = roster(mode)
    require(
        q.section.is_unique and set(q.section) == set(r.section), "Incomplete registration inventory"
    )
    return (
        r.merge(q[q.passing][["section", "valid_dermis_um2"]], on="section", validate="1:1")
        .sort_values("section")
        .reset_index(drop=True)
    )


def prepare_one(row, mode, force=False):
    from . import design, sampling
    from .runner import validate

    s = row.section
    record = weak.weak_section(s, force, mode)
    require(record["summary"]["domain_um2"] == row.valid_dermis_um2, "Registered tissue changed")
    p = weak.root(s)
    fp = p / "frame.tsv"
    tag = p / "frame.json"
    grid = section_dir(s) / "grid.json"
    require(
        hash_files([grid]).items() <= validate(1, mode, False)["output_hashes"].items(), "Changed grid"
    )
    key = digest(
        [
            record["hashes"],
            sha(p / "weak.json"),
            sha(grid),
            sha(sampling.__file__),
            sha(design.SPEC),
            row.donor,
            s,
        ]
    )
    if not force and tag.exists() and fp.exists() and readj(tag) == {"key": key, "sha256": sha(fp)}:
        return record
    q = sampling.section_frame(row, load_yaml(design.SPEC)["sampling"])
    tsv(q, fp)
    writej(tag, {"key": key, "sha256": sha(fp)})
    return record


def worker(args):
    require(args.phase == "weak", "Expected reference --phase weak")
    a = eligible(args.mode)
    if args.index is not None:
        require(0 <= args.index < len(a), "Section outside roster")
        a = a.iloc[[args.index]]
    for row in a.itertuples():
        rec = prepare_one(row, args.mode, args.force)
        print(row.section, rec["summary"]["stats"], flush=True)


def atlas_text(mode, stats, fold_count, tab, field_count, quality, precision, readers):
    s = stats
    show = tab.pivot(index="donor", columns="label", values="pct_positive_of_known").reset_index()
    est = precision.loc[precision.assumed_sd.eq(0.2) & precision.assumed_icc.eq(0.1)].iloc[0]
    pilot = mode == "pilot"
    note = (
        "BK22 development only. These fields are for calibration."
        if pilot
        else (
            "The 20 evaluation sections come from eight donors on two validation scans. All eight retained BK22 sections are in development. "
            "Only the S17 section contributes calibration fields. The unresolved BK22/BK25 conflict remains out."
        )
    )
    return f"""# 03 · Protein references and study design · {mode}

## What can be evaluated

{note} The current independent layer is **{readers["status"]}**. {readers["verified_reads"]} readings with verified provenance have been returned. No field without an explicit negative call is a confirmed negative. Reader agreement, diagnostic accuracy and biological fitness remain unresolved. The protein-derived comparison can proceed under the frozen protocol.

## Protein-only labels

Each 1 µm pixel is positive (1), negative (0) or unknown (−1) for each of four targets. The eligible domain is registered provisional dermis. The five protein planes and the post-Xenium instrument's DAPI supply the visual evidence. No Xenium vascular call, cell class or predicted probability enters the label construction. The provisional dermal screen comes from the earlier compartment audit. The reference is therefore conditional on both instruments and the support screen.

Remove saturated neighborhoods, smooth at σ = 1 µm and subtract a 25 µm square opening from CD31 and podoplanin. Scale by the section median and 99.5th percentile, with a minimum 5 ADU contrast. These fixed per-section transforms do not pool donors. A strong CD31 seed near CD34 or collagen IV can grow into weaker supported signal. CD34 and SMA alone cannot seed a wall. Podoplanin also requires nearby CD31 and weak CD34, with SMA and morphology checks. Reject compact nuclear blobs, broad dense regions and insufficiently seeded islands. Mark disputed pixels and diffuse nuclear haze unknown. A 1 µm closing can link wall fragments. Require at least 20 µm² of wall and 4 µm² of seed. A candidate hole must have 10–2,000 µm², circumferential direct evidence across at least 70% of 12 sectors, a compatible rim and depressed interior signal. Unresolved holes do not supply known lumen negatives.

The training weight is class validity times stain confidence times cross-fitted registration weight. The latter is physically separate from stain confidence (stored as bytes divided by 255). Known negatives have confidence 0.55. A supported opening receives 0.72. Only geometric support and label validity determine the scoring mask. Component IDs are local to section and lineage. An extended or fragmented proxy can merge or split profiles. No pathologist has verified these identities.

The development pass added background removal, seed-fraction and diffuse-intensity screens before the lock. See runs/history/weak_initial for the earlier development recipe. In the development image some bright CD31 structures lack a usable outline, and several openings have no accepted lumen. Stain context can mimic an endothelial edge. Review the color key and supervision masks in [the reference sheet](../../results/pilot/figures/reference_atlas.png) for the pilot or the full sheet under results/figures. No test error was used for these choices.

### Positive percentage of known area by donor

{md_table(show.round(4))}

Full counts of positive, unknown and negative pixels, effective weights, individual marker anchors, rejected objects and area outside the field frame accompany these summaries. See reference_prevalence.tsv, reference_by_donor.tsv, reference_qc.tsv and field_coverage.tsv in the corresponding results folder. Totals use physical intersections, including repeated levels.

## Sampling and review

The sampling seed is 391429. Form complete, nonoverlapping 192 µm squares at each crop origin. Exclude any square touching competing tissue padding. Rank the median depth over registered dermis within section by distance to the epithelial proxy, or tissue edge in its absence. Use thirds with row-major ties. A primary square requires at least 60% supported dermis. Allocate one draw per nonempty section-by-depth stratum then apportion the remainder by unused capacity. Draw with equal probability without replacement within each stratum. The recorded inclusion probability is n/N. The inverse is the primary weight. Coverage refers only to the sampled frame, with no extrapolation to areas with zero inclusion probability.

The challenge draw follows the primary draw. Score the remaining squares with at least 35% supported area by small enclosed profiles, elongated components, closely spaced centers, partial borders, collagen/podoplanin context, nuclear voids, lymphatic evidence or low CD31. Draw uniformly from the top three remaining candidates for each type. The challenge probability is conditional on the previous draws and is excluded from population weights. These are enrichment cues, with no guarantee a named feature is present. Check the private linkage for scores, sample type, section coordinates and reader allocations. No pixels overlap across selected fields in the same release region.

{s["primary_fields"]} primary and {s["challenge_fields"]} challenge fields cover {s["sampled_um2"] / 1e6:.3f} mm² of unique supported tissue. {s["double_read"]} of {s["fields"]} fields request two independent reads. Two primary fields per depth and two challenges per evaluation donor are assigned twice. All calibration fields request double reading. A discrepancy requires a separate adjudicator and preservation of both originals. The coordinator holds the linkage and verifies identity, declarations, timing and the source files. Distribute only the assigned anonymized packet and instructions. OME-TIFF planes, empty GeoJSON and a declaration accompany each packet. Treat ignored and indeterminate regions as unscored. No model, disease, transcript or transferred cell label appears in the packet.

{md_table(field_count)}

### Planned precision

No pilot inter-reader variance is available. The illustrative normal half-width for a balanced mean is 1.96 × SD × sqrt((ρ + (1−ρ)/m)/D), where ρ is within-donor correlation, m fields per donor and D donors. At the planned eight donors, SD 0.20 and ρ 0.10, 18 fields give {est.approximate_half_width:.3f}. The corresponding approximate requirement for ±0.05 is {est.required_per_donor:.0f} fields per donor. With higher donor variation that target may be impossible at eight donors. The scenarios omit unequal weights and are not certificates of precision. Reconsider sample size only in a new study with measured reader variance.

## Splits and lock

{md_table(fold_count)}

LODO reserves one donor for testing and two for validation. The whole donor is excluded from fitting, stopping, threshold selection and model choice for its test fold. All repeated levels and publication rows inherit the donor role, even if unmatched. Components in a shared raw region must pass the physical padding screen. The additional slide design holds out all four donors on a scan. Donors are nested in acquisition scans among the evaluation donors. Slide and donor composition cannot be separated using these data. Neither scan is a population replicate.

Protocol SHA-256 `{s["protocol_sha256"]}`. The lock covers role assignments and sampled fields. Independent contour evidence is reserved exclusively for the outer donor. Proxy evaluation uses held-out algorithmic labels. Unsupported segments, inner contours and clinical contrasts remain unavailable. Do not infer vascular connectivity or treatment effects. The next step is to build the section-local geometry comparator.
"""


def execute(args):
    from . import design, readers, sampling

    mode = args.mode
    pilot = mode == "pilot"
    man, rep, res = paths(mode)
    spec = load_yaml(design.SPEC)
    c = spec["sampling"]
    require(
        spec["label_order"] == weak.ORDER
        and spec["reference"]["training"] == load_yaml(weak.CONFIG)["version"],
        "Wrong label set",
    )
    rows = eligible(mode)
    frame = design.build_folds(rows, spec, mode)
    design.check_folds(frame)
    pub = design.cohort_assignment(frame, readtsv(man / "sections.tsv", keep_default_na=False))
    r_inputs = [
        man / "physical_sections.tsv",
        man / "sections.tsv",
        res / "registration_qc.tsv",
        man / "development_fields.tsv",
    ]
    outputs = []
    prevalence = []
    qc = []
    anchors = []
    all_frames = []
    for row in rows.itertuples():
        rec = prepare_one(row, mode, args.force)
        s = row.section
        print("Checked", s, flush=True)
        folder = weak.root(s)
        r_inputs.extend([*weak.inputs(s), section_dir(s) / "grid.json", BASE / s / "transform.json"])
        outputs.extend(
            folder / k
            for k in ["frame.tsv", "frame.json", "weak.json", "weak.npz", "components.parquet"]
        )
        table = readtsv(folder / "frame.tsv")
        if row.role != "development" or s == PILOT_ID:
            all_frames.append(table)
        a = rec["summary"]
        for channel, v in a["anchors"].items():
            anchors.append(dict(section=s, channel=channel, **v))
        qc.append(
            dict(
                section=s,
                donor=row.donor,
                role=row.role,
                dermis_um2=row.dermis_proxy_um2,
                domain_um2=a["domain_um2"],
                clean_um2=a["clean_um2"],
                disputed_um2=a["n_conflicts"],
                diffuse_um2=a["diffuse_excluded_um2"],
                peak_mib=rec["peak_mib"],
                seconds=rec["seconds"],
                job=rec["job_id"],
                **{
                    lineage + "_" + k: v
                    for lineage, items in a["stats"].items()
                    for k, v in items.items()
                },
            )
        )
        prevalence.extend(rec["prevalence"])
    qc = pd.DataFrame(qc)
    a = pd.concat(all_frames, ignore_index=True)
    r = rows[["section", "scan", "slide", "bundle", "role", "condition", "time", "block", "donor"]]
    samples = pd.concat(
        [
            sampling.sample_donor(g, c, d == spec["design"]["development_donor"])
            for d, g in a.groupby("donor")
        ],
        ignore_index=True,
    ).merge(r, on=["section", "donor"], validate="m:1")
    fields = samples[samples.selected].copy().sort_values("field_id").reset_index(drop=True)
    sampling.check_coverage(fields)
    fields["overlap_um2"] = 0
    coverage = qc[["section", "donor", "role", "dermis_um2", "domain_um2", "clean_um2"]].copy()
    for key, g in [
        ("frame", samples[samples.primary_eligible]),
        ("primary", fields[fields["sample"] == "primary"]),
        ("challenge", fields[fields["sample"] == "challenge"]),
    ]:
        t = g.groupby("section").valid_um2.agg(["size", "sum"])
        coverage[key + "_n"] = coverage.section.map(t["size"]).fillna(0).astype(int)
        coverage[key + "_um2"] = coverage.section.map(t["sum"]).fillna(0).astype(int)
    coverage["outside_frame_um2"] = coverage.domain_um2 - coverage.frame_um2
    coverage["unsupported_um2"] = coverage.dermis_um2 - coverage.domain_um2
    require(coverage[["outside_frame_um2", "unsupported_um2"]].min().min() >= 0, "Repeated area")
    counts = (
        frame.groupby(["fold", "design", "role"])
        .agg(
            donors=("donor", "nunique"),
            sections=("section", "size"),
            acquisitions=("scan", "nunique"),
            shared_scan_sections=("shared_scan", "sum"),
            shared_region_sections=("shared_bundle", "sum"),
        )
        .reset_index()
    )
    counts_wide = counts.pivot(index="fold", columns="role", values="donors").reset_index()
    dt = fields.groupby(["donor", "review_use"])
    fcounts = dt.agg(
        fields=("field_id", "size"),
        supported_um2=("valid_um2", "sum"),
        double_read=("double_read", "sum"),
    ).reset_index()
    fcounts["primary"] = dt["sample"].agg(lambda x: int((x == "primary").sum())).to_numpy()
    fcounts["challenge"] = fcounts.fields - fcounts.primary
    pre = pd.DataFrame(prevalence).merge(r, on="section", validate="m:1")
    require(
        (pre.positive_um2 + pre.negative_um2 + pre.unknown_um2 == pre.eligible_um2).all(), "Area budget"
    )
    pre["pct_positive_of_known"] = 100 * pre.positive_um2 / pre.known_um2.replace(0, np.nan)
    summed = [k for k in pre if k.endswith("_um2")] + ["lineage_components"]
    tab = pre.groupby(["donor", "label"])[summed].sum().reset_index()
    tab["pct_positive_of_known"] = 100 * tab.positive_um2 / tab.known_um2.replace(0, np.nan)
    planning = sampling.precision(c, 8)
    by_fold = [
        (man / "folds.tsv", frame),
        (man / "folds_publication.tsv", pub),
        (man / "field_frame.tsv", samples),
        (man / "field_linkage.tsv", fields),
        (man / "fold_counts.tsv", counts),
    ]
    for p, df in by_fold + [
        (res / "field_coverage.tsv", coverage),
        (res / "reader_draw.tsv", fcounts),
        (res / "reader_precision_scenarios.tsv", planning),
        (res / "reference_prevalence.tsv", pre),
        (res / "reference_by_donor.tsv", tab),
        (res / "reference_qc.tsv", qc),
        (res / "reference_anchors.tsv", pd.DataFrame(anchors)),
    ]:
        tsv(df, p)
        outputs.append(p)
    dev = readtsv(man / "development_fields.tsv")
    dev["title"] = ["Blood-rich candidate", "Mixed evidence", "No endothelial calls"]
    fig = plot_examples(PILOT_ID, dev, res / "figures" / "reference_atlas.png")
    outputs.append(fig)
    outputs.extend(readers.export_kit(fields, mode))
    reading = readers.validate_returns(fields, mode)
    reading.pop("fields")
    writej(res / "reader_status.json", reading)
    outputs.append(res / "reader_status.json")
    lock = design.freeze(mode, [p for p, _ in by_fold] + [weak.CONFIG, CFG / "registration_lock.json"])
    outputs.extend([lock, design.CHECKSUM])
    require(set(design.folds(mode).section) == set(frame.section), "Locked design mismatch")
    stats = {
        "sections": len(rows),
        "donors": rows.donor.nunique(),
        "evaluation_donors": rows[rows.role.ne("development")].donor.nunique(),
        "evaluation_sections": int((rows.role != "development").sum()),
        "folds": frame.fold.nunique(),
        "fields": len(fields),
        "primary_fields": int((fields["sample"] == "primary").sum()),
        "challenge_fields": int((fields["sample"] == "challenge").sum()),
        "double_read": int(fields.double_read.sum()),
        "sampled_um2": int(fields.valid_um2.sum()),
        "verified_reads": reading["verified_reads"],
        "reference_type": "registered_protein_proxy",
        "reader_status": reading["status"],
        "protocol_sha256": sha(design.SPEC),
    }
    text = atlas_text(mode, stats, counts_wide, tab, fcounts, coverage, planning, reading)
    if not pilot:
        text = text.replace("../../results/pilot/figures/", "../results/figures/")
    atomic(rep / "reference_atlas.md", text)
    outputs.append(rep / "reference_atlas.md")
    return Result(
        inputs=r_inputs,
        outputs=outputs,
        summary=stats,
        status="partial",
        exclusions=[
            "Disputed donor identity",
            "BK22 reserved for development and excluded from evaluation",
        ],
        deviations=["No measured reader variation. Report precision scenarios only."],
        needs=[
            "Verified blinded reads, independent calibration and adjudication of discrepant reads",
            "Confirmation of dermal exclusions and negative fields",
        ],
        next_task="Run deterministic geometry under the sealed design. Keep independent evaluation pending.",
        commands=[]
        if pilot
        else ["sbatch --parsable --array=1-27%9 scripts/cpu.sbatch reference --mode full --phase weak"],
        configs=[design.SPEC, weak.CONFIG, CFG / "registration_lock.json"],
    )
