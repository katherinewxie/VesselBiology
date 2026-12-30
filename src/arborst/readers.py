"""Blinded, six-channel field packets and a separate, coordinator-verified import.

Keep the private linkage and returns off the reader distribution. The importer
records independent vectors for later outer evaluation. It never fits, scores,
edits the originals, or treats an empty template as a negative finding.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd
import shapely
import tifffile
from shapely.affinity import translate
from shapely.geometry import mapping, shape

from .common import (
    CFG,
    DER,
    ROOT,
    atomic,
    digest,
    output_dir,
    readj,
    readtsv,
    require,
    safe_id,
    sha,
    tsv,
    writej,
)

KIT = ROOT / "review"
PROTOCOL = CFG / "protocol.yaml"
SIDE = 192
PITCH = 1.0
CHANNELS = {
    "DAPI": "dapi",
    "CD31": "cd31",
    "CD34": "cd34",
    "SMA": "sma",
    "Collagen IV": "collagen_iv",
    "Podoplanin": "podoplanin",
}
LINEAGES = ("blood", "lymphatic")
LEDGER = ["field_id", "reader_id", "geojson_sha256", "statement_sha256", "verified_by", "verified_utc"]
BLANK = {"type": "FeatureCollection", "features": []}
INSTRUCTIONS = """# Blinded vascular profile review

Work from the assigned images alone. Preserve the originals. Do not consult models,
other readers, clinical information or cell labels. An adjudicator can inspect both
submitted tracings after the two independent reads have closed. Keep images and
returns in authorized storage. Use only the assigned reader code.

## View each field

Open the OME-TIFF as fluorescence in QuPath or an equivalent multichannel viewer.
The square spans 192 µm on each side at 1 µm per pixel. Coordinates start at the
top left pixel corner and increase rightward in x and downward in y. Pixel centres
start at (0.5, 0.5). The registered 16-bit intensities have no burned-in overlays.
Adjust the display range of each channel separately and check weak channels alone.

| Plane | Channel | Use |
|---|---|---|
| 1 | DAPI | Nuclear morphology and tissue context |
| 2 | CD31 | Coherent endothelial lining |
| 3 | CD34 | Vascular context, with stromal staining possible |
| 4 | SMA | Mural context, with nonspecific staining possible |
| 5 | Collagen IV | Basement membrane context |
| 6 | Podoplanin | Lymphatic context, with epithelial or stromal staining possible |

Look for a coherent CD31-positive lining and supporting morphology for blood.
Use CD34 or collagen IV as context. Exclude isolated leukocytes and stromal CD34.
Require compatible endothelial morphology for a podoplanin-positive lymphatic.
Exclude ducts, glands and tears. Low nuclear signal alone cannot establish a lumen.
Trace a visible inner border even when the space contains erythrocytes.

## Draw and name the objects

Use one local ID per visible profile. Select each annotation and press Enter to
[edit its name](https://qupath.readthedocs.io/en/stable/docs/starting/annotating.html).
Use the five parts below separated by a vertical bar, as in
`p01|blood|outer|certain|complete`.

1. Use a local ID of letters, digits, underscores or hyphens.
2. Choose `blood`, `lymphatic` or `unknown`. Unknown lineage requires uncertainty.
3. Use one `outer` polygon for the external silhouette, including enclosed spaces.
   Trace visible footprints for open ribbons. Never join unrelated tips or branches.
   Use separate `inner` polygons only for enclosed visible lumens. They must lie
   strictly inside the outer polygon. Use `wall` polygons for observed wall tissue,
   excluding lumens and unobserved interiors. Trace interpretable wall arcs as
   `segment` lines. Reuse the same ID and lineage on all parts. Keep each part inside
   the outer polygon. Distinct profiles cannot overlap in area.
4. Choose `certain` or `uncertain`. Mark disputed contours, lineage and branch points
   as uncertain. Leave indeterminate lumens untraced. A missing trace conveys no
   negative evidence for a lumen or segment.
5. Choose `complete` or `truncated`. Mark crop-edge profiles and damaged ends truncated.
   Exclude artificial closures from visible arcs. Inner polygons must be complete.

Name polygons covering tissue without interpretable evidence simply `ignore`.
This includes nondermal areas, folds, tears and severe staining artifacts. These
regions override all other marks. Use simple polygons or lines, one per object.
Do not trace a silhouette interior as wall just to complete a mask.

## Return two files per field

Use the matching blank GeoJSON as the format template.
[Export the annotations as GeoJSON](https://qupath.readthedocs.io/en/stable/docs/advanced/exporting_annotations.html)
in a FeatureCollection. Keep the original pixel grid and the object names in
`properties.name`. Return `<field_id>.geojson` even when its features list is empty.

Complete a copy of `<field_id>.json`. Retain the field, scale and checksums.
Use `independent` or `adjudication` as the assigned role. For each lineage, set
`positive` for a certain outer contour, `negative` only after finding no compatible
profile throughout the assessable field, or `unknown` when inconclusive. Also list
every explicitly excluded lineage in `negative_confirmed`, for example
`["blood", "lymphatic"]` for a confirmed double negative. An uncertain candidate
cannot establish absence. A fully ignored field requires two unknown calls.

Set `manual_blinded` to true only if the review met the blinding rules.
Sign by entering your assigned code in `signed_by` and enter the UTC signing time
in `signed_utc` using `YYYY-MM-DDThh:mm:ssZ`. Your signature covers both files,
including every negative call. Send them to the coordinator for source verification.
"""


def kit_path(mode):
    require(mode in ("pilot", "full"), "Unknown reader mode")
    return KIT if mode == "full" else KIT / "pilot"


def to_section_um(geometry, field):
    """QuPath coordinates use pixel corners, just like the fixed grid origin."""
    return translate(geometry, float(field.x_um), float(field.y_um))


def to_field_px(geometry, field):
    return translate(geometry, -float(field.x_um), -float(field.y_um))


def _check_linkage(fields):
    cols = {"field_id", "section", "x_px", "y_px", "width_um", "x_um", "y_um", "double_read"}
    require(cols.issubset(fields) and len(fields), "Incomplete field linkage")
    require(fields.field_id.is_unique, "Duplicate field")
    require(not fields.duplicated(["section", "x_px", "y_px"]).any(), "Duplicate physical field")
    for f in fields.itertuples():
        require(isinstance(f.field_id, str) and len(safe_id(f.field_id)) >= 8, "Need opaque field IDs")
        require(
            isinstance(f.section, str) and safe_id(f.section) not in f.field_id,
            "Section identifier in reader packet",
        )
        for key in ("donor", "condition", "sample", "role"):
            private = str(getattr(f, key, "")).casefold().replace("-", "_")
            opaque = f.field_id.casefold().replace("-", "_")
            require(
                not private or f"_{private}_" not in f"_{opaque}_", "Private identifier in reader packet"
            )
        require(isinstance(f.double_read, (bool, np.bool_)), "Invalid reader assignment")
        require(f.width_um == SIDE and np.isfinite([f.x_um, f.y_um]).all(), "Unexpected field grid")
    for _, group in fields.groupby("section"):
        xy = group[["x_px", "y_px"]].to_numpy(dtype=float)
        for i in range(1, len(xy)):
            require(not np.all(np.abs(xy[:i] - xy[i]) < SIDE, axis=1).any(), "Overlapping reader fields")


def _crops(fields):
    """Look up section support once. Never send the sampling mask to the reader."""
    _check_linkage(fields)
    for section, group in fields.groupby("section"):
        reg = DER / "registration" / section
        transform = readj(reg / "transform.json")
        g = transform["grid_fixed"]
        dims = tuple(g["shape"])
        require(g["pitch"] == PITCH and transform["channel_keys"] == CHANNELS, "Registration mismatch")
        with np.load(reg / "support.npz") as z, np.load(DER / "inputs" / section / "support.npz") as m:
            valid = z["valid"] & m["dermis"]
            forbidden = m["forbidden"]
        require(valid.shape == forbidden.shape == dims, "Support grid mismatch")
        images = []
        for key in CHANNELS.values():
            channel = np.load(reg / (key + ".npy"), mmap_mode="r", allow_pickle=False)
            require(channel.shape == dims and channel.dtype == np.uint16, "Invalid registered plane")
            images.append(channel)
        for f in group.itertuples():
            x, y = int(f.x_px), int(f.y_px)
            require(x == f.x_px and y == f.y_px and min(x, y) >= 0, "Invalid field index")
            require(x + SIDE <= dims[1] and y + SIDE <= dims[0], "Field outside section")
            require((x + g["x0"], y + g["y0"]) == (f.x_um, f.y_um), "Wrong field origin")
            sl = np.s_[y : y + SIDE, x : x + SIDE]
            require(valid[sl].any() and not forbidden[sl].any(), "Unsupported or mixed field")
            yield f, valid[sl].copy(), np.stack([a[sl] for a in images])


def _image_bytes(fid, planes):
    # A random or time-based TIFF UUID would defeat byte-exact reproduction.
    buf = io.BytesIO()
    tifffile.imwrite(
        buf,
        planes,
        kind="ome",
        photometric="minisblack",
        compression="deflate",
        resolution=(10000, 10000),
        resolutionunit="CENTIMETER",
        metadata={
            "axes": "CYX",
            "UUID": str(UUID(digest(["ArborST", fid])[:32])),
            "Name": fid,
            "Channel": {"Name": list(CHANNELS)},
            "PhysicalSizeX": PITCH,
            "PhysicalSizeY": PITCH,
            "PhysicalSizeXUnit": "µm",
            "PhysicalSizeYUnit": "µm",
        },
    )
    return buf.getvalue()


def _statement(fid, image_sha, rules_sha):
    return {
        "field_id": fid,
        "pitch_um": PITCH,
        "side_px": SIDE,
        "image_sha256": image_sha,
        "rules_sha256": rules_sha,
        "protocol_sha256": sha(PROTOCOL),
        "role": None,
        "manual_blinded": None,
        "signed_by": None,
        "signed_utc": None,
        "calls": dict.fromkeys(LINEAGES),
        "negative_confirmed": [],
    }


def export_kit(fields, mode):
    """Release assigned packets in opaque order without selection or patient data."""
    dst = output_dir(kit_path(mode))
    # Avoid revealing section groups through output order and modification times.
    crops = {f.field_id: _image_bytes(f.field_id, a) for f, _, a in _crops(fields)}
    with tempfile.TemporaryDirectory(dir=dst) as tmp:
        work = Path(tmp)
        folder = output_dir(work / "fields")
        rules = work / "README.md"
        atomic(rules, INSTRUCTIONS)
        rules_sha = sha(rules)
        paths = [rules]
        index = []
        for fid in sorted(crops):
            image = folder / (fid + ".ome.tif")
            vector = folder / (fid + ".geojson")
            statement = folder / (fid + ".json")
            atomic(image, crops[fid])
            image_sha = sha(image)
            writej(vector, BLANK)
            writej(statement, _statement(fid, image_sha, rules_sha))
            paths.extend([image, vector, statement])
            index.append(
                {
                    "field_id": fid,
                    "image_sha256": image_sha,
                    "template_sha256": sha(vector),
                    "statement_sha256": sha(statement),
                }
            )
        packets = work / "packets.tsv"
        tsv(pd.DataFrame(index), packets)
        paths.append(packets)
        output_dir(dst / "fields")
        released = [dst / p.relative_to(work) for p in paths]
        for src, out in zip(paths, released, strict=True):
            require(
                not out.exists() or sha(out) == sha(src),
                f"Preserve changed reader kit before rebuilding {out}",
            )
        for src, out in zip(paths, released, strict=True):
            if not out.exists():
                src.replace(out)
    return released


def _feature(item):
    require(
        isinstance(item, dict)
        and item.get("type") == "Feature"
        and isinstance(item.get("geometry"), dict),
        "Missing feature geometry",
    )
    props = item.get("properties", {})
    require(
        isinstance(props, dict) and props.get("objectType", "annotation") == "annotation",
        "Only manual annotations allowed",
    )
    name = props.get("name", "")
    require(isinstance(name, str), "Invalid annotation name")
    if name == "ignore":
        pid, lineage, part, certainty, extent = None, None, "ignore", None, None
    else:
        parts = name.split("|")
        require(len(parts) == 5, "Expected five annotation name fields")
        pid, lineage, part, certainty, extent = parts
        safe_id(pid)
        require(lineage in (*LINEAGES, "unknown"), "Unknown lineage code")
        require(part in ("outer", "inner", "wall", "segment"), "Unknown profile part")
        require(certainty in ("certain", "uncertain"), "Missing certainty")
        require(lineage != "unknown" or certainty == "uncertain", "Uncertain lineage required")
        require(extent in ("complete", "truncated"), "Missing extent")
        require(part != "inner" or extent == "complete", "An inner boundary must be enclosed")
    raw = item["geometry"]
    is_line = part == "segment"
    require(
        raw.get("type") == ("LineString" if is_line else "Polygon")
        and isinstance(raw.get("coordinates"), (list, tuple)),
        "Unexpected vector type",
    )
    rings = [raw["coordinates"]] if is_line else raw["coordinates"]
    require(rings and (len(rings) == 1 or part in ("wall", "ignore")), "Invalid ring count")
    for ring in rings:
        points = np.asarray(ring)
        require(points.ndim == 2 and points.shape[1] == 2 and points.dtype.kind in "iuf", "Expected XY")
        require(np.all((0 <= points) & (points <= SIDE)), "Coordinates outside field")
        if not is_line:
            require(len(points) >= 4 and np.array_equal(points[0], points[-1]), "Unclosed ring")
        else:
            require(len(points) >= 2, "Empty line")
    geom = shape(raw)
    require(geom.is_valid and geom.is_simple and geom.length > 0, "Invalid or intersecting vector")
    if part == "outer" and geom.intersects(shapely.box(0, 0, SIDE, SIDE).boundary):
        require(extent == "truncated", "Crop-edge silhouette must be marked truncated")
    return {
        "profile": pid,
        "lineage": lineage,
        "part": part,
        "certainty": certainty,
        "extent": extent,
        "geometry": geom,
    }


def _nonoverlap(geoms):
    for i, a in enumerate(geoms):
        for b in geoms[:i]:
            require(a.intersection(b).area == 0, "Overlapping contours")


def validate_vectors(collection, calls, support):
    """Validate local, filled silhouettes separately from visible inner and wall evidence."""
    require(
        isinstance(collection, dict)
        and collection.get("type") == "FeatureCollection"
        and isinstance(collection.get("features"), list),
        "Expected a GeoJSON FeatureCollection",
    )
    require(isinstance(calls, dict) and set(calls) == set(LINEAGES), "Missing lineage calls")
    rows = [_feature(q) for q in collection["features"]]
    ignored = shapely.union_all([r["geometry"] for r in rows if r["part"] == "ignore"])
    require(support.shape == (SIDE, SIDE) and support.dtype == bool, "Wrong support array")
    y, x = np.nonzero(support)
    scored = int((~shapely.intersects_xy(ignored, x + 0.5, y + 0.5)).sum())
    outer = [r for r in rows if r["part"] == "outer"]
    _nonoverlap([r["geometry"] for r in outer])
    for pid in {r["profile"] for r in rows if r["profile"] is not None}:
        group = [r for r in rows if r["profile"] == pid]
        shells = [r for r in group if r["part"] == "outer"]
        require(len(shells) == 1, "Each profile needs one outer polygon")
        shell = shells[0]
        require(not ignored.covers(shell["geometry"]), "Profile entirely ignored")
        for r in group:
            require(r["lineage"] == shell["lineage"], "Conflicting lineage")
            require(shell["geometry"].covers(r["geometry"]), "Vector outside parent profile")
            if r["part"] == "inner":
                require(
                    shapely.contains_properly(shell["geometry"], r["geometry"]), "Open inner boundary"
                )
            if shell["certainty"] == "uncertain":
                require(r["certainty"] == "uncertain", "Certain part with uncertain parent")
        _nonoverlap([r["geometry"] for r in group if r["part"] in ("inner", "wall")])
        for segment in (r["geometry"] for r in group if r["part"] == "segment"):
            for lumen in (r["geometry"] for r in group if r["part"] == "inner"):
                require(segment.relate_pattern(lumen, "F********"), "Segment crosses a lumen")
    for lineage in LINEAGES:
        call = calls[lineage]
        require(call in ("positive", "negative", "unknown"), "Explicit lineage call required")
        candidates = [r for r in outer if r["lineage"] in (lineage, "unknown")]
        positive = any(r["certainty"] == "certain" for r in candidates)
        require((call == "positive") == positive, "Call inconsistent with certain contours")
        require(call != "negative" or (scored and not candidates), "Unsubstantiated negative")
    return rows, scored


def _comparison_key(rows, calls):
    """Conservative agreement rule independent of object IDs, order and winding."""

    def key(r):
        return digest(
            [r["lineage"], r["part"], r["certainty"], r["extent"], r["geometry"].normalize().wkb_hex]
        )

    groups = {}
    for r in rows:
        groups.setdefault(r["profile"], []).append(key(r))
    return digest([calls, sorted(sorted(values) for values in groups.values())])


def _verified_json(path, checksum):
    content = path.read_bytes()
    require(hashlib.sha256(content).hexdigest() == checksum, "Return checksum mismatch")

    def unique_keys(items):
        values = dict(items)
        require(len(values) == len(items), "Ambiguous duplicate key in reader return")
        return values

    return json.loads(content, object_pairs_hook=unique_keys)


def _timestamp(value):
    require(isinstance(value, str), "Missing UTC signature time")
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def _reading(entry, field, support, returns, template):
    fid = field.field_id
    reviewer = safe_id(entry.reader_id)
    require(reviewer.casefold() != safe_id(entry.verified_by).casefold(), "Independent verifier needed")
    folder = returns / reviewer
    stmt = _verified_json(folder / (fid + ".json"), entry.statement_sha256)
    require(isinstance(stmt, dict) and set(stmt) == set(template), "Unexpected statement format")
    for key in ("field_id", "pitch_um", "side_px", "image_sha256", "protocol_sha256", "rules_sha256"):
        require(
            not isinstance(stmt[key], bool) and stmt[key] == template[key],
            "Wrong packet, version or scale",
        )
    require(
        stmt["signed_by"] == reviewer and stmt["manual_blinded"] is True,
        "Unverified signature or blinding",
    )
    require(stmt["role"] in ("independent", "adjudication"), "Missing reader role")
    require(
        _timestamp(stmt["signed_utc"]) <= _timestamp(entry.verified_utc) <= datetime.now(UTC),
        "Invalid signing or verification chronology",
    )
    original = _verified_json(folder / (fid + ".geojson"), entry.geojson_sha256)
    calls = stmt["calls"]
    rows, scored = validate_vectors(original, calls, support)
    negatives = sorted(k for k, call in calls.items() if call == "negative")
    confirmed = stmt["negative_confirmed"]
    require(isinstance(confirmed, list) and sorted(confirmed) == negatives, "Unsigned negative call")
    comparison = _comparison_key(rows, calls)
    for r in rows:
        r["geometry_um"] = mapping(to_section_um(r.pop("geometry"), field))
    return {
        "reader_id": reviewer,
        "role": stmt["role"],
        "calls": calls,
        "comparison": comparison,
        "signed_utc": stmt["signed_utc"],
        "verified_by": entry.verified_by,
        "verified_utc": entry.verified_utc,
        "image_sha256": stmt["image_sha256"],
        "statement_sha256": entry.statement_sha256,
        "geojson_sha256": entry.geojson_sha256,
        "support_after_ignore_um2": scored,
        "vectors": rows,
    }


def _resolve(reads, double_read):
    original = sorted((r for r in reads if r["role"] == "independent"), key=lambda r: r["reader_id"])
    adjudicators = [r for r in reads if r["role"] == "adjudication"]
    expected = 2 if double_read else 1
    require(len({r["reader_id"].casefold() for r in reads}) == len(reads), "Reader reused on field")
    require(len(original) <= expected and len(adjudicators) <= 1, "Unexpected additional reading")
    disagreement = len({r["comparison"] for r in original}) > 1
    if adjudicators:
        require(disagreement, "Adjudication requires two discrepant independent readings")
        final = adjudicators[0]
        require(
            _timestamp(final["signed_utc"]) >= max(_timestamp(r["signed_utc"]) for r in original),
            "Adjudication predates independent reads",
        )
        return "adjudicated", final["reader_id"]
    if len(original) < expected:
        return "awaiting_read", None
    if disagreement:
        return "awaiting_adjudication", None
    return ("concordant" if double_read else "single"), original[0]["reader_id"]


def validate_returns(fields, mode, returns=None):
    """Validate verified returns against the released kit and private field linkage.

    Only the coordinator's verified ledger authorizes reading submitted vectors.
    Aliases and hashes preserve attribution, but cannot establish a person's
    identity, competence or independence. Those checks require human oversight.
    """
    _check_linkage(fields)
    kit = kit_path(mode)
    returns = Path(returns) if returns is not None else KIT / "returns" / mode
    packets = readtsv(kit / "packets.tsv", dtype=str, keep_default_na=False)
    require(
        packets.field_id.is_unique and set(packets.field_id) == set(fields.field_id), "Wrong kit linkage"
    )
    index = packets.set_index("field_id")
    rules = sha(kit / "README.md")
    require((kit / "README.md").read_text() == INSTRUCTIONS, "Review instructions changed")
    ledger = returns / "provenance.tsv"
    verified = pd.DataFrame(columns=LEDGER)
    ledger_sha = None
    if ledger.exists():
        content = ledger.read_bytes()
        ledger_sha = hashlib.sha256(content).hexdigest()
        verified = readtsv(io.BytesIO(content), required=LEDGER, dtype=str, keep_default_na=False)
        require(set(verified.field_id) <= set(index.index), "Unassigned field in ledger")
        require(not verified.duplicated(["field_id", "reader_id"]).any(), "Duplicate reading")
    wanted = set(verified.field_id)
    support = {}
    if wanted:
        for f, mask, planes in _crops(fields[fields.field_id.isin(wanted)]):
            released = tifffile.imread(kit / "fields" / (f.field_id + ".ome.tif"))
            require(np.array_equal(planes, released), "Wrong image for field linkage")
            support[f.field_id] = mask
    states = {}
    for field in fields.sort_values("field_id").itertuples():
        fid = field.field_id
        row = index.loc[fid]
        files = kit / "fields"
        require(
            sha(files / (fid + ".ome.tif")) == row.image_sha256
            and sha(files / (fid + ".geojson")) == row.template_sha256
            and sha(files / (fid + ".json")) == row.statement_sha256,
            "Reader kit changed",
        )
        template = readj(files / (fid + ".json"))
        require(template == _statement(fid, row.image_sha256, rules), "Kit or protocol changed")
        entries = verified[verified.field_id == fid].itertuples()
        reads = [_reading(e, field, support[fid], returns, template) for e in entries]
        state, selected = _resolve(reads, field.double_read)
        calibration = (
            mode == "pilot"
            or getattr(field, "role", "") == "development"
            or getattr(field, "donor", "") == "BK22"
        )
        states[fid] = {
            "section": field.section,
            "use": "calibration_only" if calibration else "held_out_donor_evaluation_only",
            "state": state,
            "selected_reader": selected,
            "readings": reads,
        }
    n = sum(row["selected_reader"] is not None for row in states.values())
    return {
        "status": "reviewed" if n == len(fields) else ("partial" if len(verified) else "pending"),
        "mode": mode,
        "use": "calibration only"
        if mode == "pilot"
        else "development fields for calibration and outer fields for held-out donor evaluation",
        "packet_count": len(fields),
        "resolved_fields": n,
        "verified_reads": len(verified),
        "awaiting_adjudication": sum(r["state"] == "awaiting_adjudication" for r in states.values()),
        "ledger_sha256": ledger_sha,
        "protocol_sha256": sha(PROTOCOL),
        "packets_sha256": sha(kit / "packets.tsv"),
        "fields": states,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "The coordinator verifies identity, blinding, signatures, assignment and original files.\n"
            "Keep the original <reader_id>/<field_id>.geojson and .json in the returns folder.\n"
            "Add verified submissions only to provenance.tsv in that folder with these columns\n"
            + "\t".join(LEDGER)
            + "\n"
            "Use a separate verifier code and a UTC timestamp YYYY-MM-DDThh:mm:ssZ.\n"
            "Different contours, calls, or uncertainty require a distinct adjudicator.\n"
            "Each pair of files needs lowercase SHA-256 digests. Preserve both original reads.\n"
            "Unlisted files remain unreviewed. No reader agreement or accuracy is computed."
        ),
    )
    parser.add_argument("--mode", choices=["pilot", "full"], required=True)
    parser.add_argument("--linkage", type=Path, required=True, help="Private stage 03 linkage TSV")
    parser.add_argument("--returns", type=Path, help="Defaults to review/returns/<mode>")
    parser.add_argument(
        "--import-verified",
        action="store_true",
        help="Store verified vectors in a separate restricted layer",
    )
    args = parser.parse_args()
    from .common import label
    from .runner import validate

    receipt = validate(3, args.mode)
    require(receipt["output_hashes"].get(label(args.linkage)) == sha(args.linkage), "Unreleased linkage")
    fields = readtsv(args.linkage, dtype={"field_id": str}, keep_default_na=False)
    result = validate_returns(fields, args.mode, args.returns)
    result["linkage_sha256"] = sha(args.linkage)
    print(json.dumps({k: v for k, v in result.items() if k != "fields"}, indent=2))
    if args.import_verified and result["verified_reads"]:
        path = DER / "references" / "independent" / args.mode / (digest(result) + ".json")
        writej(path, result)
        print("Private evaluation vectors", path)


if __name__ == "__main__":
    main()
