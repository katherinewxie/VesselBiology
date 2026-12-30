"""Explicit, empty Stage II schema for the current unqualified release.

The typed file documents the interface. It must never be interpreted as evidence
of zero vessels, zero cells, or zero effect, and never replaces a populated file.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from arborst.common import require, sha, writej


def schema():
    fields = []

    def add(name, kind, meaning, nullable=True):
        fields.append(pa.field(name, kind, nullable=nullable, metadata={"definition": meaning}))

    for name, text in [
        ("source", "Study accession and immutable release version"),
        ("donor", "Pseudonymous subject used for inference"),
        ("biopsy", "Nested specimen key"),
        ("section", "Physical section identifier"),
        ("profile_id", "Visible cross-section key within section"),
        ("fold", "Donor-excluded fitting and selection fold"),
        ("method", "Frozen qualified model and threshold rule"),
        ("map_sha256", "Fingerprint of source map"),
        ("condition", "Verified condition in the planned contrast"),
        ("qc", "Eligibility and exclusion record"),
    ]:
        add(name, pa.string(), text, False)
    add("support_component", pa.int64(), "Connected dermal region", False)
    add("outer_wkb", pa.binary(), "2D wall exterior in section micrometres", False)
    add("truncated", pa.bool_(), "Truncation in the released prediction", False)
    add("clipped", pa.bool_(), "Contour lacks complete tissue support", False)
    add("intersecting", pa.bool_(), "Intersects another profile", False)
    add("unusable_area", pa.bool_(), "No assigned area in the primary band", False)
    add("n_cells", pa.int64(), "All assigned centroids in the primary band")
    for name, text in [
        ("length_um", "Eligible external wall length in micrometres"),
        ("area_um2", "Assigned viable extravascular area at 40 micrometres"),
        ("x_um", "Profile centre x"),
        ("y_um", "Profile centre y"),
        ("depth_um", "Epithelial depth"),
        ("appendage_um", "Nearest appendage distance"),
        ("caliber_um", "Validated caliber where supported"),
        ("background_area_mm2", "Matched 80 to 150 micrometre ring area"),
        ("background_t_mm2", "T cells per square millimetre of matched ring"),
        ("inflammation", "Immune cells per square millimetre of matched ring"),
        (
            "ccl19_fraction",
            "Positive fibroblasts divided by total, absent with no fibroblasts or unverified assay",
        ),
    ]:
        add(name, pa.float64(), text)
    add("subtype", pa.string(), "Independent endothelial subtype where resolved")
    for name in ["n_t", "n_immune", "n_dendritic", "n_fibroblast", "n_ccl19"]:
        add(
            name,
            pa.int64(),
            "Unique 0 to 40 micrometre count, null when unassessable"
            + (" (CCL19-positive fibroblasts)" if name == "n_ccl19" else ""),
        )
    for lo, hi in [(0, 20), (20, 40), (40, 80), (80, 150)]:
        add(f"area_{lo}_{hi}_um2", pa.float64(), f"Assigned viable square micrometres in ({lo}, {hi}]")
        for name in ("n_t", "n_immune"):
            add(f"{name}_{lo}_{hi}", pa.int64(), f"Unique count in ({lo}, {hi}] micrometres")
    return pa.schema(
        fields,
        metadata={
            "scope": "schema_only",
            "measurement_status": "unqualified",
            "patient_inference": "false",
        },
    )


def publish(folder):
    """Publish field definitions separately from the private, zero-row file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stub = folder / "profiles.parquet"
    model = schema()
    if not stub.exists():
        with tempfile.TemporaryDirectory(dir=folder) as d:
            tmp = Path(d) / stub.name
            pq.write_table(model.empty_table(), tmp)
            stub.hardlink_to(tmp)
    table = pq.ParquetFile(stub)
    require(
        table.metadata.num_rows == 0 and table.schema_arrow.equals(model, check_metadata=True),
        "Never replace, mix or publish measurements as a schema",
    )
    public = folder / "profile_schema.json"
    writej(
        public,
        {
            "status": "schema_only",
            "measurements_available": False,
            "rows": 0,
            "reason": "No independently qualified profiles. The row count is not a biological observation.",
            "private_empty_file_sha256": sha(stub),
            "key": ["section", "profile_id"],
            "fields": [
                {
                    "name": f.name,
                    "dtype": str(f.type),
                    "nullable": f.nullable,
                    "meaning": f.metadata[b"definition"].decode(),
                }
                for f in model
            ],
        },
    )
    return public
