"""No outcome reader can be opened by a pending result."""

import copy

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from arborst.common import readj
from biology import gate, lock, profile_schema
from refinement.records import receipt


@pytest.fixture()
def inputs():
    decision = readj(gate.RES / "decision.json")
    return [
        lock.check(),
        decision,
        receipt(gate.OUT / "coverage.json"),
        copy.deepcopy(decision["reader"]),
    ]


def test_unavailable_is_neither_zero_nor_tested(inputs):
    directions, multi = gate.adjudicate(*inputs)
    assert set(multi["holm"]) == {"excess_h20", "week12_minus_lesion"}
    assert len(directions["direction2"]["required_endpoints"]) == 3
    assert len(directions["direction1"]["required_endpoints"]) == 2
    for out in directions.values():
        assert (
            out["effect"]
            is out["interval"]
            is out["primary"]["p_raw"]
            is out["primary"]["adjusted"]
            is None
        )
        assert not out["primary"]["tested"] and not out["patient_inference"]
    for family in multi["benjamini_hochberg"].values():
        assert all((not r["tested"]) and r["p_raw"] is None for r in family.values())


@pytest.mark.parametrize(
    "mutation", ["permission", "reference", "covered", "reader", "therapy", "paired", "misassignment"]
)
def test_changes_in_evidence_require_fresh_decision(inputs, mutation):
    _, d, c, r = inputs
    if mutation == "permission":
        d["stage_ii_allowed"] = True
    if mutation == "reference":
        d["reference_type"] = "independent_reader"
    if mutation == "covered":
        c["direction1"]["baseline_lesion_donors"] = 99
    if mutation == "reader":
        r["verified_reads"] = 1
    if mutation == "therapy":
        c["direction2"]["outer_lesion_week12_dupilumab_ids"] = ["BK27"]
    if mutation == "paired":
        c["direction2"]["primary_requires_nonlesion"] = True
    if mutation == "misassignment":
        d["endpoints"]["perimeter_decomposition"]["status"] = "pass"
    with pytest.raises(ValueError):
        gate.adjudicate(*inputs)


def test_schema_is_explicit_empty_and_repeatable(tmp_path):
    doc = profile_schema.publish(tmp_path)
    schema = readj(doc)
    assert schema["status"] == "schema_only" and not schema["measurements_available"]
    assert readj(profile_schema.publish(tmp_path)) == schema
    table = pq.read_table(tmp_path / "profiles.parquet")
    assert table.num_rows == 0 and table.schema.metadata[b"scope"] == b"schema_only"
    assert table.schema.field("ccl19_fraction").nullable
    assert table.schema.field("support_component").type == pa.int64()
    assert {"truncated", "clipped", "intersecting", "outer_wkb", "unusable_area"} <= set(
        table.column_names
    )
    assert {"n_t", "n_fibroblast", "n_ccl19", "area_um2", "length_um", "fold", "n_t_80_150"} <= set(
        table.column_names
    )


def test_never_replace_real_data(tmp_path):
    existing = tmp_path / "profiles.parquet"
    pq.write_table(pa.table({"id": [1]}), existing)
    with pytest.raises(ValueError, match="Never replace"):
        profile_schema.publish(tmp_path)
    assert pq.read_table(existing).num_rows == 1 and not (tmp_path / "profile_schema.json").exists()
