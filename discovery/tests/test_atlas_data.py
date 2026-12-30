"""Unit checks for the ancillary centroid study. No release cache is needed."""

import pandas as pd
import pytest

from discovery.atlas_data import extras, join_annotation


def test_composite_identifiers_not_barcode_only():
    # Same barcode at a second position must not provide a competing annotation.
    a = pd.DataFrame(
        {"cell_id": ["a", "a"], "x_um": [15, 25], "y_um": [17, 17], "annotation": ["T", "KC"]}
    )
    raw = pd.DataFrame({"cell_id": ["a"], "x_centroid": [15.0001], "y_centroid": [17]})
    assert join_annotation(raw, a).annotation.tolist() == ["T"]
    with pytest.raises(ValueError, match="tolerance"):
        join_annotation(raw.assign(x_centroid=15.001), a)
    with pytest.raises(pd.errors.MergeError):
        join_annotation(raw, a.assign(x_um=15))


def test_subpixel_guard_even_if_rounding_matches():
    a = pd.DataFrame({"cell_id": ["a"], "x_um": [15.0004], "y_um": [16.0004], "annotation": ["T"]})
    raw = pd.DataFrame({"cell_id": ["a"], "x_centroid": [14.9996], "y_centroid": [15.9996]})
    with pytest.raises(ValueError, match="tolerance"):
        join_annotation(raw, a)


def test_extra_disjoint_groups_no_week_eight_or_relapse():
    ps = {"condition": "PSO_Non-lesional", "time": "nonlesional_unspecified"}
    ad = {"condition": "AD_Non-lesional_remission", "time": "remission", "therapy": "D"}
    meta = {"drug": "psoriasis", "site_status": "Non-lesional"}
    assert extras(ps, meta) == "new_psoriasis"
    assert extras(ps, {**meta, "site_status": "Week 8 Psoriasis"}) is None
    assert extras(ad, meta) is None
    assert extras(ad, {**meta, "drug": "D"}) == "new_remission"
    assert extras({**ad, "time": "relapse"}, {**meta, "drug": "D"}) is None
