"""Physical centroid distance and subtype checks on synthetic points."""

import numpy as np
import pandas as pd
import pytest

from discovery.atlas_position import layout, position


def test_ve_type_ambiguity_and_epi_distance():
    frame = pd.DataFrame(
        {
            "x_um": [0, 10, 20, 5, 9, 16, 12, 10],
            "y_um": [0, 0, 0, 0, 0, 0, 3, 15],
            "annotation": ["VE3_Ven", "VE4_Cap", "VE2", "T", "Mac1", "T", "LE", "Sweat gland"],
        }
    )
    q = position(frame)
    assert q["ve"].sum() == 3
    assert q["distance"].tolist()[:6] == [0, 0, 0, 5, 1, 4]
    assert q["subtype"][3:6].tolist() == [0, 4, 0]
    assert q["tied"][3] and not q["same_type"].any()
    assert q["epithelial_distance"][1] == 15
    with pytest.raises(ValueError, match="Crossed samples"):
        position(frame.assign(sample=frame.x_um))


def test_missing_kc_and_concordant_endothelial_type():
    frame = pd.DataFrame(
        {
            "x_um": [10, 14, 10, 10],
            "y_um": [0, 1, 3, 80],
            "annotation": pd.Categorical(["VE3_Ven", "VE3_Ven_APLN+", "T", None]),
        }
    )
    q = position(frame)
    assert q["same_type"].all() and np.isinf(q["epithelial_distance"]).all()
    assert q["connected"].tolist() == [True, True, True, False]
    assert q["distance"][2] == 3
    with pytest.raises(ValueError, match="Insufficient vascular"):
        position(frame.iloc[1:])


def test_chained_membership_includes_nonvascular_anchors():
    frame = pd.DataFrame(
        {
            "x_um": [0, 10, 50, 90, 130.1],
            "y_um": [0, 0, 0, 0, 0],
            "annotation": ["VE3_Ven", "VE4_Cap", None, "T", "T"],
        }
    )
    q = position(frame)
    assert q["connected"].tolist() == [True, True, True, True, False]
    assert q["distance"][3] == 80


def test_repeated_coordinates_never_pool_across_samples():
    a = pd.DataFrame(
        {
            "x_um": [0, 10, 20, 22, 25, 40],
            "y_um": [0, 0, 0, 0, 0, 0],
            "annotation": ["VE3_Ven", "VE3_Ven", None, "T", "F3: FRC-like", "KC"],
        }
    )
    b = a.copy()
    b.loc[:1, "x_um"] = [20, 21]
    b.loc[:1, "annotation"] = "VE4_Cap"
    data, audit = layout({"a": a, "b": b})
    assert data["a"]["distance"][3] == 12 and data["b"]["distance"][3] == 1
    assert data["a"]["subtype"][3] == 3 and data["b"]["subtype"][3] == 4
    assert data["a"]["frc"].sum() == data["a"]["fibroblast"].sum() == 1
    assert audit["a"]["unlabeled"] == 1 and audit["a"]["nonve_nonepithelial"] == 2
