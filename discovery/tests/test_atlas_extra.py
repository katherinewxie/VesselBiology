"""Synthetic and sealed-result checks for the descriptive post hoc questions."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from arborst.common import verify
from discovery import atlas, atlas_extra, atlas_position, atlas_stats
from refinement import records


def sample(xy, annotations):
    frame = pd.DataFrame(xy, columns=["x_um", "y_um"])
    frame["annotation"] = annotations
    return atlas_position.layout({"test": frame})[0]["test"]


def test_denominators_and_boundaries():
    d = sample(
        [(0, 0), (0, -150), (20, 0), (25, 0), (50, 0), (85, 0), (60, 0), (45, 0), (0, 500)],
        ["VE3_Ven", "VE2", "T", "Mast cell", "Mac1", "Mac2", "T", "T", "KC"],
    )
    q = atlas_extra.radial(d)
    assert q["radial_mac_immune"]["left"] == 0
    assert q["radial_mac_immune"]["right"] == pytest.approx(2 / 3)
    assert q["radial_t_tmac"]["left"] == 1
    assert q["radial_t_tmac"]["right"] == pytest.approx(1 / 3)
    assert q["radial_t_tmac"]["eligible"] == 4


def test_nearest_anchor_identity_and_distinct_event_definitions():
    # A target 2 µm away belongs to a different VE centroid. Exactly 30 µm
    # on the same side of the boundary counts, but a tied centroid does not.
    d = sample(
        [(0, 0), (40, 0), (19, 0), (21, 0), (19, 30), (20, 0), (0, 100)],
        ["VE3_Ven", "VE4_Cap", "F3: FRC-like", "T", "T", "F2: Universal", "KC"],
    )
    f, _, nearest, local, audit = atlas_extra.neighbors(d)
    assert f.tolist() == [2]
    assert nearest.tolist() == [30.0] and local.tolist() == [2.0]
    assert audit["shared_event"] == audit["any_event"] == 1
    d["t_cell"][4] = False
    _, _, nearest, local, audit = atlas_extra.neighbors(d)
    assert np.isinf(nearest[0]) and local[0] == 2
    assert audit["shared_event"] == 0 and audit["any_event"] == 1


def test_strata_and_lack_of_support_are_explicit():
    d = sample(
        [(0, 0), (80, 0), (5, 0), (27, 0), (70, 0), (0, 100), (38, 0)],
        ["VE3_Ven", "VE4_Cap", "F3: FRC-like", "F2: Universal", "F1: Superficial", "KC", "T"],
    )
    c, _ = atlas_extra.stromal(d)
    # No common radial band *and* owner, but each looser rule has overlap.
    assert c["same_band", "shared"]["delta"] is None
    assert c["same_only", "shared"]["delta"] == -1
    assert c["local_band", "shared"]["delta"] == 0
    d["t_cell"][:] = False
    c, audit = atlas_extra.stromal(d)
    assert audit["eligible_t"] == 0
    assert c["same_only", "shared"]["delta"] == 0


def test_missing_epithelial_anchors_and_boundary_screen():
    d = sample(
        [(0, 0), (110, 0), (45, 0), (46, 0), (20, 0), (20, 20), (15, 40)],
        ["VE3_Ven", "VE4_Cap", "F3: FRC-like", "T", "Mac1", "T", "KC"],
    )
    # Exactly 45 µm counts for the fibroblast, 46 µm excludes the closer T.
    _, _, _, _, audit = atlas_extra.neighbors(d)
    assert audit["eligible_fibroblasts"] == 1 and audit["eligible_t"] == 1
    d["epithelial_distance"][:] = np.inf
    _, _, _, _, audit = atlas_extra.neighbors(d)
    assert not audit["eligible_fibroblasts"] and not audit["eligible_t"]


def test_slide_and_sample_omissions_repool_donors():
    def row(i, donor, slide, positive):
        a = np.array([True, True, False, False])
        result = atlas_stats.match(a, ~a, a if positive else ~a, np.zeros((4, 1)))
        result.update(sample=i, donor=donor, group="new_ad", run=1, slide=slide, shared=False)
        return result

    data = [row(1, "A", "L", True), row(2, "A", "R", False), row(3, "B", "L", False)]
    summary = atlas_extra.describe(data, 1)
    assert summary["delta"] == -0.5 and summary["n"] == 2
    assert summary["leave_slide"] == summary["leave_sample"] == [-1.0, 0.0]
    assert summary["leave_run"] is None
    assert summary["leave_donor"] == [-1.0, 0.0]
    assert atlas_extra.describe(data, 5)["delta"] is None


def test_counts_uniform_strata_without_removing_them():
    exposure = np.array([True, False, True, False, True, True])
    response = np.array([True, True, False, True, False, True])
    strata = np.array([1, 1, 2, 2, 3, 3])[:, None]
    q = atlas_stats.match(exposure, ~exposure, response, strata)
    paired, audit = atlas_extra.support(exposure, response, strata, q)
    assert paired.tolist() == [True, True, True, True, False, False]
    assert audit["varying_strata"] == 1
    assert audit["varying_weight"] == 0.5 and audit["total_weight"] == 1
    assert q["delta"] == -0.5


def test_no_inference_or_raw_identifiers_and_anchored_to_prior_study():
    original = records.receipt(atlas.OUT)
    extra = records.receipt(atlas_extra.OUT)
    verify(extra["sources"])
    assert extra["status"] == "verified" and extra["post_hoc"] and not extra["new_inference"]
    assert extra["parent_plan_sha256"] == original["plan_sha256"]
    assert extra["audit"]["cells"] == original["labels"]["new"]["cells"]
    assert extra["audit"]["samples_with_mac"] == extra["audit"]["samples"] == 22
    assert extra["audit"]["shared_event"] <= extra["audit"]["any_event"]
    assert extra["audit"]["direct_neighbor_replays"] == extra["audit"]["eligible_fibroblasts"]
    strict = extra["checks"]["same_band"]
    restricted = strict["sensitivity"]["same_only_restricted"]
    for k in ("matched_left", "matched_right", "n", "samples"):
        assert strict["primary"][k] == restricted[k]
    for key in atlas_extra.STROMA:
        stroma = extra["checks"][key]["primary"]
        assert 0 <= stroma["varying_strata"] <= stroma["matched_strata"]
        assert 0 <= stroma["varying_weight"] <= stroma["total_weight"]
    assert not re.search(
        r"(?:BK|CE)\d+|XETG\d+|data/raw|atlas_sample|barcode|sign_p|holm_p|p_value", json.dumps(extra)
    )
    for record in extra["checks"].values():
        x = record["primary"]
        assert x["n"] == len(x["values"]) == len({v["donor"] for v in x["values"]})
        assert all(v["group"] != "seen_ad" for v in x["values"])
        assert x["positive"] + x["negative"] + x["ties"] == x["n"] <= 9
        assert x["matched_left"] + x["matched_right"] <= x["eligible"] <= x["eligible_in_scope"]
        assert x["delta"] == pytest.approx(x["left"] - x["right"])
