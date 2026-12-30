"""Check same-sample re-estimation, parent verification and masked output."""

import json
import re

import numpy as np
import pytest

from arborst.common import verify
from discovery import atlas_context, context, context_local, context_selection
from refinement import records


def pair(name, i, weight, atlas=False):
    key = "overlap" if atlas else "weight"
    x = {"donor": name, "section": i}
    for side in context_local.SIDES:
        x[side] = {key: 10, "delta": 0.5}
    return x, {"donor": name, "weight": weight, "tiles": int(weight > 0)}


@pytest.mark.parametrize("atlas", [True, False])
def test_eligibility_is_sample_specific(atlas):
    pairs = [pair("A", 0, 5, atlas), pair("A", 1, 4, atlas), pair("B", 2, 0, atlas)]
    assert context_selection.select(pairs, 5) == [pairs[0][0]]
    assert context_selection.select(pairs, 1) == [pairs[0][0], pairs[1][0]]
    pairs[0][0]["remote"]["delta"] = None
    with pytest.raises(ValueError, match="Joint support exceeds original"):
        context_selection.select(pairs, 5)


def test_misaligned_donor_fails_even_when_dropped():
    a, b = pair("A", 0, 0)
    b["donor"] = "B"
    with pytest.raises(ValueError, match="Mismatched donor"):
        context_selection.select([(a, b)], 5)


def test_reproduces_parents_and_uses_paired_donor_intervals():
    payload = records.receipt(context_selection.OUT)
    verify(payload["sources"])
    assert payload["status"] == "verified" and payload["post_hoc"]
    assert not re.search(
        r"(?:BK|CE)\d+|XETG\d+|data/raw|runs/cache|atlas_sample|sign_p|holm_p|p_value",
        json.dumps(payload),
    )
    assert all(path.startswith(("results/discovery/", "discovery/")) for path in payload["sources"])
    joint = records.receipt(context_local.OUT)["checks"]
    wall = records.receipt(context.OUT)["checks"]
    extra = records.receipt(atlas_context.OUT)["checks"]
    assert set(payload["checks"]) == set(joint)
    for series, modes in payload["checks"].items():
        atlas = series == "atlas_frc"
        prior = extra if atlas else wall[series.removeprefix("wall_")]
        seed = 989230 if atlas else 583492
        assert set(modes) == {"base", "mass1"}
        for mode, q in modes.items():
            original = prior[mode]
            reference = joint[series][mode]
            assert q["original_all"]["samples"] == original["samples" if atlas else "sections"]
            for key in ("n", "delta", "interval"):
                assert q["original_all"][key] == original[key]
                assert q["joint_tile"][key] == reference[key]
            assert q["n"] == reference["n"] and q["samples"] == reference["samples"]
            assert q["samples"] == sum(v["samples"] for v in q["values"])
            paired = []
            for v, ref in zip(q["values"], reference["values"], strict=True):
                assert (v["donor"], v["samples"]) == (ref["donor"], ref["samples"])
                if v["samples"] == 0:
                    assert v["delta"] is v["remote"]["delta"] is v["adjacent"]["delta"] is None
                else:
                    paired.append(v["remote"]["delta"] - v["adjacent"]["delta"])
            assert q["n"] == len(paired)
            assert q["delta"] == pytest.approx(np.mean(paired))
            draws = np.random.default_rng(seed).choice(paired, (20000, len(paired))).mean(axis=1)
            assert q["interval"] == pytest.approx(np.quantile(draws, [0.025, 0.975]))
