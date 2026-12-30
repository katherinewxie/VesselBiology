"""Small deterministic unit tests independent of the private sample data."""

import numpy as np
import pyarrow as pa
import pytest
from scipy import ndimage as ndi

from . import MARKERS, SYMBOLS, WALL_GENES, projection
from .analysis import arms, coarse, divide, fold, gradient, rate
from .audit import classify
from .extract import position
from .local import TUMOR, common, optimize, pairs
from .measure import band_map, binned
from .shifts import translations
from .spatial import contrast, effect, sufficient


def test_equal_to_upper_boundary():
    wall = np.zeros((81, 121), bool)
    wall[0, 0] = True
    values = band_map(wall)
    assert np.array_equal(
        values[0, [0, 1, 10, 11, 25, 26, 50, 51, 100, 101]], [0, 1, 1, 2, 2, 3, 3, 4, 4, 5]
    )
    assert values[60, 80] == 4 and values[61, 80] == 5
    assert np.array_equal(values, classify(ndi.distance_transform_edt(~wall)))


def test_floor_and_support():
    support = np.array([[True, False, True], [True, True, True]])
    batch = pa.record_batch(
        {
            "x_location": [0.99, 1.99, -0.01, 2.99, 3.0, 1.0],
            "y_location": [0.0, 0.01, 0.05, 1.99, 1.0, 2.0],
        }
    )
    keep, pixels = position(batch, support)
    assert keep.tolist() == [True, False, False, True, False, False]
    assert pixels.tolist() == [0, 5]


def test_no_overflow_in_band_counts():
    # Large feature codes and the seventh, discarded category.
    raw = np.array([0, 1, 1, 2, 3, 4, 5, 6], "u1")
    g = np.array([0, 5005, 5005, 2, 1, 4, 2, 0], "u2")
    counts = binned(raw, g, 5006)
    assert counts.shape == (6, 5006) and counts[1, 5005] == 2 and counts.sum() == 7
    assert np.array_equal(arms(counts).sum(1), [4, 1])
    assert np.array_equal(coarse(counts).sum(1), [4, 1, 1, 1])
    assert binned(raw, g, 5006, raw >= 2).sum() == 4


def test_module_membership_and_exclusions():
    design = projection(SYMBOLS)
    assert design.sum(0).tolist() == [len(x) for x in MARKERS.values()]
    assert not WALL_GENES.intersection(SYMBOLS)
    with pytest.raises(ValueError):
        projection(SYMBOLS[1:])


def test_missing_reference_is_undefined():
    z = divide(np.array([0, 2, 1]), np.array([1, 0, 3]))
    assert z[0] == 0 and np.isnan(z[1]) and z[2] == pytest.approx(1 / 3)
    g = gradient("sample", "primary", np.array([[100, 500, 25], [200, 200, 0]]), ["a"])
    assert np.isnan(g.fold.iloc[0]) and g["sparse"].iloc[0]


def test_local_rates_and_sufficient_statistics():
    v = np.array(
        [
            [[4000, 20000, 40], [8000, 40000, 200]],
            [[3000, 6000, 120], [5000, 24000, 96]],
            [[10000, 12000, 100], [500, 8600, 80]],
        ]
    )
    selected, w = common(v, np.arange(3))
    assert len(selected) == 2 and w[0] == pytest.approx(16000 / 3)
    ref = gradient("test", "local", selected, ["u"], weights=w)
    estimated = effect(sufficient(selected, w).sum(0))
    assert np.allclose(estimated[:, 0], ref[["fold", "fold_area", "delta_per10k", "delta_mm2"]].iloc[0])
    pooled = effect(sufficient(v).sum(0))
    assert np.allclose(pooled[:2], np.array([fold(a) for a in rate(v.sum(0))]))
    assert not np.isclose(estimated[0, 0], pooled[0, 0])
    identity = contrast(estimated, estimated)
    assert np.allclose(identity[:, 0], [1, 1, 0, 0])


def test_maximum_matching_precedes_cost():
    cost = np.array([[0.0, 3.0], [3.0, 1.0]])
    allowed = np.array([[True, True], [True, False]])
    i, j = optimize(cost, allowed)
    assert sorted(zip(i.tolist(), j.tolist(), strict=True)) == [(0, 1), (1, 0)]


def test_pair_support_and_additional_context():
    x = np.array([0, 50, 100, 375, 400])
    y = np.zeros_like(x)
    val = np.zeros((len(x), 2, TUMOR + 1), int)
    for i, k in enumerate([0, 1, 1, 0, 1]):
        val[i, k, 0:2] = [500, 3000]
        val[i, k, TUMOR] = 30
    result = pairs(x, y, val)
    assert result[0].tolist() == [[0, 1]]
    adjusted = np.zeros((len(x), 2))
    adjusted[1, 1] = 2
    assert pairs(x, y, val, context=[adjusted])[0].tolist() == [[0, 2]]
    val[0, :, 0:2] = [500, 3000]
    with pytest.raises(ValueError):
        pairs(x, y, val)


def test_no_translation_wrap():
    shifts = translations()
    assert shifts.shape == (33, 3)
    assert np.max(np.linalg.norm(shifts[:, 1:], axis=1)) < 201
    assert np.array_equal(shifts[:, 1:].sum(0), [0, 0])


def test_overlapping_reference_panels_do_not_reassign_counts():
    from .reference import groups

    source = np.array([[200, 1000, 10, 20, 30], [300, 2000, 1, 2, 3]])
    labels = ["a", "b", "c"]
    panels = {"i": ["a", "c"], "j": ["a", "b"]}
    pooled = groups(source, labels, panels)
    assert np.array_equal(pooled[:, :5], source)
    assert pooled[:, 5:].tolist() == [[40, 30], [4, 3]]
