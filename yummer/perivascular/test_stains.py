"""Deterministic checks for the image and area follow-up."""

import numpy as np
import pandas as pd
import pytest

from arborst.common import readj, sha

from . import focus, optical, stains, tissue
from .stain_verify import picture


def test_micrometer_projection_edge_and_noise():
    rng = np.random.default_rng(43)
    im = rng.integers(0, 65536, (534, 225), dtype=np.uint16)
    q = focus.native_mean(im, (111, 47))
    y, x = np.indices(im.shape)
    ix = np.floor((x + 0.5) * 0.2125).astype(int)
    iy = np.floor((y + 0.5) * 0.2125).astype(int)
    keep = (iy < 111) & (ix < 47)
    group = 47 * iy[keep] + ix[keep]
    direct = np.bincount(group, weights=im[keep]) / np.bincount(group)
    np.testing.assert_array_equal(q.ravel(), direct.astype("f4"))
    assert focus.verify_mean(im, q, 92) == 6144
    with pytest.raises(ValueError, match="extent"):
        focus.native_mean(im, (125, 47))
    assert (focus.native_mean(np.full(im.shape, 65535, dtype=np.uint16), q.shape) == 65535).all()


def test_intervals_ties_and_image_transport():
    assert stains.bin_wall(np.array([0, 1, 2, 3, 10, 11, 15, 16, 25, 26, 50, 51])).tolist() == [
        0,
        1,
        1,
        2,
        2,
        3,
        3,
        4,
        4,
        5,
        5,
        6,
    ]
    assert stains.percent(np.array([1, 1, 5, 7])).tolist() == [25, 25, 62.5, 87.5]
    u = np.arange(144 * 144, dtype=np.int32).reshape(144, 144).astype("u1")
    np.testing.assert_array_equal(u, picture(stains.encode(u)))
    with pytest.raises(ValueError, match="Unexpected preview"):
        picture(stains.encode(u[1:]))


def test_density_arithmetic_and_weighting():
    a = {
        "population": np.array([4000.0, 4000.0, 4000.0]),
        "fraction": np.array([30.0, 30.0, 30.0]),
        "dividing": np.array([1200.0, 1200.0, 1200.0]),
    }
    b = {
        "population": np.array([2000.0, 3000.0, 4000.0]),
        "fraction": np.array([60.0, 30.0, 50.0]),
        "dividing": np.array([1200.0, 900.0, 2000.0]),
    }
    z = tissue.decompose([a, b])
    np.testing.assert_allclose(z["packing"], [-900, -300, 0])
    np.testing.assert_allclose(z["positivity"], [900, 0, 800])
    assert z["net"].tolist() == [0, -300, 800]
    d = tissue.D
    s = pd.DataFrame({"area": [10000, 20000, 40000], "tumor": [30, 20, 80], d: [5, 5, 20]})
    r = pd.DataFrame({"area": [10000, 0, 20000], "tumor": [40, 0, 20], d: [15, 0, 10]})
    t = tissue.shared(s, r, "dividing")
    assert t["s_mass"] == 50000 and t["r_mass"] == 30000 and t["n"] == 2
    assert t["s"] == 500 and t["r"] == pytest.approx(np.average([1500, 500], weights=[5000, 40000 / 3]))
    assert tissue.shared(s, r * 0, "dividing") is None


def test_optical_pairing_excludes_mismatched_structure():
    sub = pd.DataFrame(
        {
            "anchor_x_um": [0, 50, 40, 10, 200, 295],
            "anchor_y_um": 0,
            "n_cells": [2, 4, 3, 2, 2, 4],
            "area_um2": [60, 80, 180, 65, 75, 69],
            "mural": [1, 0, 0, 0, 0, 1],
        }
    )
    for c in ["dapi", "ribosomal"]:
        sub[c + "_inner"] = 40
        sub[c + "_outer"] = 55
    sub.loc[3, "dapi_inner"] = 61
    i, j, _ = optical.admissible(sub, "mural", "geometry")
    assert list(zip(i, j, strict=True)) == [(0, 3), (5, 1)]
    i, j, _ = optical.admissible(sub, "mural", "stains")
    assert list(zip(i, j, strict=True)) == [(0, 4), (5, 1)]
    # When both candidates qualify, a better area match can outweigh extra distance.
    sub.loc[3, "area_um2"] = 90
    i, j, _ = optical.admissible(sub, "mural", "geometry")
    assert list(zip(i, j, strict=True)) == [(0, 4), (5, 1)]


def test_mixed_channel_registration_and_support():
    record = stains.RESULTS / "stain_verification.json"
    if not record.is_file():
        pytest.skip("Requires private optical release")
    r = readj(record)
    assert r["study"] == focus.P["study"] and len(r["jobs"]) == 12
    for name, value in r["files"].items():
        assert sha(name) == value
    assert sum(z["native_checks"] for z in r["checks"].values()) == 49152
    assert sum(z["profiles"] for z in r["checks"].values()) == 606
    assert sum(z["calls"] for z in r["checks"].values()) == 35660
