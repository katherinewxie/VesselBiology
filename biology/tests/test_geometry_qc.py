"""Subpixel area checks with analytic rectangles and a known equidistance line."""

import numpy as np
import pandas as pd
import pytest
import shapely

from biology.geometry import Partition
from biology.geometry_qc import quadrature


def geometry(*polys):
    p = pd.DataFrame({"geometry": polys, "profile_id": np.arange(len(polys))})
    return Partition(p, np.ones((9, 9), dtype=bool), section="test")


def test_known_partial_pixel_area():
    part = geometry(shapely.box(2.25, 2.25, 5.5, 5.25))
    table = quadrature(part, 0, 0, side=9, factors=(4, 8))
    assert table["base"]["assigned_um2"] == table["base"]["primary_um2"] == 81 - 12
    for row in table["comparison"]:
        assert row["primary_um2"] == row["assigned_um2"] == 81 - 3.25 * 3
        assert row["primary_delta_um2"] == 2.25
        assert row["profile_primary_l1_um2"] == 2.25
        assert row["owner_changed_um2"] == row["shell_changed_um2"] == 0
        assert row["assigned_disagreement_um2"] >= 2.25


def test_known_owner_boundary_at_pixel_centres():
    part = geometry(shapely.box(1, 2, 3, 6), shapely.box(6, 2, 8, 6))
    table = quadrature(part, 0, 0, side=9)
    assert table["base"]["primary_um2"] == 65
    for row in table["comparison"]:
        assert row["primary_um2"] == row["common_primary_um2"] == 65
        assert row["primary_disagreement_um2"] == row["primary_delta_um2"] == 0
        assert row["primary_owner_changed_um2"] == row["owner_changed_um2"] == 4.5
        assert row["profile_primary_l1_um2"] == 9
    with pytest.raises(ValueError, match="window"):
        quadrature(part, 1, 0, side=9)
    with pytest.raises(ValueError, match="factor"):
        quadrature(part, 1, 0, side=8, factors=(1,))
