"""Tests covering diagonal components, interior holes and native source axes."""

import json

import numpy as np
import pandas as pd
import pytest
import shapely

from arborst.xenium import Grid

from .core import OUT, SAMPLES
from .outline import check_features, polygons, trace, validate


def test_diagonal_contacts_and_holes():
    pixels = np.array([[1, 1, 1, 0, 0], [1, 0, 1, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 1, 1]], dtype=bool)
    traced = trace(pixels, 12, 300)
    assert traced.area == 10 and traced.is_valid and traced.geom_type == "MultiPolygon"
    assert not shapely.contains_xy(traced, 13.5, 301.5)
    validate(traced, pixels, 12, 300, (16.5, 303.5))
    with pytest.raises(ValueError, match="Anchor"):
        validate(traced, pixels, 12, 300, (13.5, 301.5))


def test_offset_source_grid_and_thin_shapes():
    ids = np.array([[0, 1, 0, 2], [1, 1, 0, 2], [1, 0, 0, 2]])
    g = Grid(ids.shape, 1, 60, 90)
    t = pd.DataFrame(
        {
            "local_id": [1, 2],
            "anchor_x_um": [61.5, 63.5],
            "anchor_y_um": [91.5, 91.5],
            "area_um2": [4, 3],
        }
    )
    left, right = list(polygons(t, ids, g))
    assert left.bounds == (60, 90, 62, 93) and right.bounds == (63, 90, 64, 93)


@pytest.mark.parametrize("name", SAMPLES)
def test_exact_export_on_observed_masks(name):
    folder = OUT / name
    if not (folder / "base/maps.npz").exists():
        pytest.skip("Needs the private study")
    with np.load(folder / "base/maps.npz") as data:
        ids = data["ids"]
    grid = Grid(**json.loads((folder / "base/receipt.json").read_text())["grid"])
    table = pd.read_parquet(folder / "base/profiles.parquet")
    features = [
        {
            "geometry": shapely.geometry.mapping(geom),
            "properties": {
                "profile_id": t.profile_id,
                "area_um2": t.area_um2,
                "anchor_x_um": t.anchor_x_um,
                "anchor_y_um": t.anchor_y_um,
                "direct_um2": round(t.area_um2 * t.confidence),
                "added_um2": t.area_um2 - round(t.area_um2 * t.confidence),
            },
        }
        for t, geom in zip(table.itertuples(), polygons(table, ids, grid), strict=True)
    ]
    check_features(json.loads(json.dumps(features)), ids, grid)
    assert sum(f["properties"]["area_um2"] for f in features) == np.count_nonzero(ids)
