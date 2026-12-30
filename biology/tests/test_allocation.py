"""Technical stress-test checks using only small generated examples."""

import base64
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import shapely

from biology import allocation as trial
from biology import allocation_tile as display
from biology import geometry as geo


def fixture():
    p = pd.DataFrame(
        {
            "profile_id": ["right", "left"],
            "geometry": [shapely.box(136, 93, 152, 127), shapely.box(83, 93, 100, 127)],
        }
    )
    c = pd.DataFrame(
        {
            "cell_id": ["red", "green", "blue", "yellow", "indigo"],
            "x_um": [118.0, 98.0, 165.5, 100.6, 94.0],
            "y_um": [110.0, 85.0, 100.2, 94.0, 95.0],
        }
    )
    return p, c, np.ones((226, 236), bool)


def test_direct_projection_checks_segment_interior_and_ties():
    p, _, mask = fixture()
    part = geo.Partition(p, mask, section="S")
    xy = np.array([[5, 65], [118, 110], [140, 99], [-100, 70], [103, 132]])
    proof = trial.independent(part, xy)
    assert proof["checked"] == proof["agreed"] == 3
    assert proof["near_ties"] == 1 and proof["max_error_um"] < 1e-12
    assert part.table.iloc[part.query(xy).owner[1]].profile_id == "left"


def test_physical_sensitivity_geometry_and_attrition():
    p, c, mask = fixture()
    base = geo.allocate(p, c, mask, section="S")
    moved = trial.perturb(p, "registration_shift")
    assert moved.geometry.iloc[0].bounds == (138, 93, 154, 127)
    assert p.geometry.iloc[0].bounds == (136, 93, 152, 127)
    dilated = trial.perturb(p, "dilation1")
    assert dilated.geometry.iloc[0].bounds == (135, 92, 153, 128)
    altered = geo.allocate(dilated, c, mask, section="S")
    change = trial.compare(base.cells, altered.cells)
    assert change["lost_cells"] == 1
    assert change["added_cells"] == 0
    assert change["near_either"] == change["common_cells"] == 3
    narrow = p.copy()
    narrow.at[0, "geometry"] = shapely.box(136, 93, 137, 127)
    eroded = trial.perturb(narrow, "erosion1")
    assert eroded.vanished.tolist() == eroded.truncated.tolist() == [True, False]
    assert eroded.geometry.iloc[0].equals(narrow.geometry.iloc[0])
    assert eroded.geometry.iloc[1].bounds == (84, 94, 99, 126)
    with pytest.raises(ValueError):
        trial.perturb(p, "unplanned")


def test_portable_tile_tracks_true_exterior_geometry():
    p, c, mask = fixture()
    part = geo.Partition(p, mask, section="S")
    _, x, y = display.windows(part)[0]
    tile = display.tile(part, c, x, y)
    assert len(tile["walls"]) == 2
    assert [row["complete"] for row in tile["walls"]] == [True, True]
    assert len(tile["cells"]) == tile["primary_cells"] == 4
    assert all(set(q) == {"x", "y", "d", "id", "wx", "wy"} for q in tile["cells"])
    for q in tile["cells"]:
        point = shapely.Point(q["x"], q["y"])
        assert np.hypot(q["x"] - q["wx"], q["y"] - q["wy"]) == pytest.approx(q["d"])
        line = shapely.LineString(tile["walls"][q["id"] - 1]["paths"][0])
        assert point.distance(line) == pytest.approx(q["d"])
    owner, shell, excluded = [
        np.frombuffer(base64.b64decode(tile[k]), np.uint8) for k in ("owner", "shell", "excluded")
    ]
    assert len(owner) == display.SIDE**2
    assert np.count_nonzero(owner) == tile["assigned_pixels"]
    assert np.count_nonzero(excluded) == 34 * 33
    assert np.count_nonzero((shell == 1) | (shell == 2)) == tile["primary_pixels"]
    assert np.array_equal(shell == 0, owner == 0)
    assert np.array_equal(owner == 0, excluded != 0)
    assert not display.windows(geo.Partition(p.iloc[:1], mask, section="S"))


def test_aggregate_exclusivity_guards():
    p, c, mask = fixture()
    result = geo.allocate(p, c, mask, section="S", return_partition=True)
    sensitivity = {
        label: {**result.audit, **trial.compare(result.cells, result.cells)} for label in trial.VARIANTS
    }
    shell = result.shells.groupby("shell")[["area_um2", "n_cells"]].sum().to_dict("index")
    log = {
        "shells": shell,
        "totals": result.audit,
        "accuracy": trial.accuracy(result, 7),
        "sensitivity": sensitivity,
    }
    combined = display.pool([log, log])
    assert combined["accuracy"]["cells"]["checked"] == 8
    assert combined["totals"]["primary_cells"] == 8
    assert combined["totals"]["grid_pixels"] == 2 * mask.size
    bad = deepcopy(log)
    bad["totals"]["assigned_cells"] += 1
    with pytest.raises(ValueError, match="Overlapping"):
        display.pool([bad])
    bad = deepcopy(log)
    bad["sensitivity"]["erosion1"]["common_cells"] = 0
    with pytest.raises(ValueError, match="perturbation"):
        display.pool([bad])
    bad = deepcopy(log)
    bad["accuracy"]["cells"]["max_error_um"] = 1.0
    with pytest.raises(ValueError, match="nearest"):
        display.pool([bad])
