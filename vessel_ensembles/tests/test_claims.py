import numpy as np
import pandas as pd
from scipy import sparse

from vessel_ensembles.av import ratio
from vessel_ensembles.claims import PROGRAM, one_sided, score
from vessel_ensembles.load import PEOPLE, genes


def test_one_sided_exact():
    assert one_sided([1.0] * 7) == 1 / 128
    assert one_sided([-1.0] * 5) == 1
    assert one_sided([1.0, 1.0, np.nan, 1.0]) == 1 / 8


def test_program_is_on_the_panel_without_cdh23():
    g = genes()
    assert len(PROGRAM) == 13 and "CDH23" not in PROGRAM and all(q in g for q in [*PROGRAM, "CDH23"])


def test_seven_people():
    assert len(PEOPLE) == 9 and len(set(PEOPLE.values())) == 7


def planted(effect, seed=0, cells=20000, strata=12):
    """Counts with stratum-specific rates. Muscular cells are rare and gather in some strata, as in tissue."""
    r = np.random.default_rng(seed)
    s = r.integers(0, strata, cells)
    side = np.where(r.random(cells) < np.linspace(.02, .4, strata)[s], 1, -1)
    n = r.integers(50, 600, cells).astype(float)
    p = 1e-3 * np.exp(r.normal(0, 1, (strata, 30)))[s] * np.exp(effect * (side > 0))[:, None]
    U, I = ratio(sparse.csr_matrix(r.poisson(p * n[:, None]).astype(np.float32)), n, side, s)
    return score(U, I, np.arange(30))


def test_strata_remove_confounding_and_effect_is_found():
    assert abs(planted(0)) < .05
    assert .3 < planted(.5) < .6
