"""Known answers for the vessel measurements."""
import cv2
import numpy as np
import pandas as pd
import pytest

from vessel_biology import measure as M
from vessel_biology import donor_stats as S


def disc(r_um=20, at=(100, 100), size=400):
    m = np.zeros((size, size), np.uint8)
    cv2.circle(m, (int(at[0] / M.UM), int(at[1] / M.UM)), int(r_um / M.UM), 1, -1)
    return m.astype(np.int32)


def test_contour_length_and_width():
    inst = disc()
    lum = np.zeros(inst.shape, bool)
    xy = np.array([[100, 100], [130, 100], [100, 60], [190, 190]], float)
    c, v, a = M.geometry(inst, lum, xy, np.ones(4, bool))
    assert abs(v.contour[0] / (2 * np.pi * 20) - 1) < .04 and abs(v.width[0] - 40) < 2
    assert c.loc[0, "inside"] and c.loc[0, "dist"] < -18
    assert abs(c.loc[1, "dist"] - 10) < 1 and abs(c.loc[2, "dist"] - 20) < 1 and 3 not in c.index
    assert v.arcs[0] == len(a) == 5 and abs(a.um.sum() - v.contour[0]) < 2


def test_opposite_cells_sit_on_different_arcs_and_near_ones_share():
    inst = disc()
    xy = np.array([[128, 100], [127, 103], [72, 100]], float)
    c, *_ = M.geometry(inst, np.zeros(inst.shape, bool), xy, np.ones(3, bool))
    assert c.arc[0] != c.arc[2] and abs(c.arc[0] - c.arc[1]) in (0, 1, 4)


def arcs(rng, link, vessels=600, n=8):
    """Macrophages at random on 8 arcs. T cells at random, or drawn to macrophage arcs by the factor `link`."""
    out = []
    for v in range(vessels):
        m = rng.poisson(.4, n)
        t = rng.poisson(.4 * np.where(m > 0, link, 1) * rng.choice([.2, 1, 4]))  # vessels differ greatly in T cells
        out.append(pd.DataFrame(dict(unit=v, arc=np.arange(n), um=25., partner=m, T=t, other=rng.poisson(2, n))))
    return pd.concat(out)


def test_co_position_statistic():
    rng = np.random.default_rng(1)
    null, real = S.co_position(arcs(rng, 1)), S.co_position(arcs(rng, 3))
    assert abs(null["log2_length"]) < .15 and abs(null["log2_cells"]) < .15   # vessels rich in both do not create a signal
    assert abs(real["log2_contrast"] - np.log2(3)) < .3
    assert real["log2_length"] > .5


def test_sign_flip():
    assert S.sign_flip([1, 2, 3, 1, 2, 3, 1, 2]) == 2 / 256
    assert S.sign_flip([1, -1]) == 1


def test_width_slope_recovers_a_known_effect():
    from vessel_biology.analyze import rate_slope
    rng = np.random.default_rng(3)
    lw, s, L = rng.uniform(2, 6, 4000), rng.integers(0, 12, 4000), rng.uniform(50, 300, 4000)
    y = rng.poisson(L * .005 * np.exp(rng.normal(0, 1, 12)[s]) * 2 ** (.5 * lw - 1))
    assert abs(rate_slope(pd.DataFrame(dict(lw=lw, stratum=s, contour=L, T=y))) - .5) < .06


def test_logit_slope_recovers_a_known_effect():
    from vessel_biology.analyze import logit_slope
    rng = np.random.default_rng(4)
    x, s, n = rng.uniform(0, 6, 20000), rng.integers(0, 10, 20000), rng.integers(0, 4, 20000)
    k = rng.binomial(n, 1 / (1 + np.exp(-(rng.normal(0, 1, 10)[s] + .2 * x))))
    assert abs(logit_slope(x, k.astype(float), n.astype(float), s)[0] - .2) < .03


def test_moved_outlines_keep_shape_and_stay_clear():
    pytest.importorskip("yaml")
    from scipy.ndimage import distance_transform_edt
    from vessel_biology import controls as K
    inst = np.zeros((1200, 1200), np.int32)
    cv2.ellipse(inst, (300, 300), (60, 25), 0, 0, 360, 1, -1)
    cv2.ellipse(inst, (300, 900), (40, 30), 0, 0, 360, 2, -1)
    spots = np.random.default_rng(0).uniform(20, 580, (4000, 2))
    out, placed = K.move(inst, np.array([1, 2]), spots, np.random.default_rng(1))
    assert sorted(placed) == [1, 2]
    for i in (1, 2):
        assert (out == i).sum() == (inst == i).sum()
        assert distance_transform_edt((inst == 0) & ((out == 0) | (out == i)))[out == i].min() * K.UM >= K.CLEAR - 2 * K.COARSE * K.UM
    assert K.move(inst, np.array([1]), np.zeros((0, 2)), np.random.default_rng(1))[1] == []


def test_centers_join_close_cells_only():
    pytest.importorskip("yaml")
    from vessel_biology import controls as K
    inst = K.centers((400, 400), np.array([[50, 50], [65, 50], [120, 120]], float))
    assert inst.max() == 2 and inst[100, 100] == inst[100, 130] != inst[240, 240] > 0


def test_zone_gradient_recovers_a_known_slope():
    pytest.importorskip("yaml")
    from scipy import sparse
    from vessel_biology.zones import gradient
    rng = np.random.default_rng(3)
    d, s, n = rng.uniform(0, 60, 20000), rng.integers(0, 5, 20000), rng.integers(50, 300, 20000).astype(float)
    level = np.exp(rng.normal(size=5))[s]  # strata differ in level and must not matter
    x = sparse.csr_matrix(np.stack([rng.poisson(n * .003 * level * np.exp(b * d / 10)) for b in (0, .1, -.1)], 1))
    g = gradient(x, n, d, s)
    assert abs(g[0]) < .02 and abs(g[1] - .1) < .025 and abs(g[2] + .1) < .025


def test_program_slope_and_one_sided_test():
    pytest.importorskip("yaml")
    from vessel_biology.programs import one_sided, slope
    rng = np.random.default_rng(4)
    n = 12000
    c = pd.DataFrame(dict(donor=np.repeat(["a", "b"], n // 2), region="r", epi_band=rng.integers(1, 4, n), dist=rng.uniform(0, 60, n)))
    p = 1 / (1 + np.exp(-(-.5 + .3 * c.epi_band + .08 * c.dist / 10)))
    total = rng.poisson(3, n)
    c["up"] = rng.binomial(total, p)
    c["ref"] = total - c.up
    s = slope(c, ["up"], ["ref"])
    assert (abs(s - .08) < .03).all()
    assert one_sided([1, 2, 3], 1) == 1 / 8 and one_sided([1, 2, 3], -1) == 1


def test_ring_area_of_a_disc_and_between_two_outlines():
    from vessel_biology.density import ring
    from vessel_biology.measure import UM
    y, x = np.ogrid[:400, :400]
    inst = np.zeros((400, 400), np.int32)
    inst[(x - 200) ** 2 + (y - 200) ** 2 <= (20 / UM) ** 2] = 1
    want = np.pi * (35**2 - 20**2)
    assert abs(ring(inst)[1] / want - 1) < .06
    two = np.zeros((400, 400), np.int32)
    two[:, 100:120], two[:, 140:160] = 1, 2  # 10 um apart, so each owns half of the gap
    a = ring(two)
    assert abs(a[1] / a[2] - 1) < .1 and abs(a[1] / (200 * 20) - 1) < .1
