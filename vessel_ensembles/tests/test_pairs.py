"""The estimator must recover planted shared variance and return zero without it."""
import numpy as np
from scipy import sparse

from vessel_ensembles.pairs import excess, pairs, residual, sums


def skin(seed, private, field, genes=40, vessels=400):
    """Straight vessels of 10 cells. True rates vary per vessel (CV private) and smoothly in space (CV field)."""
    r = np.random.default_rng(seed)
    at, turn = r.uniform(0, 2500, (vessels, 2)), r.uniform(0, np.pi, vessels)
    unit = np.repeat(np.arange(vessels), 10)
    t = np.tile(np.arange(10) * 9.0 - 40, vessels)
    xy = at[unit] + np.stack([np.cos(turn), np.sin(turn)], 1)[unit] * t[:, None]
    n = r.integers(100, 500, len(unit)).astype(float)
    shift = lambda cv, z: np.exp(np.sqrt(np.log1p(cv**2)) * z - np.log1p(cv**2) / 2)
    wave = np.sqrt(2) * np.sin(xy[:, :1] / 160 + r.uniform(0, 6.3, genes)) if field else np.zeros((len(unit), genes))
    rate = .004 * shift(private, r.normal(size=(vessels, genes)))[unit] * (1 + field * wave)
    return xy, unit, n, sparse.csr_matrix(r.poisson(rate * n[:, None]).astype(np.float32))


def private(xy, unit, n, x):
    s = np.zeros(len(n), int)
    a, e, _ = residual(x, n, s)
    same, diff = excess(sums(pairs(xy, unit, s), a, e))
    return same.mean(), diff.mean()


def test_null_is_zero():
    d = [np.subtract(*private(*skin(k, 0, 0))) for k in range(6)]
    assert abs(np.mean(d)) < .01


def test_spatial_field_alone_is_not_private():
    q = np.array([private(*skin(k, 0, .5)) for k in range(6)])
    assert q[:, 1].mean() > .1  # the field is seen by both classes
    assert abs((q[:, 0] - q[:, 1]).mean()) < .03


def test_private_variance_is_recovered():
    d = [np.subtract(*private(*skin(k, .6, .5))) for k in range(6)]
    assert abs(np.mean(d) - .36) < .1


def test_weights():
    xy, unit, n, x = skin(1, 0, 0)
    for row in pairs(xy, unit, np.zeros(len(n), int)):
        for w in row:
            assert abs(w - w.T).max() < 1e-6
            assert w.diagonal().max() == 0


def test_fast_flips_match_exact_test():
    from vessel_biology.donor_stats import sign_flip
    from vessel_ensembles.summary import flips
    m = np.random.default_rng(0).normal(.3, 1, (30, 11))
    m[3, 2] = m[5, 7] = np.nan
    assert np.allclose(flips(m), [sign_flip(r) for r in m], atol=1e-3)
