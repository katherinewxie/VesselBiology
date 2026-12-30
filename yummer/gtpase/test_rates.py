"""Check transport weights and exclusions using hand-countable cell groups."""

import numpy as np
import pandas as pd

from . import synthesis_rates as sr


def test_different_marker_mix_reverses_the_unadjusted_detection_effect():
    # Two backgrounds. Low and high arms have opposite group frequencies.
    n = 240
    x = pd.DataFrame(0, index=np.arange(n), columns=sr.TARGETS + sr.PANEL + ["Mki67"])
    a = [90, 30, 30, 90]
    x.loc[np.repeat([False, True, False, True], a), sr.PANEL[:2]] = 1
    x["Rhoq"] = np.concatenate(
        [np.arange(k) < p for k, p in zip(a, [27, 6, 24, 63], strict=True)]
    ).astype(int)
    bg = np.repeat([40, 80], 120)
    totals = bg + x.sum(axis=1).to_numpy()
    out, bins = sr.measure(x, totals, totals, "test", "one", "example")
    z = out[out.gene == "Rhoq"].set_index("method")
    assert z.loc["crude", "difference"] > 0
    r = z.loc["complexity"]
    assert r.supported
    np.testing.assert_allclose([r.low_percent, r.high_percent, r.difference], [55, 45, -10])
    np.testing.assert_allclose([r.low_effective, r.high_effective], [90, 90])
    m = bins.query("method=='complexity' and gene=='Rhoq'")
    np.testing.assert_allclose(m.weight, [0.5, 0.5])
    assert not out[out.gene == "Cdc42"].supported.any()


def test_no_overlap_has_no_contrast():
    x = pd.DataFrame(0, index=np.arange(240), columns=sr.TARGETS + sr.PANEL + ["Mki67"])
    x.loc[:119, sr.PANEL[:2]] = 1
    x.loc[::2, "Rhoj"] = 1
    background = np.repeat([10, 50], 120)
    detected = x.sum(axis=1) + background
    out, ref = sr.measure(x, detected, None, "test", "cell line", "example")
    a = out.query("method=='complexity' and gene=='Rhoj'").iloc[0]
    assert not a.supported and np.isnan(a.difference)
    assert ref.loc[ref.method.eq("complexity"), "weight"].sum() == 0
