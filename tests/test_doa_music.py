"""MUSIC readout, including the deflation path the real evaluation runs.

The deflation branch shipped with a crash the suite did not catch, because
nothing exercised it. These run both branches end to end on a two-source field,
which is the cheapest thing that would have caught it.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spatial.conventions import angular_error_deg  # noqa: E402
from spatial.doa import music_peaks, steered_power_peaks  # noqa: E402
from spatial.render import render_static  # noqa: E402

ORDER = 3
SR = 24000


def _two_source_mix(dur=0.6):
    rng = np.random.default_rng(0)
    n = int(SR * dur)
    loud = rng.normal(size=n)
    quiet = rng.normal(size=n) * 0.1      # the buried source deflation is aimed at
    return (render_static(loud, 40.0, 0.0, ORDER)
            + render_static(quiet, -70.0, 0.0, ORDER))


def test_music_peaks_runs_both_branches():
    x = _two_source_mix()
    for deflate in (False, True):
        t, az, el = music_peaks(x, SR, ORDER, 2, deflate=deflate)
        assert az.shape[1] == 2 and el.shape[1] == 2
        assert len(t) == len(az)
        assert np.isfinite(az).any(), "every frame was left NaN"


def test_music_finds_the_loud_source():
    x = _two_source_mix()
    _, az, el = music_peaks(x, SR, ORDER, 2, deflate=True)
    rows = np.flatnonzero(np.isfinite(az).all(1))
    assert len(rows), "no frame produced two finite directions"
    f = int(rows[0])
    err = min(float(angular_error_deg(40.0, 0.0, az[f, j], el[f, j])) for j in range(2))
    assert err < 25.0, f"loud source missed by {err:.1f} deg"


def test_music_and_bartlett_agree_in_shape():
    x = _two_source_mix()
    tb, ab, _ = steered_power_peaks(x, SR, ORDER, 2)
    tm, am, _ = music_peaks(x, SR, ORDER, 2)
    assert ab.shape == am.shape and tb.shape == tm.shape


def test_narrowband_music_finds_both_sources():
    """The broadband covariance is not rank-k for wideband audio; the narrowband
    one is the assumption MUSIC was derived under. It should find the quiet source
    too, which is what the broadband reading is measured to miss at k=3."""
    from spatial.doa import narrowband_music_peaks
    rng = np.random.default_rng(0)
    n = int(SR * 0.6)
    x = (render_static(rng.normal(size=n), 40.0, 0.0, ORDER)
         + render_static(rng.normal(size=n) * 0.3, -70.0, 0.0, ORDER))
    _, az, el = narrowband_music_peaks(x, SR, ORDER, 2)
    rows = np.flatnonzero(np.isfinite(az).all(1))
    assert len(rows), "no frame produced two finite directions"
    f = int(rows[0])
    for truth in (40.0, -70.0):
        err = min(float(angular_error_deg(truth, 0.0, az[f, j], el[f, j]))
                  for j in range(2))
        assert err < 15.0, f"source at {truth} missed by {err:.1f} deg"


def _sparse_source(seed, f0, n):
    """Intermittent harmonic tone -- sparse in time-frequency, the assumption the
    direct-path dominance test is built on. White noise is the adversarial case
    for DPD and makes a useless regression test."""
    r = np.random.default_rng(seed)
    tt = np.arange(n) / SR
    env = (np.sin(2 * np.pi * (2.0 + r.random() * 3) * tt + r.random() * 6) > 0).astype(float)
    harm = sum(np.sin(2 * np.pi * f0 * h * tt + r.random() * 6) / h for h in range(1, 6))
    return harm * env


def test_dpd_finds_three_sparse_sources():
    from spatial.doa import dpd_music_peaks
    n = int(SR * 0.6)
    truths = [(40.0, 0.0), (-70.0, 0.0), (10.0, 20.0)]
    amps, f0s = [1.0, 0.3, 0.15], [180, 300, 520]
    x = sum(render_static(_sparse_source(i, f0, n) * a, az, el, ORDER)
            for i, ((az, el), a, f0) in enumerate(zip(truths, amps, f0s)))
    _, az, el = dpd_music_peaks(x, SR, ORDER, 3)
    rows = np.flatnonzero(np.isfinite(az).all(1))
    assert len(rows), "no frame produced three finite directions"
    f = int(rows[0])
    for t_az, t_el in truths:
        err = min(float(angular_error_deg(t_az, t_el, az[f, j], el[f, j])) for j in range(3))
        assert err < 15.0, f"source at {t_az},{t_el} missed by {err:.1f} deg"
