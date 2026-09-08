"""N4 (adaptive robust scale) and N5 (offline global robust fit).

Property tests, not number-matching: the shipped `soft`/`gate` linkers own the
paper numbers and are not touched here.
"""
import numpy as np
import pytest

from spatial.tracking import (adaptive_scale, link_frames_soft,
                              link_frames_soft_adapt, link_frames_soft_global,
                              _angdist)


def _traj(n=120, k=1, jitter=0.0, seed=0):
    rs = np.random.default_rng(seed)
    az = np.linspace(-40.0, 40.0, n)[:, None] + np.arange(k)[None, :] * 90.0
    el = np.zeros((n, k)) + 5.0
    az = az + rs.normal(0.0, jitter, az.shape)
    el = el + rs.normal(0.0, jitter, el.shape)
    return az, el


# ---------------------------------------------------------------- N4


def test_adaptive_scale_grows_with_noisy_residuals():
    clean = adaptive_scale([0.4] * 32, gate_deg=20.0)
    noisy = adaptive_scale([25.0] * 32, gate_deg=20.0)
    assert noisy > clean
    # clean residuals hit the floor rather than collapsing to zero
    assert clean == pytest.approx(5.0)
    assert noisy == pytest.approx(2.3849 * 1.4826 * 25.0)


def test_adaptive_scale_falls_back_before_the_window_is_full():
    assert adaptive_scale([30.0] * 5, gate_deg=20.0, window=32) == 20.0


def test_adapt_matches_soft_on_a_short_window():
    """Fewer frames than the window => the scale never adapts => shipped soft."""
    az, el = _traj(n=20, k=2, jitter=1.0)
    a0, e0 = link_frames_soft(az, el, gate_deg=20.0)
    a1, e1 = link_frames_soft_adapt(az, el, gate_deg=20.0, window=32)
    assert np.allclose(a0, a1, equal_nan=True)
    assert np.allclose(e0, e1, equal_nan=True)


def test_adapt_tracks_a_clean_trajectory():
    az, el = _traj(n=150, k=2, jitter=0.3)
    a, e = link_frames_soft_adapt(az, el, gate_deg=20.0)
    d = _angdist(a[:, 0], e[:, 0], az[:, 0], el[:, 0])
    assert np.nanmedian(d) < 10.0


# ---------------------------------------------------------------- N5


def test_global_at_lambda_zero_is_close_to_the_forward_pass():
    az, el = _traj(n=80, k=2, jitter=1.0)
    a0, e0 = link_frames_soft(az, el, gate_deg=20.0)
    a1, e1 = link_frames_soft_global(az, el, gate_deg=20.0, lam=0.0, outer=1)
    d = _angdist(a0[:, 0], e0[:, 0], a1[:, 0], e1[:, 0])
    assert np.nanmedian(d) < 5.0


def test_global_smooths_a_jittery_track():
    n = 200
    az, el = _traj(n=n, k=1, jitter=6.0, seed=3)
    truth_az = np.linspace(-40.0, 40.0, n)
    a0, e0 = link_frames_soft(az, el, gate_deg=20.0)
    a1, e1 = link_frames_soft_global(az, el, gate_deg=20.0, lam=4.0)

    def rough(x):
        return float(np.nanmean(np.abs(np.diff(x[:, 0]))))

    assert rough(a1) < rough(a0)
    err0 = np.nanmedian(np.abs(a0[:, 0] - truth_az))
    err1 = np.nanmedian(np.abs(a1[:, 0] - truth_az))
    assert err1 <= err0 + 1e-6


def test_global_adaptive_variant_runs_and_stays_on_the_sphere():
    az, el = _traj(n=100, k=2, jitter=2.0)
    a, e = link_frames_soft_global(az, el, lam=1.0, adaptive=True)
    fin = np.isfinite(a)
    assert fin.any()
    assert np.all(np.abs(e[fin]) <= 90.0 + 1e-6)
    assert np.all(np.abs(a[fin]) <= 180.0 + 1e-6)


def test_global_non_robust_control_differs_from_the_robust_fit():
    """robust=False is the quadratic-loss control, and must actually change."""
    az, el = _traj(n=120, k=1, jitter=3.0, seed=7)
    az[40:45, 0] += 90.0                     # a burst of outlier peaks
    a_r, e_r = link_frames_soft_global(az, el, lam=4.0, robust=True)
    a_q, e_q = link_frames_soft_global(az, el, lam=4.0, robust=False)
    d = _angdist(a_r[:, 0], e_r[:, 0], a_q[:, 0], e_q[:, 0])
    assert np.nanmax(d) > 1.0
    truth = np.linspace(-40.0, 40.0, 120)
    # the robust loss should be the one less dragged by the outlier burst
    assert np.nanmedian(np.abs(a_r[:, 0] - truth)) <= \
        np.nanmedian(np.abs(a_q[:, 0] - truth)) + 1e-9
