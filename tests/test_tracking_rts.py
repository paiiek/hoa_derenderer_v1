"""Property tests for the M1 RTS/constant-velocity smoothing baseline."""
import numpy as np
import pytest

from spatial.conventions import angular_error_deg
from spatial.tracking import (_link_soft, link_frames_soft_rts,
                              smooth_tracks_rts)


def _jitter_track(n=120, noise_deg=4.0, seed=0):
    """A slowly turning source plus per-frame angular noise."""
    rng = np.random.default_rng(seed)
    az = np.linspace(-40.0, 40.0, n)
    el = 10.0 * np.sin(np.linspace(0.0, 2.0, n))
    return az, el, az + rng.normal(0, noise_deg, n), el + rng.normal(0, noise_deg, n)


def test_returns_input_when_measurements_are_trusted():
    """q/r -> inf is 'believe every measurement': the smoother is the identity."""
    _, _, az, el = _jitter_track()
    a, e = smooth_tracks_rts(az[:, None], el[:, None], qr=1e10)
    assert np.max(angular_error_deg(az, el, a[:, 0], e[:, 0])) < 1e-6


def test_smooths_a_jittery_track():
    """At a finite ratio it must move CLOSER to the truth than its input."""
    taz, tel, az, el = _jitter_track()
    a, e = smooth_tracks_rts(az[:, None], el[:, None], qr=0.003)
    raw = float(np.mean(angular_error_deg(taz, tel, az, el)))
    sm = float(np.mean(angular_error_deg(taz, tel, a[:, 0], e[:, 0])))
    assert sm < 0.6 * raw, (sm, raw)


def test_monotone_in_the_ratio():
    """Smaller q/r trusts the model more, so the output gets smoother."""
    _, _, az, el = _jitter_track()

    def rough(qr):
        a, e = smooth_tracks_rts(az[:, None], el[:, None], qr=qr)
        return float(np.mean(angular_error_deg(a[:-1, 0], e[:-1, 0],
                                               a[1:, 0], e[1:, 0])))

    r = [rough(q) for q in (1e10, 1.0, 0.03, 0.003)]
    assert all(r[i] > r[i + 1] for i in range(len(r) - 1)), r


def test_constant_direction_is_a_fixed_point():
    n = 60
    az = np.full(n, 33.0)
    el = np.full(n, -12.0)
    for qr in (1e6, 1.0, 1e-3):
        a, e = smooth_tracks_rts(az[:, None], el[:, None], qr=qr)
        assert np.max(angular_error_deg(az, el, a[:, 0], e[:, 0])) < 1e-6


def test_wrap_at_180_does_not_manufacture_motion():
    """A track crossing +-180 deg must stay smooth (Cartesian state, no unwrap)."""
    n = 80
    az = (np.linspace(170.0, 190.0, n) + 180.0) % 360.0 - 180.0
    el = np.zeros(n)
    a, e = smooth_tracks_rts(az[:, None], el[:, None], qr=0.003)
    step = angular_error_deg(a[:-1, 0], e[:-1, 0], a[1:, 0], e[1:, 0])
    assert float(np.max(step)) < 1.0, float(np.max(step))


def test_missing_frames_are_predicted_not_dropped():
    _, _, az, el = _jitter_track()
    az2, el2 = az.copy(), el.copy()
    az2[40:50] = np.nan
    el2[40:50] = np.nan
    a, e = smooth_tracks_rts(az2[:, None], el2[:, None], qr=0.003)
    assert np.isfinite(a).all() and np.isfinite(e).all()


def test_shape_and_k_preserved_through_the_linker():
    rng = np.random.default_rng(1)
    n, k = 90, 2
    az = np.stack([np.linspace(-30, 30, n), np.linspace(60, 20, n)], 1)
    el = np.zeros((n, k))
    az = az + rng.normal(0, 3.0, az.shape)
    a, e = link_frames_soft_rts(az, el, gate_deg=20.0, qr=0.003)
    assert a.shape == (n, k) and e.shape == (n, k)
    # and it is the causal soft linker's output that was smoothed
    sa, se = _link_soft(az, el, 20.0, "cauchy")
    a2, e2 = smooth_tracks_rts(sa, se, qr=0.003)
    assert np.allclose(np.nan_to_num(a), np.nan_to_num(a2))


@pytest.mark.parametrize("qr", [1e10, 1.0, 1e-3])
def test_output_stays_on_the_sphere(qr):
    _, _, az, el = _jitter_track()
    a, e = smooth_tracks_rts(az[:, None], el[:, None], qr=qr)
    assert np.all(np.abs(e) <= 90.0 + 1e-9)
    assert np.all(np.abs(a) <= 180.0 + 1e-9)
