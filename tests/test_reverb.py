"""The diffuse-field model must dilute the direct cue without biasing it."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spatial.conventions import angular_error_deg, doa_from_foa, n_channels  # noqa: E402
from spatial.render import render_static  # noqa: E402
from spatial.reverb import add_reverberation, diffuse_tail, measure_drr  # noqa: E402

SR = 16000


def _rng(seed=0):
    return np.random.default_rng(seed)


def test_tail_shape_and_finiteness():
    dry = _rng(1).standard_normal(SR)
    tail = diffuse_tail(dry, SR, order=3, t60=0.6, rng=_rng(2))
    assert tail.shape == (SR, n_channels(3))
    assert np.isfinite(tail).all()


def test_tail_is_isotropic_no_preferred_direction():
    """A diffuse field must not pull the estimate anywhere in particular."""
    dry = _rng(3).standard_normal(SR * 4)
    tail = diffuse_tail(dry, SR, order=1, t60=0.8, rng=_rng(4))
    w = tail[:, 0]
    iv = np.array([np.mean(w * tail[:, 3]), np.mean(w * tail[:, 1]), np.mean(w * tail[:, 2])])
    # intensity magnitude must be tiny relative to the field's own power
    assert np.linalg.norm(iv) < 0.1 * float(np.mean(w ** 2)) + 1e-9


def test_channels_carry_equal_power():
    dry = _rng(5).standard_normal(SR * 2)
    tail = diffuse_tail(dry, SR, order=2, t60=0.5, rng=_rng(6))
    p = np.mean(tail ** 2, axis=0)
    assert np.allclose(p, p[0], rtol=1e-9), "diffuse field is not equal-power per channel"


def test_drr_is_what_we_asked_for():
    dry = _rng(7).standard_normal(SR * 2)
    direct = render_static(dry, 30.0, 10.0, order=1)
    for target in (20.0, 10.0, 0.0, -5.0):
        rev = add_reverberation(direct, dry, SR, 1, t60=0.7, drr_db=target, rng=_rng(8))
        assert measure_drr(direct, rev) == pytest.approx(target, abs=0.5)


def test_reverberation_degrades_localisation_monotonically():
    """The whole point: lower DRR must make the direction harder to recover."""
    dry = _rng(9).standard_normal(SR * 4)
    az, el = 40.0, -15.0
    direct = render_static(dry, az, el, order=1)

    errs = []
    for drr in (30.0, 15.0, 5.0, -5.0):
        rev = add_reverberation(direct, dry, SR, 1, t60=0.8, drr_db=drr, rng=_rng(10))
        ea, ee = doa_from_foa(rev)
        errs.append(float(angular_error_deg(az, el, ea, ee)))
    assert errs[0] < 1.0, f"30 dB DRR should be near-clean, got {errs[0]:.2f} deg"
    assert errs[-1] > errs[0], "reverberation did not degrade the estimate at all"


def test_silence_is_left_alone():
    dry = np.zeros(1000)
    direct = render_static(dry, 0.0, 0.0, order=1)
    out = add_reverberation(direct, dry, SR, 1, 0.5, 10.0, _rng(11))
    assert np.allclose(out, direct)
