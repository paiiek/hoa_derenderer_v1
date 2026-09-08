"""Tests for the array non-ideality stress test (`spatial.degrade`)."""
from __future__ import annotations

import numpy as np
import pytest

from spatial.conventions import n_channels, order_of
from spatial.degrade import (DegradeSpec, degrade_hoa, isotropic_diffuse,
                             parse_degrade)

SR = 48000
N = SR  # one second


def _mix(n_ch: int = 36, seed: int = 3) -> np.ndarray:
    """A stand-in HOA mixture with a plausible per-order power roll-off."""
    rng = np.random.default_rng(seed)
    ls = np.concatenate([np.full(2 * lo + 1, lo)
                         for lo in range(order_of(n_ch) + 1)])
    return (rng.standard_normal((N, n_ch)) * 0.5 ** ls).astype(np.float64)


# --------------------------------------------------------------------------- #
# identity
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("s", [None, "", "none", "clean"])
def test_zero_severity_is_identity(s):
    x = _mix()
    spec = parse_degrade(s)
    assert spec.is_identity
    out = degrade_hoa(x, spec, window=7)
    assert out is x                      # not merely equal: untouched
    np.testing.assert_array_equal(out, x)


def test_explicit_zero_severity_is_identity():
    """gain=0,phase=0 with no noise/diffuse/truncation must also be exact."""
    x = _mix()
    spec = parse_degrade("gain=0,phase=0")
    assert spec.is_identity
    np.testing.assert_array_equal(degrade_hoa(x, spec), x)


def test_truncation_above_the_field_order_is_a_no_op():
    x = _mix(n_ch=36)
    out = degrade_hoa(x, parse_degrade("order=5"))
    np.testing.assert_array_equal(out, x)


# --------------------------------------------------------------------------- #
# (a) sensor noise reaches the requested SNR
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("snr", [30.0, 20.0, 10.0])
def test_sensor_noise_hits_the_requested_snr(snr):
    x = _mix()
    out = degrade_hoa(x, parse_degrade(f"snr={snr}"), window=1)
    noise = out - x
    meas = 10 * np.log10(np.mean(x[:, 0] ** 2) / np.mean(noise[:, 0] ** 2))
    assert abs(meas - snr) < 0.1, f"omni SNR {meas:.2f} dB, wanted {snr}"
    # spatially white: every channel carries the same noise power
    per_ch = np.mean(noise ** 2, axis=0)
    assert per_ch.max() / per_ch.min() < 1.05


def test_sensor_noise_is_reproducible_and_window_dependent():
    x = _mix()
    spec = parse_degrade("snr=20")
    a = degrade_hoa(x, spec, window=0)
    b = degrade_hoa(x, spec, window=0)
    c = degrade_hoa(x, spec, window=1)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


# --------------------------------------------------------------------------- #
# (b) gain / phase mismatch and order truncation
# --------------------------------------------------------------------------- #
def test_gain_mismatch_has_the_requested_spread():
    x = _mix()
    spec = DegradeSpec(gain_db=2.0, seed=0)
    out = degrade_hoa(x, spec, window=0)
    g = 20 * np.log10(np.sqrt(np.mean(out ** 2, axis=0)
                              / np.mean(x ** 2, axis=0)))
    assert 1.0 < np.std(g) < 3.5          # 36 draws from N(0, 2 dB)


def test_phase_mismatch_preserves_channel_power():
    """A pure phase rotation is an all-pass: power must be unchanged."""
    x = _mix()
    out = degrade_hoa(x, DegradeSpec(phase_deg=20.0, seed=0), window=0)
    np.testing.assert_allclose(np.mean(out ** 2, axis=0),
                               np.mean(x ** 2, axis=0), rtol=2e-3)
    assert not np.allclose(out, x)


def test_order_truncation_zeroes_exactly_the_higher_orders():
    x = _mix(n_ch=36)
    out = degrade_hoa(x, parse_degrade("order=3"))
    keep = n_channels(3)
    assert keep == 16
    np.testing.assert_array_equal(out[:, :keep], x[:, :keep])
    assert np.all(out[:, keep:] == 0.0)


def test_truncation_survives_noise_added_afterwards():
    """A 3rd-order array emits no sensor noise above 3rd order either."""
    out = degrade_hoa(_mix(), parse_degrade("order=3,snr=10"), window=0)
    assert np.all(out[:, 16:] == 0.0)
    assert np.any(out[:, :16] != 0.0)


# --------------------------------------------------------------------------- #
# (c) diffuse component
# --------------------------------------------------------------------------- #
def test_analytic_diffuse_matches_the_planewave_field_per_order():
    """SN3D isotropy: P_l / P_W == 1/(2l+1). Checked both ways."""
    rng = np.random.default_rng(0)
    n_ch = 16
    a = isotropic_diffuse(200000, n_ch, rng, mode="analytic")
    p = isotropic_diffuse(200000, n_ch, np.random.default_rng(1),
                          mode="planewave", n_pw=512)
    for field in (a, p):
        pw = np.mean(field[:, 0] ** 2)
        for lo in range(order_of(n_ch) + 1):
            lo_pow = np.mean(field[:, lo ** 2:(lo + 1) ** 2] ** 2)
            np.testing.assert_allclose(lo_pow / pw, 1.0 / (2 * lo + 1),
                                       rtol=0.06)


@pytest.mark.parametrize("ddr", [-10.0, 0.0])
def test_diffuse_hits_the_requested_ddr(ddr):
    x = _mix()
    out = degrade_hoa(x, parse_degrade(f"ddr={ddr}"), window=0)
    d = out - x
    meas = 10 * np.log10(np.mean(d[:, 0] ** 2) / np.mean(x[:, 0] ** 2))
    assert abs(meas - ddr) < 0.1


# --------------------------------------------------------------------------- #
# (d) the combined condition, and parsing
# --------------------------------------------------------------------------- #
def test_combined_condition_applies_every_stage():
    x = _mix()
    spec = parse_degrade("snr=20,gain=1,phase=10,order=3,ddr=-10")
    assert (spec.snr_db, spec.gain_db, spec.phase_deg, spec.order,
            spec.ddr_db) == (20.0, 1.0, 10.0, 3, -10.0)
    out = degrade_hoa(x, spec, window=0)
    assert out.shape == x.shape
    assert np.all(out[:, 16:] == 0.0)
    assert np.isfinite(out).all()
    assert not np.allclose(out[:, :16], x[:, :16])


def test_dtype_and_shape_are_preserved():
    x = _mix().astype(np.float32)
    out = degrade_hoa(x, parse_degrade("snr=20"), window=0)
    assert out.dtype == np.float32 and out.shape == x.shape


def test_bad_specs_raise():
    with pytest.raises(ValueError):
        parse_degrade("bogus=1")
    with pytest.raises(ValueError):
        parse_degrade("snr")
    with pytest.raises(ValueError):
        parse_degrade("gain=-1")
    with pytest.raises(ValueError):
        parse_degrade("diffuse=magic")
