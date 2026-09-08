"""The convention lock. If these pass, `spatial/conventions.py` is the truth.

Run: python -m pytest tests/test_conventions.py -q
"""
from __future__ import annotations

import math
import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spatial.conventions import (  # noqa: E402
    acn_index, angular_error_deg, doa_from_foa, doa_from_foa_framewise,
    encode, n_channels, order_of, sh_matrix, unit_vector,
)

RNG = np.random.default_rng(0)
SR = 48000


def _noise(n=SR):
    return RNG.standard_normal(n)


# --------------------------------------------------------------------------- #
# indexing
# --------------------------------------------------------------------------- #
def test_channel_counts():
    assert [n_channels(o) for o in range(6)] == [1, 4, 9, 16, 25, 36]
    assert order_of(36) == 5 and order_of(4) == 1
    with pytest.raises(ValueError):
        order_of(6)


def test_acn_first_four_are_w_y_z_x():
    """The map everyone gets wrong: ACN 1,2,3 = Y, Z, X -- not X, Y, Z."""
    assert acn_index(0, 0) == 0
    assert acn_index(1, -1) == 1  # Y
    assert acn_index(1, 0) == 2   # Z
    assert acn_index(1, 1) == 3   # X


# --------------------------------------------------------------------------- #
# spherical harmonics
# --------------------------------------------------------------------------- #
def test_w_is_unity_everywhere():
    """SN3D: the W channel is 1 for every direction."""
    az = np.linspace(-np.pi, np.pi, 37)
    el = np.linspace(-np.pi / 2, np.pi / 2, 19)
    y = sh_matrix(az[:, None], el[None, :], order=5)
    assert np.allclose(y[..., 0], 1.0, atol=1e-12)


@pytest.mark.parametrize(
    "az_deg,el_deg,expect",
    [
        (0, 0, {3: 1.0, 1: 0.0, 2: 0.0}),      # front  -> +X
        (90, 0, {1: 1.0, 3: 0.0, 2: 0.0}),     # left   -> +Y
        (-90, 0, {1: -1.0, 3: 0.0, 2: 0.0}),   # right  -> -Y
        (180, 0, {3: -1.0, 1: 0.0, 2: 0.0}),   # back   -> -X
        (0, 90, {2: 1.0, 1: 0.0, 3: 0.0}),     # up     -> +Z
        (0, -90, {2: -1.0, 1: 0.0, 3: 0.0}),   # down   -> -Z
    ],
)
def test_cardinal_directions(az_deg, el_deg, expect):
    """Nails azimuth sense (CCW, +y = left) and the x/y/z assignment."""
    y = sh_matrix(math.radians(az_deg), math.radians(el_deg), order=1)
    for ch, want in expect.items():
        assert y[ch] == pytest.approx(want, abs=1e-12), f"ch{ch} at ({az_deg},{el_deg})"


def test_sn3d_orthonormality_over_sphere():
    """SN3D SH integrate to 4*pi/(2l+1) against themselves, 0 against others."""
    order = 3
    n = 200
    # near-uniform sphere sampling
    i = np.arange(n) + 0.5
    el = np.arcsin(1 - 2 * i / n)
    az = np.pi * (1 + 5 ** 0.5) * i
    y = sh_matrix(az, el, order)          # (n, n_ch)
    gram = (y.T @ y) * (4 * np.pi / n)    # approximate surface integral
    for l in range(order + 1):
        for m in range(-l, l + 1):
            k = acn_index(l, m)
            assert gram[k, k] == pytest.approx(4 * np.pi / (2 * l + 1), rel=0.05)
    off = gram - np.diag(np.diag(gram))
    assert np.abs(off).max() < 0.35, "SH are not orthogonal under this normalisation"


# --------------------------------------------------------------------------- #
# THE LOCK: encode -> estimate round trip
# --------------------------------------------------------------------------- #
def test_roundtrip_grid_exact():
    """Encode at a known direction, recover it. 648 directions, must be exact.

    This is the test that makes `axis_perm` guessing unnecessary forever.
    """
    x = _noise()
    azs = np.arange(-180, 180, 10.0)          # 36
    els = np.arange(-80, 81, 10.0)            # 17
    worst = 0.0
    worst_at = None
    for a in azs:
        for e in els:
            foa = encode(x, math.radians(a), math.radians(e), order=1)
            ea, ee = doa_from_foa(foa)
            err = float(angular_error_deg(a, e, ea, ee))
            if err > worst:
                worst, worst_at = err, (a, e)
    assert worst < 1e-6, f"worst {worst:.3e} deg at az={worst_at[0]}, el={worst_at[1]}"


def test_roundtrip_at_poles():
    x = _noise()
    for e in (90.0, -90.0):
        foa = encode(x, 0.0, math.radians(e), order=1)
        _, ee = doa_from_foa(foa)
        assert ee == pytest.approx(e, abs=1e-6)


def test_higher_order_encode_preserves_foa_subset():
    """The first 4 channels of an HOA5 encode must equal the FOA encode."""
    x = _noise(1000)
    a, e = math.radians(37.0), math.radians(-14.0)
    assert np.allclose(encode(x, a, e, order=5)[:, :4], encode(x, a, e, order=1))


def test_doa_works_on_hoa5_input():
    """36-channel input (AMBISONIC-DML's format) must estimate from its FOA part."""
    x = _noise()
    a, e = 123.0, 41.0
    hoa5 = encode(x, math.radians(a), math.radians(e), order=5)
    assert hoa5.shape[1] == 36
    ea, ee = doa_from_foa(hoa5)
    assert float(angular_error_deg(a, e, ea, ee)) < 1e-6


# --------------------------------------------------------------------------- #
# moving sources -- the actual use case
# --------------------------------------------------------------------------- #
def test_framewise_tracks_a_moving_source():
    """A source sweeping -150 -> +150 deg must be tracked frame by frame."""
    dur, n = 4.0, int(4.0 * SR)
    t = np.arange(n) / SR
    az_true = np.linspace(-150.0, 150.0, n)
    el_true = np.full(n, 12.0)
    x = _noise(n)

    y = sh_matrix(np.radians(az_true), np.radians(el_true), order=1)
    foa = x[:, None] * y

    tf, az_est, el_est = doa_from_foa_framewise(foa, SR, hop=0.02, win=0.04)
    ok = np.isfinite(az_est)
    az_ref = np.interp(tf, t, az_true)
    el_ref = np.interp(tf, t, el_true)
    err = angular_error_deg(az_ref[ok], el_ref[ok], az_est[ok], el_est[ok])
    assert np.median(err) < 0.5, f"median tracking error {np.median(err):.3f} deg"
    assert np.percentile(err, 95) < 2.0


def test_silence_yields_nan_not_a_direction():
    foa = np.zeros((SR, 4))
    foa[: SR // 2, :] = encode(_noise(SR // 2), 0.3, 0.1, order=1)
    _, az, _ = doa_from_foa_framewise(foa, SR)
    assert np.isnan(az).any(), "silent frames must not report a direction"
    assert np.isfinite(az).any(), "loud frames must report a direction"


# --------------------------------------------------------------------------- #
# angle helpers
# --------------------------------------------------------------------------- #
def test_angular_error_wraps_correctly():
    assert float(angular_error_deg(179, 0, -179, 0)) == pytest.approx(2.0, abs=1e-9)
    assert float(angular_error_deg(0, 0, 0, 0)) == pytest.approx(0.0, abs=1e-9)
    assert float(angular_error_deg(0, 90, 0, -90)) == pytest.approx(180.0, abs=1e-9)


def test_unit_vector_matches_cardinals():
    assert np.allclose(unit_vector(0, 0), [1, 0, 0], atol=1e-12)    # front = +x
    assert np.allclose(unit_vector(90, 0), [0, 1, 0], atol=1e-12)   # left  = +y
    assert np.allclose(unit_vector(0, 90), [0, 0, 1], atol=1e-12)   # up    = +z
