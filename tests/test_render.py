"""The forward model. If these fail, every synthetic training pair is wrong."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spatial.conventions import (  # noqa: E402
    angular_error_deg, doa_from_foa, doa_from_foa_framewise, n_channels,
)
from spatial.render import (  # noqa: E402
    ClippingError, fixed_scale, mix, render_moving, render_static, write_wav,
)

SR = 48000
RNG = np.random.default_rng(11)


def _noise(n=SR):
    return RNG.standard_normal(n)


# --------------------------------------------------------------------------- #
# static
# --------------------------------------------------------------------------- #
def test_static_render_lands_where_asked():
    for az, el in [(0, 0), (73, 21), (-140, -35), (180, 0)]:
        foa = render_static(_noise(), az, el, order=1)
        ea, ee = doa_from_foa(foa)
        assert float(angular_error_deg(az, el, ea, ee)) < 1e-6


def test_static_render_channel_count():
    assert render_static(_noise(100), 0, 0, order=5).shape == (100, 36)


# --------------------------------------------------------------------------- #
# moving -- the actual case
# --------------------------------------------------------------------------- #
def test_moving_render_is_tracked_back():
    """Render a sweep, then recover it frame by frame. Round trip must close."""
    dur = 3.0
    n = int(dur * SR)
    ctrl_fps = 50.0
    t_ctrl = np.arange(int(dur * ctrl_fps) + 1) / ctrl_fps
    az = np.linspace(-120.0, 120.0, len(t_ctrl))
    el = 20.0 * np.sin(2 * np.pi * 0.3 * t_ctrl)

    foa = render_moving(_noise(n), az, el, t_ctrl, SR, order=1)
    tf, az_est, el_est = doa_from_foa_framewise(foa, SR, hop=0.02, win=0.04)

    ok = np.isfinite(az_est)
    az_ref = np.interp(tf, t_ctrl, az)
    el_ref = np.interp(tf, t_ctrl, el)
    err = angular_error_deg(az_ref[ok], el_ref[ok], az_est[ok], el_est[ok])
    assert np.median(err) < 1.0, f"median {np.median(err):.2f} deg"
    assert np.percentile(err, 95) < 4.0


def test_gains_are_smooth_no_zipper():
    """Control-rate steps must not appear as sample-level discontinuities.

    A stepped implementation puts a jump at every control boundary; interpolated
    gains keep the per-sample gain increments bounded.
    """
    dur = 1.0
    n = int(dur * SR)
    t_ctrl = np.arange(11) / 10.0          # deliberately coarse: 10 fps
    az = np.linspace(-90, 90, len(t_ctrl))
    el = np.zeros_like(az)

    dc = np.ones(n)                        # constant signal isolates the gain curve
    foa = render_moving(dc, az, el, t_ctrl, SR, order=1)
    step = np.abs(np.diff(foa[:, 3]))      # X channel
    # 180 deg over 1 s at 48 kHz: per-sample change is tiny if interpolated
    assert step.max() < 1e-3, f"largest per-sample gain jump {step.max():.2e}"


def test_undefined_direction_renders_silence_not_a_guess():
    """NaN control angles (capture holes, origin) must not fabricate a direction."""
    dur = 2.0
    n = int(dur * SR)
    t_ctrl = np.arange(0, 21) / 10.0
    az = np.full(len(t_ctrl), 30.0)
    el = np.zeros(len(t_ctrl))
    az[8:13] = np.nan                       # a 0.5 s hole
    el[8:13] = np.nan

    foa = render_moving(np.ones(n), az, el, t_ctrl, SR, order=1)
    hole = slice(int(0.85 * SR), int(1.15 * SR))
    assert np.allclose(foa[hole], 0.0), "rendered audio inside an undefined stretch"
    assert np.abs(foa[: int(0.7 * SR)]).max() > 0.1, "defined stretch went silent"
    assert np.isfinite(foa).all()


def test_distance_attenuates_but_never_amplifies():
    n = SR
    t_ctrl = np.array([0.0, 1.0])
    az = np.zeros(2)
    el = np.zeros(2)
    near = render_moving(np.ones(n), az, el, t_ctrl, SR, 1, dist=np.array([0.1, 0.1]))
    unit = render_moving(np.ones(n), az, el, t_ctrl, SR, 1, dist=np.array([1.0, 1.0]))
    far = render_moving(np.ones(n), az, el, t_ctrl, SR, 1, dist=np.array([10.0, 10.0]))
    assert np.abs(near).max() == pytest.approx(np.abs(unit).max(), rel=1e-9)
    assert np.abs(far).max() < 0.2 * np.abs(unit).max()


def test_moving_render_rejects_bad_control_grid():
    with pytest.raises(ValueError):
        render_moving(_noise(100), [0, 1], [0, 0], [1.0, 0.0], SR, 1)   # not increasing
    with pytest.raises(ValueError):
        render_moving(_noise(100), [0], [0], [0.0], SR, 1)              # single point
    with pytest.raises(ValueError):
        render_moving(_noise(100), [0, 1, 2], [0, 0], [0.0, 1.0], SR, 1)  # ragged


# --------------------------------------------------------------------------- #
# mixing and level policy
# --------------------------------------------------------------------------- #
def test_mix_is_a_plain_sum():
    a = render_static(_noise(100), 0, 0, 1)
    b = render_static(_noise(100), 90, 0, 1)
    assert np.allclose(mix([a, b]), a + b)


def test_mix_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        mix([np.zeros((10, 4)), np.zeros((11, 4))])


def test_fixed_scale_hits_the_headroom_and_never_clips():
    x = _noise(10000).reshape(-1, 1) * np.array([[1.0, 0.3, 0.2, 0.1]])
    for hr in (0.0, 3.0, 12.0):
        y = x * fixed_scale(x, headroom_db=hr)
        peak = np.abs(y).max()
        assert peak == pytest.approx(10 ** (-hr / 20), rel=1e-9)
        assert peak <= 1.0


def test_fixed_scale_preserves_channel_ratios():
    """A percentile normaliser distorts these; a single scalar cannot."""
    x = _noise(5000).reshape(-1, 1) * np.array([[1.0, 0.5, 0.25, 0.125]])
    before = np.sqrt((x ** 2).sum(0))
    after = np.sqrt(((x * fixed_scale(x)) ** 2).sum(0))
    assert np.allclose(before / before[0], after / after[0], rtol=1e-12)


def test_fixed_scale_handles_silence():
    assert fixed_scale(np.zeros((10, 4))) == 1.0


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #
def test_write_refuses_to_clip(tmp_path):
    p = str(tmp_path / "clipped.wav")
    with pytest.raises(ClippingError, match="exceeds full scale"):
        write_wav(p, np.full((100, 4), 1.5), SR)
    assert not os.path.exists(p)


def test_write_refuses_nan(tmp_path):
    with pytest.raises(ClippingError, match="NaN"):
        write_wav(str(tmp_path / "nan.wav"), np.full((100, 4), np.nan), SR)


def test_write_roundtrip_preserves_hoa5(tmp_path):
    x = render_static(_noise(1000), 42.0, -17.0, order=5)
    x = x * fixed_scale(x)
    p = str(tmp_path / "hoa5.wav")
    write_wav(p, x, SR)
    y, sr = sf.read(p, always_2d=True)
    assert sr == SR and y.shape[1] == n_channels(5) == 36
    assert np.allclose(y, x, atol=1e-6)
    ea, ee = doa_from_foa(y)
    assert float(angular_error_deg(42.0, -17.0, ea, ee)) < 1e-5
