"""Trajectory loading and resampling, including on the real captured CSVs."""
from __future__ import annotations

import glob
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spatial.conventions import angular_error_deg  # noqa: E402
from spatial.trajectory import (  # noqa: E402
    Trajectory, load_osc_csv, resample, to_angles,
)

CAPTURES = "/home/seung/amb_dataset/logs/pre_processed"
real_files = sorted(glob.glob(os.path.join(CAPTURES, "*", "*.csv")))
needs_captures = pytest.mark.skipif(not real_files, reason="captured CSVs not present")


def _write(tmp_path, rows, name="t.csv"):
    p = tmp_path / name
    with open(p, "w") as fh:
        fh.write("Address,Arguments,Play Time\n")
        for addr, args, t in rows:
            fh.write(f'{addr},"{args}",{t}\n')
    return str(p)


# --------------------------------------------------------------------------- #
# dataclass invariants
# --------------------------------------------------------------------------- #
def test_rejects_non_monotonic_time():
    with pytest.raises(ValueError, match="strictly increasing"):
        Trajectory(t=[0.0, 0.2, 0.1], xyz=np.zeros((3, 3)), source_id=1)


def test_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        Trajectory(t=[0.0, 1.0], xyz=np.zeros((3, 3)), source_id=1)


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def test_parses_xyz_and_mute(tmp_path):
    p = _write(tmp_path, [
        ("/source/3/xyz", "(1.0, 2.0, 3.0)", 0.0),
        ("/source/3/mute", "(1,)", 0.5),
        ("/source/3/xyz", "(4.0, 5.0, 6.0)", 1.0),
    ])
    tr = load_osc_csv(p)
    assert tr.source_id == 3
    assert len(tr) == 2
    assert tr.mutes == [(0.5, 1)]
    assert tr.duration == pytest.approx(1.0)


def test_rejects_multi_source_file(tmp_path):
    p = _write(tmp_path, [
        ("/source/1/xyz", "(0.0, 0.0, 0.0)", 0.0),
        ("/source/2/xyz", "(1.0, 0.0, 0.0)", 0.1),
    ])
    with pytest.raises(ValueError, match="exactly one source"):
        load_osc_csv(p)


def test_duplicate_timestamps_keep_last(tmp_path):
    p = _write(tmp_path, [
        ("/source/1/xyz", "(1.0, 0.0, 0.0)", 0.0),
        ("/source/1/xyz", "(9.0, 9.0, 9.0)", 0.0),
        ("/source/1/xyz", "(2.0, 0.0, 0.0)", 1.0),
    ])
    tr = load_osc_csv(p)
    assert len(tr) == 2
    assert np.all(np.diff(tr.t) > 0)


# --------------------------------------------------------------------------- #
# resampling
# --------------------------------------------------------------------------- #
def test_resample_recovers_a_straight_line():
    """Linear motion must be reproduced exactly by linear interpolation."""
    t = np.array([0.0, 0.4, 1.0, 2.0])
    xyz = np.stack([t, 2 * t, -t], axis=1)
    tr = Trajectory(t=t, xyz=xyz, source_id=1)
    # this fixture contains a 1.0 s gap on purpose; allow it so we test the
    # interpolation itself rather than the hole policy (covered separately)
    tq, out = resample(tr, fps=50.0, max_gap_s=1.5)
    assert np.allclose(out[:, 0], tq, atol=1e-12)
    assert np.allclose(out[:, 1], 2 * tq, atol=1e-12)
    assert np.allclose(out[:, 2], -tq, atol=1e-12)


def test_long_gaps_become_nan_not_invented_motion():
    """A 2.3 s hole -- which the real captures contain -- must not be bridged."""
    t = np.array([0.0, 0.1, 2.4, 2.5])
    xyz = np.array([[1, 0, 0], [1, 0, 0], [-1, 0, 0], [-1, 0, 0]], dtype=float)
    tr = Trajectory(t=t, xyz=xyz, source_id=1)
    tq, out = resample(tr, fps=10.0, max_gap_s=0.5)
    hole = (tq > 0.1) & (tq < 2.4)
    assert np.isnan(out[hole]).all(), "interpolated across a 2.3 s gap"
    assert np.isfinite(out[tq <= 0.1]).all()
    assert np.isfinite(out[tq >= 2.4]).all()


def test_short_gaps_are_interpolated():
    t = np.array([0.0, 0.3])
    xyz = np.array([[0, 0, 0], [3, 0, 0]], dtype=float)
    tr = Trajectory(t=t, xyz=xyz, source_id=1)
    tq, out = resample(tr, fps=100.0, max_gap_s=0.5)
    assert np.isfinite(out).all()
    assert out[-1, 0] == pytest.approx(3.0, abs=1e-9)


def test_resample_rejects_bad_fps():
    tr = Trajectory(t=[0.0, 1.0], xyz=np.zeros((2, 3)), source_id=1)
    with pytest.raises(ValueError):
        resample(tr, fps=0)


# --------------------------------------------------------------------------- #
# angles
# --------------------------------------------------------------------------- #
def test_to_angles_matches_conventions():
    xyz = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]], dtype=float)
    az, el, d = to_angles(xyz)
    assert az[0] == pytest.approx(0.0) and el[0] == pytest.approx(0.0)   # front
    assert az[1] == pytest.approx(90.0)                                   # left
    assert el[2] == pytest.approx(90.0)                                   # up
    assert abs(az[3]) == pytest.approx(180.0)                             # back
    assert np.allclose(d, 1.0)


def test_origin_has_no_direction():
    az, el, d = to_angles(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    assert math.isnan(az[0]) and math.isnan(el[0]), "origin must not report a direction"
    assert d[0] == pytest.approx(0.0)
    assert np.isfinite(az[1])


def test_nan_positions_propagate():
    az, el, d = to_angles(np.array([[np.nan, np.nan, np.nan], [1.0, 0.0, 0.0]]))
    assert math.isnan(az[0]) and math.isnan(d[0])
    assert np.isfinite(az[1])


# --------------------------------------------------------------------------- #
# the real captures
# --------------------------------------------------------------------------- #
@needs_captures
def test_every_captured_file_loads():
    """All 120 captures parse, each holding exactly one source."""
    assert len(real_files) == 120, f"expected 120 captures, found {len(real_files)}"
    for f in real_files:
        tr = load_osc_csv(f)
        assert len(tr) > 0
        assert np.all(np.diff(tr.t) > 0)


@needs_captures
def test_captured_sampling_is_irregular_as_documented():
    """Guards the claim in the docstring: median ~10 fps, with gaps over 2 s."""
    dts = []
    worst_gap = 0.0
    for f in real_files:
        tr = load_osc_csv(f)
        d = np.diff(tr.t)
        dts.append(np.median(d))
        worst_gap = max(worst_gap, float(d.max()))
    assert 0.09 < float(np.median(dts)) < 0.11, "capture rate is no longer ~10 fps"
    assert worst_gap > 2.0, "documented multi-second gaps have disappeared"


@needs_captures
def test_resampling_captures_leaves_direction_continuous():
    """Where the resampled path is defined, consecutive directions move smoothly."""
    for f in real_files[:12]:
        tr = load_osc_csv(f)
        _, xyz = resample(tr, fps=50.0)
        az, el, _ = to_angles(xyz)
        ok = np.isfinite(az)
        idx = np.flatnonzero(ok[:-1] & ok[1:])
        if len(idx) < 10:
            continue
        step = angular_error_deg(az[idx], el[idx], az[idx + 1], el[idx + 1])
        # 50 fps between real 10 fps updates: steps must be small almost everywhere
        assert np.percentile(step, 99) < 45.0, f"{f}: direction jumps {np.percentile(step,99):.1f} deg"
