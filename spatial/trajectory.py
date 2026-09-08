"""AMBISONIC-DML trajectory handling: raw OSC capture -> uniform (az, el, dist).

Measured facts about the on-disk captures (`~/amb_dataset/logs/pre_processed/`,
120 files, 216,393 xyz events -- see `docs/20_data/TRAJECTORY.md`):

* Exactly **one source per file**. These are single-source trajectories, not scenes.
* Only two OSC addresses appear: `/source/N/xyz` (3 args) and `/source/N/mute` (1 arg).
* Sampling is **irregular**: median dt 0.100 s (10 fps), but dt ranges 0.040 s .. 2.338 s.
  The dataset paper's "50 fps" describes a resampled product, not the capture.
* z is non-zero in 57% of events; horizontal radius is 0 for some events, which makes
  the direction genuinely undefined there.

So the resampler must not paper over holes: gaps longer than `max_gap_s` become NaN
rather than a straight line invented across two seconds of missing data.

Coordinate mapping
------------------
The capture's axes are documented by `OSC_TO_ENGINE`. This mapping is an ASSUMPTION
until it is checked against the rendered HOA5 audio -- `tools/validate_trajectory_axes.py`
does exactly that by comparing the trajectory-derived direction against the direction
measured from the audio. Until that runs, treat the mapping as provisional; everything
else in this module is independent of it.
"""
from __future__ import annotations

import ast
import csv
import math
import os
from dataclasses import dataclass, field

import numpy as np

from .conventions import angles_from_vector

__all__ = ["Trajectory", "OSC_TO_ENGINE", "load_osc_csv", "resample", "to_angles"]

# (axis_permutation, signs) taking captured OSC xyz -> engine (x front, y left, z up).
# Provisional; see module docstring.
OSC_TO_ENGINE: tuple[tuple[int, int, int], tuple[float, float, float]] = ((1, 0, 2), (1.0, -1.0, 1.0))

MAX_GAP_S = 0.5  # longer holes are not interpolated across


@dataclass
class Trajectory:
    """A single source's captured path."""

    t: np.ndarray              # (N,) seconds, strictly increasing
    xyz: np.ndarray            # (N, 3) engine frame: x front, y left, z up
    source_id: int
    path: str = ""
    mutes: list[tuple[float, int]] = field(default_factory=list)

    def __post_init__(self):
        self.t = np.asarray(self.t, dtype=np.float64)
        self.xyz = np.asarray(self.xyz, dtype=np.float64)
        if self.xyz.shape[0] != self.t.shape[0]:
            raise ValueError(f"t has {self.t.shape[0]} rows, xyz has {self.xyz.shape[0]}")
        if self.xyz.ndim != 2 or self.xyz.shape[1] != 3:
            raise ValueError(f"xyz must be (N, 3), got {self.xyz.shape}")
        if np.any(np.diff(self.t) <= 0):
            raise ValueError("timestamps must be strictly increasing")

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0]) if len(self.t) else 0.0

    @property
    def max_gap(self) -> float:
        return float(np.max(np.diff(self.t))) if len(self.t) > 1 else 0.0

    def __len__(self) -> int:
        return int(self.t.shape[0])


def _apply_axes(raw: np.ndarray) -> np.ndarray:
    perm, sign = OSC_TO_ENGINE
    return raw[:, list(perm)] * np.asarray(sign)


def load_osc_csv(path: str) -> Trajectory:
    """Parse one captured CSV. Raises if it holds more than one source."""
    ts: list[float] = []
    xyz: list[tuple[float, float, float]] = []
    mutes: list[tuple[float, int]] = []
    source_ids: set[int] = set()

    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            addr = row["Address"]
            parts = addr.strip("/").split("/")
            if len(parts) < 3 or parts[0] != "source":
                raise ValueError(f"{path}: unexpected OSC address {addr!r}")
            sid, verb = int(parts[1]), parts[2]
            source_ids.add(sid)
            val = ast.literal_eval(row["Arguments"])
            t = float(row["Play Time"])
            if verb == "xyz":
                if len(val) != 3:
                    raise ValueError(f"{path}: xyz with {len(val)} args at t={t}")
                ts.append(t)
                xyz.append(tuple(float(v) for v in val))
            elif verb == "mute":
                mutes.append((t, int(val[0] if isinstance(val, tuple) else val)))
            else:
                raise ValueError(f"{path}: unhandled OSC verb {verb!r}")

    if len(source_ids) != 1:
        raise ValueError(f"{path}: expected exactly one source, found {sorted(source_ids)}")
    if not ts:
        raise ValueError(f"{path}: no xyz events")

    t_arr = np.asarray(ts, dtype=np.float64)
    order = np.argsort(t_arr, kind="stable")
    t_arr = t_arr[order]
    xyz_arr = np.asarray(xyz, dtype=np.float64)[order]

    # duplicate timestamps: keep the last value written at that instant
    keep = np.ones(len(t_arr), dtype=bool)
    keep[:-1] = np.diff(t_arr) > 0
    t_arr, xyz_arr = t_arr[keep], xyz_arr[keep]

    return Trajectory(
        t=t_arr,
        xyz=_apply_axes(xyz_arr),
        source_id=source_ids.pop(),
        path=os.path.abspath(path),
        mutes=sorted(mutes),
    )


def resample(
    traj: Trajectory,
    fps: float,
    duration: float | None = None,
    max_gap_s: float = MAX_GAP_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample onto a uniform grid. Returns (t_uniform, xyz) with NaN across holes.

    Interpolation is linear in Cartesian space, which is what a renderer that
    receives discrete position updates actually does between updates.

    Samples that fall inside a gap longer than `max_gap_s`, or outside the
    captured span, are NaN -- callers must decide what to do rather than being
    handed invented motion.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    span = traj.duration if duration is None else float(duration)
    n = int(math.floor(span * fps)) + 1
    tq = traj.t[0] + np.arange(n) / fps

    out = np.empty((n, 3), dtype=np.float64)
    for k in range(3):
        out[:, k] = np.interp(tq, traj.t, traj.xyz[:, k], left=np.nan, right=np.nan)

    # blank out anything landing in an over-long hole
    gaps = np.diff(traj.t)
    for i in np.flatnonzero(gaps > max_gap_s):
        inside = (tq > traj.t[i]) & (tq < traj.t[i + 1])
        out[inside] = np.nan
    out[(tq < traj.t[0]) | (tq > traj.t[-1])] = np.nan
    return tq, out


def to_angles(xyz: np.ndarray, min_radius: float = 1e-6):
    """(N, 3) -> (az_deg, el_deg, dist). Direction is NaN at the origin.

    A source at radius 0 has no direction; reporting one would be a fabrication.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"expected (N, 3), got {xyz.shape}")
    dist = np.linalg.norm(xyz, axis=1)
    az = np.full(len(xyz), np.nan)
    el = np.full(len(xyz), np.nan)
    ok = np.isfinite(dist) & (dist >= min_radius)
    for i in np.flatnonzero(ok):
        az[i], el[i] = angles_from_vector(xyz[i])
    dist = np.where(np.isfinite(dist), dist, np.nan)
    return az, el, dist
