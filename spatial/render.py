"""Rendering: dry mono + trajectory -> ambisonic signal, and the mixdown.

This is the forward model the de-rendering task inverts, so it doubles as the
synthetic-training-data generator.

Two rules exist because the previous corpus violated both (see
`../DATA_AUDIT_20260804.md`):

1. **Never normalise to a percentile.** `spatamb`'s renders were scaled so that
   p95(|x|) hit full scale, which saturates ~4-5% of samples by construction.
   Here, normalisation is a single fixed factor derived from the true peak with
   explicit headroom, and `write_wav` refuses to write a clipped file at all.
2. **Never invent a direction.** Frames whose control direction is NaN (a hole
   in the capture, or a source at the origin) render as silence, not as a guess.

Gain smoothing: SH gains are evaluated at the control rate and interpolated
linearly per sample. Stepping them at control-rate boundaries would put a
discontinuity in every channel at every update -- audible as zipper noise, and
a spurious wideband cue the de-renderer could learn instead of the real one.
"""
from __future__ import annotations

import math

import numpy as np
import soundfile as sf

from .conventions import n_channels, sh_matrix

__all__ = [
    "render_moving",
    "render_static",
    "mix",
    "fixed_scale",
    "write_wav",
    "ClippingError",
]

DEFAULT_HEADROOM_DB = 3.0


class ClippingError(RuntimeError):
    """Raised rather than silently writing a saturated file."""


def _control_to_sample_gains(y_ctrl: np.ndarray, t_ctrl: np.ndarray, n: int, sr: int) -> np.ndarray:
    """Linearly interpolate control-rate SH gains up to sample rate. (n, n_ch)."""
    t_samp = np.arange(n) / sr
    out = np.empty((n, y_ctrl.shape[1]), dtype=np.float64)
    for c in range(y_ctrl.shape[1]):
        out[:, c] = np.interp(t_samp, t_ctrl, y_ctrl[:, c], left=np.nan, right=np.nan)
    return out


def render_moving(
    mono: np.ndarray,
    az_deg: np.ndarray,
    el_deg: np.ndarray,
    t_ctrl: np.ndarray,
    sr: int,
    order: int,
    dist: np.ndarray | None = None,
    ref_dist: float = 1.0,
) -> np.ndarray:
    """Encode `mono` along a moving direction. Returns (len(mono), n_channels(order)).

    Parameters
    ----------
    az_deg, el_deg : control-rate direction, degrees. NaN entries mean "unknown";
        every sample that depends on one renders as silence.
    t_ctrl : control-point times in seconds, same length as the angles.
    dist : optional control-rate distance; applied as `ref_dist / max(dist, ref_dist)`
        so a source never gains more than unity by approaching the origin.
    """
    mono = np.asarray(mono, dtype=np.float64).reshape(-1)
    az_deg = np.asarray(az_deg, dtype=np.float64)
    el_deg = np.asarray(el_deg, dtype=np.float64)
    t_ctrl = np.asarray(t_ctrl, dtype=np.float64)
    if not (len(az_deg) == len(el_deg) == len(t_ctrl)):
        raise ValueError("az, el and t_ctrl must be the same length")
    if len(t_ctrl) < 2:
        raise ValueError("need at least two control points; use render_static instead")
    if np.any(np.diff(t_ctrl) <= 0):
        raise ValueError("t_ctrl must be strictly increasing")

    n_ch = n_channels(order)
    y = np.full((len(t_ctrl), n_ch), np.nan)
    defined = np.isfinite(az_deg) & np.isfinite(el_deg)
    if defined.any():
        y[defined] = sh_matrix(
            np.radians(az_deg[defined]), np.radians(el_deg[defined]), order
        )

    if dist is not None:
        dist = np.asarray(dist, dtype=np.float64)
        if len(dist) != len(t_ctrl):
            raise ValueError("dist must match the control grid")
        with np.errstate(invalid="ignore"):
            g = ref_dist / np.maximum(dist, ref_dist)
        y = y * g[:, None]

    gains = _control_to_sample_gains(y, t_ctrl, len(mono), sr)
    out = mono[:, None] * gains
    # anything that depended on an undefined direction becomes silence, not a guess
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def render_static(mono: np.ndarray, az_deg: float, el_deg: float, order: int) -> np.ndarray:
    """Encode to a fixed direction."""
    mono = np.asarray(mono, dtype=np.float64).reshape(-1)
    y = sh_matrix(math.radians(az_deg), math.radians(el_deg), order)
    return mono[:, None] * y[None, :]


def mix(sources: list[np.ndarray]) -> np.ndarray:
    """Sum ambisonic signals of equal shape."""
    if not sources:
        raise ValueError("nothing to mix")
    shapes = {s.shape for s in sources}
    if len(shapes) != 1:
        raise ValueError(f"all sources must share a shape, got {sorted(shapes)}")
    return np.sum(np.stack(sources, axis=0), axis=0)


def fixed_scale(x: np.ndarray, headroom_db: float = DEFAULT_HEADROOM_DB) -> float:
    """The one scalar that brings `x` to full scale minus `headroom_db`.

    A single number applied to every channel: it cannot clip, and it cannot
    change the inter-channel ratios that carry the spatial information.
    """
    if headroom_db < 0:
        raise ValueError("headroom must be >= 0 dB")
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak == 0.0:
        return 1.0
    return (10.0 ** (-headroom_db / 20.0)) / peak


def write_wav(path: str, x: np.ndarray, sr: int, subtype: str = "FLOAT") -> None:
    """Write, refusing to produce a clipped file.

    `spatamb`'s renders are 4% saturated because nothing checked. This checks.
    """
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ClippingError(f"{path}: signal contains NaN or Inf")
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1.0:
        raise ClippingError(
            f"{path}: peak {peak:.4f} exceeds full scale; apply fixed_scale() first"
        )
    sf.write(path, x, sr, subtype=subtype)
