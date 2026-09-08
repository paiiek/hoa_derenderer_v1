"""The single authoritative ambisonic convention for this project.

Nothing else in the codebase may define an encode, a decode, an axis permutation,
or a channel ordering. Every consumer imports from here. The previous cycle lost
time because `axis_perm` was *guessed per file* (`0,1,2` / `0,2,1` / `2,1,0` all
appear in spatamb's manifests); this module exists so that never happens again.

Convention (AmbiX, the one AMBISONIC-DML and SPAT Revolution emit)
-----------------------------------------------------------------
* Ordering:      ACN, n = l*(l+1) + m
* Normalisation: SN3D
* Condon-Shortley phase: EXCLUDED (scipy's lpmv includes it; we divide it out)
* Angles:        azimuth counter-clockwise from front (+x), elevation up from
                 the horizontal plane. Both in radians internally, degrees at
                 the API edge where a name ends in `_deg`.
* Cartesian:     x front, y left, z up (right-handed)

Channel map for the first four (the ones people get wrong):
    0 -> W  (l=0)
    1 -> Y  (l=1, m=-1)  ... +y, i.e. LEFT
    2 -> Z  (l=1, m= 0)  ... +z, i.e. UP
    3 -> X  (l=1, m=+1)  ... +x, i.e. FRONT

Verified by `tests/test_conventions.py`: a synthetic source encoded at a known
(az, el) is recovered by `doa_from_foa` to within 1e-6 degrees over a 648-point
grid. If that test fails, this file is wrong -- not the caller.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import lpmv

__all__ = [
    "CONVENTION",
    "n_channels",
    "order_of",
    "acn_index",
    "sh_matrix",
    "encode",
    "doa_from_foa",
    "doa_from_foa_framewise",
    "unit_vector",
    "angles_from_vector",
    "angular_error_deg",
]


@dataclass(frozen=True)
class Convention:
    ordering: str = "acn"
    normalization: str = "sn3d"
    condon_shortley: bool = False
    azimuth_zero: str = "+x (front)"
    azimuth_positive: str = "counter-clockwise (towards +y / left)"
    cartesian: str = "x front, y left, z up"


CONVENTION = Convention()


# --------------------------------------------------------------------------- #
# indexing
# --------------------------------------------------------------------------- #
def n_channels(order: int) -> int:
    """Number of ambisonic channels for a given order. HOA5 -> 36."""
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}")
    return (order + 1) ** 2


def order_of(n_ch: int) -> int:
    """Inverse of :func:`n_channels`; raises if `n_ch` is not a perfect square."""
    o = int(round(math.sqrt(n_ch))) - 1
    if n_channels(o) != n_ch:
        raise ValueError(
            f"{n_ch} channels is not a full ambisonic set "
            f"(expected one of {[n_channels(k) for k in range(6)]})"
        )
    return o


def acn_index(l: int, m: int) -> int:
    """ACN channel index for degree `l`, order `m`."""
    if abs(m) > l:
        raise ValueError(f"|m| must be <= l, got l={l}, m={m}")
    return l * (l + 1) + m


# --------------------------------------------------------------------------- #
# spherical harmonics
# --------------------------------------------------------------------------- #
def _sn3d_norm(l: int, m: int) -> float:
    """SN3D normalisation factor for real SH of degree l, order m."""
    am = abs(m)
    delta = 1.0 if m == 0 else 0.0
    return math.sqrt((2.0 - delta) * math.factorial(l - am) / math.factorial(l + am))


def sh_matrix(az: np.ndarray, el: np.ndarray, order: int) -> np.ndarray:
    """Real SH (ACN/SN3D, no Condon-Shortley) evaluated at directions.

    Parameters
    ----------
    az, el : array_like, radians. Broadcast against each other.
    order  : ambisonic order.

    Returns
    -------
    (..., n_channels(order)) array. Index `acn_index(l, m)` holds Y_l^m.
    """
    az = np.asarray(az, dtype=np.float64)
    el = np.asarray(el, dtype=np.float64)
    az, el = np.broadcast_arrays(az, el)
    sin_el = np.sin(el)

    out = np.empty(az.shape + (n_channels(order),), dtype=np.float64)
    for l in range(order + 1):
        for m in range(-l, l + 1):
            am = abs(m)
            # lpmv includes the Condon-Shortley phase (-1)^m; ambisonics excludes it.
            leg = lpmv(am, l, sin_el) * ((-1.0) ** am)
            azimuthal = np.sin(am * az) if m < 0 else np.cos(am * az)
            out[..., acn_index(l, m)] = _sn3d_norm(l, m) * leg * azimuthal
    return out


def encode(mono: np.ndarray, az: float, el: float, order: int) -> np.ndarray:
    """Encode a mono signal to a static direction. Returns (T, n_channels)."""
    mono = np.asarray(mono, dtype=np.float64).reshape(-1)
    y = sh_matrix(np.float64(az), np.float64(el), order)  # (n_ch,)
    return mono[:, None] * y[None, :]


# --------------------------------------------------------------------------- #
# direction estimation
# --------------------------------------------------------------------------- #
def _wxyz(foa: np.ndarray):
    """Split an ACN-ordered array into W, X, Y, Z (note the reordering)."""
    foa = np.asarray(foa, dtype=np.float64)
    if foa.ndim != 2 or foa.shape[1] < 4:
        raise ValueError(f"expected (T, >=4) ACN array, got shape {foa.shape}")
    return foa[:, 0], foa[:, 3], foa[:, 1], foa[:, 2]  # W, X, Y, Z


def doa_from_foa(foa: np.ndarray) -> tuple[float, float]:
    """Active-intensity DoA over a whole block. Returns (az_deg, el_deg).

    The active intensity vector points *from* the receiver *towards* the source
    for an SN3D/ACN encoding, so no sign flip is applied here. Any sign flip a
    caller thinks it needs is a bug in the caller.
    """
    w, x, y, z = _wxyz(foa)
    ix, iy, iz = float(np.mean(w * x)), float(np.mean(w * y)), float(np.mean(w * z))
    return angles_from_vector(np.array([ix, iy, iz]))


def doa_from_foa_framewise(
    foa: np.ndarray, sr: int, hop: float = 0.02, win: float = 0.04
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame active-intensity DoA.

    Returns (t_sec, az_deg, el_deg). Frames whose W energy is below -60 dB of
    the file peak yield NaN rather than a meaningless direction.
    """
    w, x, y, z = _wxyz(foa)
    n_win = max(1, int(round(win * sr)))
    n_hop = max(1, int(round(hop * sr)))
    n_frames = max(0, 1 + (len(w) - n_win) // n_hop)

    t = np.empty(n_frames)
    azs = np.empty(n_frames)
    els = np.empty(n_frames)
    w_peak = float(np.max(np.abs(w))) if len(w) else 0.0
    floor = (w_peak ** 2) * 1e-6  # -60 dB in power

    for i in range(n_frames):
        s = i * n_hop
        e = s + n_win
        ww = w[s:e]
        t[i] = (s + n_win / 2) / sr
        if float(np.mean(ww ** 2)) < floor:
            azs[i] = els[i] = np.nan
            continue
        v = np.array([np.mean(ww * x[s:e]), np.mean(ww * y[s:e]), np.mean(ww * z[s:e])])
        azs[i], els[i] = angles_from_vector(v)
    return t, azs, els


# --------------------------------------------------------------------------- #
# angle helpers
# --------------------------------------------------------------------------- #
def unit_vector(az_deg: float, el_deg: float) -> np.ndarray:
    """(az, el) in degrees -> unit Cartesian vector (x front, y left, z up)."""
    a, e = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def angles_from_vector(v: np.ndarray) -> tuple[float, float]:
    """Cartesian -> (az_deg, el_deg). Zero vector yields (nan, nan)."""
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n == 0.0 or not np.isfinite(n):
        return float("nan"), float("nan")
    az = math.degrees(math.atan2(v[1], v[0]))
    el = math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
    return az, el


def angular_error_deg(az1, el1, az2, el2) -> np.ndarray:
    """Great-circle angle between two directions, in degrees. Broadcasts."""
    a1, e1, a2, e2 = (np.radians(np.asarray(v, dtype=np.float64))
                      for v in (az1, el1, az2, el2))
    cos_c = (np.sin(e1) * np.sin(e2)
             + np.cos(e1) * np.cos(e2) * np.cos(a1 - a2))
    return np.degrees(np.arccos(np.clip(cos_c, -1.0, 1.0)))
