"""Array non-ideality stress test for the HOA de-rendering evaluation.

Why this file exists
--------------------
The corpus is *rendered*: real production stems at their authored levels, but the
sound field is synthesised by an encoder. A rendered fifth-order field has no
sensor noise, no per-capsule gain/phase mismatch, no order truncation and no true
diffuse component -- exactly the conditions a subspace DoA estimator (MUSIC) is
most flattered by. A reviewer is therefore entitled to ask whether the paper's
two signs -- classical narrowband MUSIC beating the learned head, and the soft
association weight beating the hard gate -- are artefacts of a clean field.

This module answers that by *degrading the observed mixture* before any front
end sees it, identically for every arm in a run. The references (`dry` stems and
the ground-truth trajectories) are never touched: the degradation models the
measurement chain, not the source.

Signal chain (the order is physical, and is the order applied)
--------------------------------------------------------------
1. **diffuse**   a spatially isotropic component is part of the *field*, so it is
                 added first, at a stated diffuse-to-direct ratio (DDR).
2. **truncate**  a cheaper array captures fewer spherical-harmonic orders. Higher
                 orders are zeroed (shape is preserved so the rest of the
                 pipeline is untouched -- a 3rd-order array feeding a 36-channel
                 container).
3. **mismatch**  per-channel gain and phase error from imperfect capsules and an
                 imperfect encoding matrix: channel c is scaled by 10^(g_c/20)
                 and given a constant broadband phase rotation phi_c.
4. **noise**     sensor/self noise, independent per channel, spatially white,
                 at a stated SNR relative to the omni (W) channel.

Conventions: AmbiX (ACN/SN3D) as fixed by :mod:`spatial.conventions`. Under SN3D
an isotropic diffuse field has per-channel power P_l = P_W / (2l+1); the analytic
diffuse generator uses exactly that, and `tests/test_degrade.py` checks it against
an explicit sum of random-direction plane waves.

Everything is seeded per window (a fixed base seed combined with the window
index), so a rerun of the same condition is bit-reproducible, and the *same*
realisation is applied to every arm of a run.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from .conventions import n_channels, order_of, sh_matrix

__all__ = ["DegradeSpec", "parse_degrade", "degrade_hoa", "isotropic_diffuse"]


# --------------------------------------------------------------------------- #
# spec
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DegradeSpec:
    """One degradation condition. All-default == identity."""

    snr_db: Optional[float] = None       # sensor noise, dB re. omni channel
    gain_db: float = 0.0                 # per-channel gain sigma, dB
    phase_deg: float = 0.0               # per-channel phase sigma, degrees
    order: Optional[int] = None          # truncate to this ambisonic order
    ddr_db: Optional[float] = None       # diffuse-to-direct ratio, dB
    diffuse_mode: str = "analytic"       # "analytic" | "planewave"
    n_planewave: int = 128               # directions when diffuse_mode="planewave"
    seed: int = 0                        # base seed
    name: str = "clean"

    @property
    def is_identity(self) -> bool:
        return (self.snr_db is None and self.ddr_db is None
                and self.order is None
                and self.gain_db == 0.0 and self.phase_deg == 0.0)


def parse_degrade(s: Optional[str], seed: int = 0) -> DegradeSpec:
    """Parse a ``--degrade`` string: comma-separated ``key=value`` pairs.

    Examples
    --------
    ``snr=20``                       sensor noise only
    ``gain=1,phase=10``              per-channel mismatch only
    ``ddr=0``                        isotropic diffuse at 0 dB DDR
    ``order=3``                      3rd-order array
    ``snr=20,gain=1,phase=10,order=3,ddr=-10``   the combined EM32-like condition

    ``None``, ``""`` or ``"none"``/``"clean"`` give the identity spec.
    """
    if s is None or s.strip() == "" or s.strip().lower() in ("none", "clean"):
        return DegradeSpec(seed=seed, name="clean")
    spec = DegradeSpec(seed=seed, name=s.strip())
    keys = {"snr": "snr_db", "gain": "gain_db", "phase": "phase_deg",
            "order": "order", "ddr": "ddr_db", "diffuse": "diffuse_mode",
            "npw": "n_planewave", "seed": "seed"}
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"--degrade token {tok!r} is not key=value")
        k, v = tok.split("=", 1)
        k, v = k.strip().lower(), v.strip()
        if k not in keys:
            raise ValueError(f"unknown --degrade key {k!r}; "
                             f"known: {sorted(keys)}")
        field = keys[k]
        if field in ("order", "n_planewave", "seed"):
            val: object = int(v)
        elif field == "diffuse_mode":
            if v not in ("analytic", "planewave"):
                raise ValueError(f"diffuse mode {v!r} not analytic|planewave")
            val = v
        else:
            val = float(v)
        spec = replace(spec, **{field: val})
    if spec.order is not None and spec.order < 0:
        raise ValueError("order must be >= 0")
    if spec.gain_db < 0 or spec.phase_deg < 0:
        raise ValueError("gain/phase sigmas must be >= 0")
    return spec


# --------------------------------------------------------------------------- #
# pieces
# --------------------------------------------------------------------------- #
def _fib_directions(n: int) -> np.ndarray:
    """`n` near-uniform directions on the sphere (Fibonacci lattice).

    Returns (n, 2) array of (azimuth, elevation) in radians, project convention.
    """
    i = np.arange(n, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * i / n                      # sin(elevation)
    el = np.arcsin(np.clip(z, -1.0, 1.0))
    az = (np.pi * (1.0 + 5.0 ** 0.5) * i) % (2.0 * np.pi)
    return np.stack([az, el], axis=1)


def isotropic_diffuse(n_samp: int, n_ch: int, rng: np.random.Generator,
                      mode: str = "analytic", n_pw: int = 128) -> np.ndarray:
    """Unit-omni-power isotropic diffuse field, (n_samp, n_ch), SN3D/ACN.

    The returned field has ``E[w^2] == 1`` on channel 0 up to sampling error;
    the caller scales it to the requested DDR.

    ``analytic``  independent white noise per channel with per-order variance
                  1/(2l+1), which is the exact second-order statistic of an
                  isotropic field under SN3D.
    ``planewave`` an explicit sum of `n_pw` uncorrelated white plane waves on a
                  Fibonacci lattice -- slower, but assumes nothing.
    """
    order = order_of(n_ch)
    if mode == "analytic":
        ls = np.concatenate([np.full(2 * ln + 1, ln) for ln in range(order + 1)])
        sd = 1.0 / np.sqrt(2.0 * ls + 1.0)
        return (rng.standard_normal((n_samp, n_ch)) * sd[None, :]).astype(np.float64)
    if mode != "planewave":
        raise ValueError(f"diffuse mode {mode!r} not analytic|planewave")
    ang = _fib_directions(n_pw)
    y = sh_matrix(ang[:, 0], ang[:, 1], order)        # (n_pw, n_ch)
    src = rng.standard_normal((n_samp, n_pw)) / np.sqrt(n_pw)
    return (src @ y).astype(np.float64)


def _apply_mismatch(x: np.ndarray, g_db: np.ndarray,
                    phi_rad: np.ndarray) -> np.ndarray:
    """Per-channel gain + constant broadband phase rotation.

    A constant phase rotation of a real signal is
    ``cos(phi) * x - sin(phi) * H{x}`` with H the Hilbert transform; it is
    applied in the frequency domain, which is where the array-processing
    literature states the gain/phase-mismatch model.
    """
    n = x.shape[0]
    X = np.fft.rfft(x, axis=0)
    gain = 10.0 ** (g_db / 20.0)
    rot = gain * np.exp(1j * phi_rad)
    X = X * rot[None, :]
    # DC and (for even n) Nyquist must stay real, or the inverse transform
    # silently drops the imaginary part and the applied phase is not the
    # requested one at those bins.
    X[0, :] = X[0, :].real
    if n % 2 == 0:
        X[-1, :] = X[-1, :].real
    return np.fft.irfft(X, n=n, axis=0)


# --------------------------------------------------------------------------- #
# the entry point
# --------------------------------------------------------------------------- #
def degrade_hoa(mix: np.ndarray, spec: DegradeSpec,
                window: int = 0) -> np.ndarray:
    """Apply `spec` to an (n_samp, n_ch) HOA mixture. Identity when `spec` is.

    `window` indexes the mixture within a run; it is folded into the seed so
    every window gets its own realisation while the run stays reproducible.
    """
    if mix.ndim != 2:
        raise ValueError(f"mix must be (n_samp, n_ch), got {mix.shape}")
    if spec.is_identity:
        return mix
    n_ch = mix.shape[1]
    order_of(n_ch)                                   # validates the channel count
    rng = np.random.default_rng([spec.seed, window])
    x = np.asarray(mix, dtype=np.float64)
    w_pow = float(np.mean(x[:, 0] ** 2))

    # 1. diffuse component (part of the field)
    if spec.ddr_db is not None:
        d = isotropic_diffuse(x.shape[0], n_ch, rng,
                              mode=spec.diffuse_mode, n_pw=spec.n_planewave)
        d_pow = float(np.mean(d[:, 0] ** 2))
        if w_pow > 0.0 and d_pow > 0.0:
            x = x + d * np.sqrt(w_pow * 10.0 ** (spec.ddr_db / 10.0) / d_pow)

    # 2. order truncation (a cheaper array); shape preserved
    if spec.order is not None:
        keep = n_channels(spec.order)
        if keep < n_ch:
            x = x.copy()
            x[:, keep:] = 0.0

    # 3. per-channel gain / phase mismatch, drawn once per window
    if spec.gain_db > 0.0 or spec.phase_deg > 0.0:
        g = rng.normal(0.0, spec.gain_db, size=n_ch) if spec.gain_db > 0 \
            else np.zeros(n_ch)
        p = rng.normal(0.0, np.deg2rad(spec.phase_deg), size=n_ch) \
            if spec.phase_deg > 0 else np.zeros(n_ch)
        x = _apply_mismatch(x, g, p)

    # 4. sensor noise, spatially white, SNR re. the omni channel of the field
    #    as it stands at the sensor (i.e. after 1-3)
    if spec.snr_db is not None:
        sig = float(np.mean(x[:, 0] ** 2))
        if sig > 0.0:
            sd = np.sqrt(sig * 10.0 ** (-spec.snr_db / 10.0))
            x = x + rng.standard_normal(x.shape) * sd

    # re-apply the truncation mask: a 3rd-order array emits nothing at all in
    # the higher channels, sensor noise included. Leaving noise-only channels
    # above the array's order would be a container artefact, not a measurement,
    # and would hand the subspace estimator a rank it never sees in practice.
    if spec.order is not None:
        keep = n_channels(spec.order)
        if keep < n_ch:
            x[:, keep:] = 0.0

    return x.astype(mix.dtype, copy=False)
