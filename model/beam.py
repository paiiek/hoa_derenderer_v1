"""Trajectory-steered ambisonic beamforming, in torch, differentiable.

This is the bridge between the measured floors and the model. `separation_floor.md`
read a stem out of the mixture by steering a matched-filter SH beam at a source's
direction; the same operation lives here so the network can be a *post-filter on
that readout* rather than a separate system. That makes the gate exact: with a
unit mask the model reproduces the classical floor, so any reported number is an
improvement over it and not a different measurement.

The convention is NOT redefined here. `spatial.conventions.sh_matrix` stays the
single authority; this module only ports its evaluation to torch tensors, and a
test asserts the two agree.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from spatial.conventions import sh_matrix


def sh_matrix_torch(az_rad: torch.Tensor, el_rad: torch.Tensor, order: int) -> torch.Tensor:
    """Real SH (ACN/SN3D, no Condon-Shortley), evaluated in torch and DIFFERENTIABLE.

    The numpy `steering` below is differentiable with respect to the signal but
    NOT with respect to the direction -- it detaches to call scipy. That is fine
    for a separator conditioned on a fixed trajectory and fatal for training a
    trajectory head jointly with it, which is what this exists for: no gradient
    reaches the head through the beam otherwise.

    `spatial.conventions.sh_matrix` stays the single authority for the convention;
    this is a port, and `tests/test_beam.py` asserts the two agree to 1e-6. The
    associated Legendre recursion here omits the Condon-Shortley phase directly
    rather than multiplying it back out, which is what the authority does via
    `lpmv(...) * (-1)**m`.

    The (1-x^2)^(m/2) factor has an infinite derivative at the poles, so `el` is
    clamped a hair inside them -- a source exactly overhead would otherwise return
    a NaN gradient rather than a large one.
    """
    x = torch.sin(el_rad.clamp(-math.pi / 2 + 1e-6, math.pi / 2 - 1e-6))
    s = torch.sqrt((1.0 - x * x).clamp_min(1e-12))          # sin(polar angle)

    # P[l][m] for m >= 0, built by the standard two-term recursion
    p = {}
    p[(0, 0)] = torch.ones_like(x)
    for m in range(1, order + 1):
        # P_m^m = (2m-1)!! * s^m   -- no (-1)^m: the convention excludes it
        p[(m, m)] = p[(m - 1, m - 1)] * s * (2 * m - 1)
    for m in range(order + 1):
        if m + 1 <= order:
            p[(m + 1, m)] = x * (2 * m + 1) * p[(m, m)]
        for l in range(m + 2, order + 1):
            p[(l, m)] = ((2 * l - 1) * x * p[(l - 1, m)]
                         - (l + m - 1) * p[(l - 2, m)]) / (l - m)

    cols = []
    for l in range(order + 1):
        for m in range(-l, l + 1):
            am = abs(m)
            azimuthal = torch.sin(am * az_rad) if m < 0 else torch.cos(am * az_rad)
            cols.append(_sn3d(l, m) * p[(l, am)] * azimuthal)
    return torch.stack(cols, dim=-1)


def _sn3d(l: int, m: int) -> float:
    am = abs(m)
    delta = 1.0 if m == 0 else 0.0
    return math.sqrt((2.0 - delta) * math.factorial(l - am) / math.factorial(l + am))


def steering_torch(az_deg: torch.Tensor, el_deg: torch.Tensor, order: int) -> torch.Tensor:
    """`steering`, but the gradient reaches the directions.

    NaN handling differs in one way that matters: the numpy path returns a zero
    vector for an undefined direction, and here a NaN would poison the gradient of
    every parameter upstream, so NaNs are replaced before evaluation and the
    corresponding rows zeroed after.
    """
    ok = torch.isfinite(az_deg) & torch.isfinite(el_deg)
    a = torch.deg2rad(torch.nan_to_num(az_deg))
    e = torch.deg2rad(torch.nan_to_num(el_deg))
    y = sh_matrix_torch(a, e, order)
    y = y / y.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return y * ok.unsqueeze(-1)


def steering(az_deg: torch.Tensor, el_deg: torch.Tensor, order: int) -> torch.Tensor:
    """Unit-norm SH steering vectors for directions given per (batch, frame).

    Returns (..., n_ch). NaN directions -- an undefined trajectory segment --
    yield an all-zero vector, so a hole steers at nothing rather than at north.

    NOT differentiable with respect to the directions -- it detaches to call
    scipy. Use `steering_torch` when a gradient has to reach the trajectory.
    """
    shape = az_deg.shape
    a = az_deg.reshape(-1).detach().cpu().numpy()
    e = el_deg.reshape(-1).detach().cpu().numpy()
    ok = np.isfinite(a) & np.isfinite(e)
    y = np.zeros((len(a), (order + 1) ** 2), dtype=np.float64)
    if ok.any():
        y[ok] = sh_matrix(np.radians(a[ok]), np.radians(e[ok]), order)
    n = np.linalg.norm(y, axis=1, keepdims=True)
    n[n == 0] = 1.0
    y = y / n
    return torch.from_numpy(y).to(az_deg.device, torch.float32).reshape(*shape, -1)


def steer_stft(X: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Apply per-frame steering to a multichannel STFT.

    X: (B, C, F, T) complex. w: (B, T, C) real. Returns (B, F, T) complex.

    Ambisonic matched-filter beamforming is frequency-independent -- the weights
    are the SH gains of the look direction -- so one weight vector per frame is
    the whole operation, and a moving source is handled by the weights moving.
    """
    return torch.einsum("bcft,btc->bft", X, w.to(X.dtype))
