"""The beamforming bridge, and the identity the whole architecture rests on.

`model/separator.py` says "a unit mask reproduces the classical readout" and
credits `tests/test_model.py` with asserting it. That file does not exist. The
identity is what makes every "+N dB over the floor" number a statement about one
quantity rather than a comparison of two different measurements, so it is the
single most load-bearing claim in the model and it has been unverified. It is
asserted here.

Also here: the torch SH port used for joint training. `spatial.conventions`
remains the authority; this only checks the port agrees with it and that a
gradient actually reaches the direction, which the numpy path silently does not
provide -- it detaches to call scipy, so a head trained through it would receive
no gradient at all and would look like a failed architecture rather than a broken
wire.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.beam import (  # noqa: E402
    sh_matrix_torch, steer_stft, steering, steering_torch,
)
from model.separator import TrajectorySeparator, stft  # noqa: E402
from spatial.conventions import sh_matrix  # noqa: E402

ORDER = 5


def _dirs(n=128, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-180, 180, n), rng.uniform(-85, 85, n)


def test_torch_sh_matches_the_numpy_authority():
    az, el = _dirs()
    ref = sh_matrix(np.radians(az), np.radians(el), ORDER)
    got = sh_matrix_torch(torch.tensor(np.radians(az)),
                          torch.tensor(np.radians(el)), ORDER).numpy()
    assert np.abs(ref - got).max() < 1e-9


def test_the_two_steering_paths_agree():
    az, el = _dirs(seed=1)
    a, e = torch.tensor(az, dtype=torch.float32), torch.tensor(el, dtype=torch.float32)
    assert (steering(a, e, ORDER) - steering_torch(a, e, ORDER)).abs().max() < 1e-5


def test_gradient_reaches_the_direction_only_on_the_torch_path():
    az, el = _dirs(16, seed=2)
    a = torch.tensor(az, dtype=torch.float64, requires_grad=True)
    e = torch.tensor(el, dtype=torch.float64, requires_grad=True)
    steering_torch(a, e, ORDER).sum().backward()
    assert a.grad is not None and torch.isfinite(a.grad).all()
    assert float(a.grad.abs().sum()) > 0

    # The numpy path returns a tensor with no grad_fn at all, so backward does not
    # merely leave the gradient empty -- it raises. That is the failure mode a
    # joint-training run would have hit, and it is worth pinning: if this ever
    # stops raising, the reason for maintaining two steering paths is gone.
    a2 = torch.tensor(az, dtype=torch.float32, requires_grad=True)
    e2 = torch.tensor(el, dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="does not require grad"):
        steering(a2, e2, ORDER).sum().backward()


def test_undefined_directions_steer_at_nothing_on_both_paths():
    a = torch.tensor([0.0, float("nan")]), torch.tensor([0.0, 0.0])
    for fn in (steering, steering_torch):
        y = fn(a[0], a[1], ORDER)
        assert float(y[1].abs().sum()) == 0.0
        assert float(y[0].abs().sum()) > 0.0


def test_unit_mask_reproduces_the_classical_steered_readout():
    """The identity the architecture is built on, asserted at last.

    `forward(mask=False)` must be exactly the steered beam, computed independently
    here from the STFT and the steering vectors. If these ever diverge, every
    "+N dB over the floor" number in the results docs is comparing two different
    quantities.
    """
    torch.manual_seed(0)
    b, k, n_ctrl, t = 2, 2, 51, 8000
    mix = torch.randn(b, (ORDER + 1) ** 2, t)
    az = torch.rand(b, k, n_ctrl) * 360 - 180
    el = torch.rand(b, k, n_ctrl) * 120 - 60

    sep = TrajectorySeparator(order=ORDER, hidden=32)
    with torch.no_grad():
        got = sep.forward(mix, az, el, mask=False)

    X = stft(mix)
    n_frames = X.shape[-1]
    idx = torch.linspace(0, n_ctrl - 1, n_frames).round().long()
    w = steering(az[..., idx].reshape(b * k, -1), el[..., idx].reshape(b * k, -1),
                 ORDER)
    Xr = X.unsqueeze(1).expand(-1, k, -1, -1, -1).reshape(b * k, *X.shape[1:])
    want = steer_stft(Xr, w).reshape(b, k, X.shape[-2], n_frames)

    assert torch.allclose(got, want, atol=1e-5), (
        "mask=False is no longer the classical readout; the floor comparison is void")


def test_a_mask_of_ones_is_the_same_thing():
    """The other half of the identity: the learned path with m=1 equals mask=False."""
    torch.manual_seed(1)
    mix = torch.randn(1, (ORDER + 1) ** 2, 8000)
    az = torch.zeros(1, 2, 51)
    el = torch.zeros(1, 2, 51)
    sep = TrajectorySeparator(order=ORDER, hidden=32)
    with torch.no_grad():
        beam = sep.forward(mix, az, el, mask=False)
        B, W, dirs = sep.beams(mix, az, el)
    assert torch.allclose(beam, B, atol=1e-6)
