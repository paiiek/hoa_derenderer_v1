"""The self-consistency term has to be minimised by the TRUTH, or it is noise.

Two properties, and the second is the one that earns the term its place: the
residual must be near-zero when the stems and the directions are both right, and
it must RISE when only the direction is wrong -- the stem loss is blind to that
case by construction (it compares dry signals, where direction is divided out).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.separator import stft, self_consistency_loss  # noqa: E402
from spatial.conventions import encode, n_channels  # noqa: E402

ORDER, SR, T = 3, 16000, 8000


def _scene(az, el):
    rng = np.random.default_rng(0)
    stems = rng.standard_normal((2, T)).astype(np.float32) * 0.1
    mix = np.zeros((n_channels(ORDER), T), dtype=np.float32)
    for s, a, e in zip(stems, az, el):
        # encode takes RADIANS -- degrees here look like a real mismatch
        mix += encode(s, np.radians(a), np.radians(e), ORDER).T.astype(np.float32)
    return torch.from_numpy(stems), torch.from_numpy(mix)


def _loss(stems, mix, az, el):
    S = stft(stems.unsqueeze(0))                       # (1, K, F, N) as stem spectra
    a = torch.tensor(az, dtype=torch.float32).reshape(1, len(az), 1).repeat(1, 1, 4)
    e = torch.tensor(el, dtype=torch.float32).reshape(1, len(el), 1).repeat(1, 1, 4)
    return float(self_consistency_loss(S, a, e, mix.unsqueeze(0), ORDER))


def test_truth_is_consistent_and_wrong_direction_is_not():
    az, el = [30.0, -100.0], [10.0, -5.0]
    stems, mix = _scene(az, el)
    right = _loss(stems, mix, az, el)
    wrong = _loss(stems, mix, [30.0, -40.0], el)        # one source moved 60 deg
    assert right < -25.0, right                         # residual 25 dB down
    assert wrong > right + 10.0, (right, wrong)


def test_gradient_reaches_the_direction():
    az, el = [30.0, -100.0], [10.0, -5.0]
    stems, mix = _scene(az, el)
    S = stft(stems.unsqueeze(0))
    a = torch.tensor([[[35.0] * 4, [-90.0] * 4]], requires_grad=True)
    e = torch.tensor([[[10.0] * 4, [-5.0] * 4]])
    self_consistency_loss(S, a, e, mix.unsqueeze(0), ORDER).backward()
    assert torch.isfinite(a.grad).all()
    assert a.grad.abs().max() > 0
