"""The scoring functions, pinned by the inequalities they must obey.

Every scoring bug this project has hit announced itself as an impossible value
rather than as a wrong-looking one: SI-SIR below SI-SDR, an angular error of 6
degrees next to -15 dB. So the tests here are the relations between metrics, not
their values -- those are the things a future edit can violate silently.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.separator import ci_sdr, sa_sdr, si_metrics, si_sdr_loss  # noqa: E402

T = 4096


def _sig(seed, n=T):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, generator=g, dtype=torch.float64)


def _si_sdr(est, ref):
    _, per = si_sdr_loss(est[None, None], ref[None, None], torch.ones(1, 1, dtype=est.dtype))
    return float(per)


def test_ci_sdr_reduces_to_si_sdr_at_one_tap():
    """taps=1 is the SI-SDR projection. If this drifts, the metric is not CI-SDR."""
    ref, est = _sig(0), _sig(1)
    est = 0.7 * ref + 0.3 * est
    assert float(ci_sdr(est, ref, taps=1)) == pytest.approx(_si_sdr(est, ref), abs=1e-6)


def test_ci_sdr_never_below_si_sdr():
    """The allowed-filter subspace only grows, so the residual can only shrink."""
    for seed in range(5):
        ref, noise = _sig(seed), _sig(seed + 100)
        est = ref + 0.5 * noise
        assert float(ci_sdr(est, ref, taps=64)) >= _si_sdr(est, ref) - 1e-6


def test_ci_sdr_forgives_a_filter_that_si_sdr_punishes():
    """The whole point: a beamformed estimate is a FILTERED stem, not a wrong one."""
    ref = _sig(3)
    h = torch.tensor([0.6, 0.3, -0.2, 0.1], dtype=torch.float64)
    est = torch.nn.functional.conv1d(
        ref[None, None], h.flip(0)[None, None], padding=len(h) - 1)[0, 0, :len(ref)]
    lo, hi = _si_sdr(est, ref), float(ci_sdr(est, ref, taps=32))
    assert hi > lo + 10.0, (
        f"CI-SDR {hi:.1f} dB should be far above SI-SDR {lo:.1f} dB for a purely "
        "filtered estimate; if it is not, the filter is not being fitted")


def test_sa_sdr_charges_a_spurious_extra_output():
    """Over-counting must cost something -- that was the bug it was added for."""
    refs = torch.stack([_sig(10), _sig(11)])
    exact = sa_sdr(refs.clone(), refs)
    with_extra = sa_sdr(torch.cat([refs, _sig(12)[None] * 0.5]), refs)
    assert float(with_extra) < float(exact) - 3.0


def test_sa_sdr_charges_a_missing_output():
    refs = torch.stack([_sig(20), _sig(21)])
    assert float(sa_sdr(refs[:1].clone(), refs)) < float(sa_sdr(refs.clone(), refs)) - 3.0


def test_sa_sdr_ignores_one_global_gain_but_not_per_source_gain():
    """A global gain is a convention; a per-source gain is where things hide."""
    refs = torch.stack([_sig(30), _sig(31)])
    glob = sa_sdr(2.5 * refs.clone(), refs)
    per = sa_sdr(torch.stack([3.0 * refs[0], 0.2 * refs[1]]), refs)
    assert float(glob) > 40.0
    assert float(per) < float(glob) - 20.0


def test_si_sir_never_below_si_sdr():
    """10^(-SDR/10) = 10^(-SIR/10) + 10^(-SAR/10) forces SDR <= SIR and SDR <= SAR.

    This is the inequality whose violation exposed the second permutation bug.
    """
    refs = torch.stack([_sig(40), _sig(41), _sig(42)])
    for mix in (refs[0] + 0.4 * refs[1], 0.3 * refs[0] + refs[1] + 0.1 * refs[2]):
        sdr, sir, sar = (float(v) for v in si_metrics(mix, refs))
        assert sir >= sdr - 1e-6
        assert sar >= sdr - 1e-6


def test_si_sir_sees_leakage_that_si_sdr_reports_as_fine():
    """A leaky estimate and a distorted one can share an SI-SDR; SIR separates them."""
    refs = torch.stack([_sig(50), _sig(51)])
    leaky = refs[0] + 0.30 * refs[1]
    noisy = refs[0] + 0.30 * _sig(52)
    assert abs(_si_sdr(leaky, refs[0]) - _si_sdr(noisy, refs[0])) < 1.0
    sir_leaky = float(si_metrics(leaky, refs)[1])
    sir_noisy = float(si_metrics(noisy, refs)[1])
    assert sir_noisy > sir_leaky + 10.0
