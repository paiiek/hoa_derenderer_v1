"""Regression guard for commit 850f765, which silently routed the hard gate
through the soft linker (link_frames_gated == link_frames_soft). Every hard-gate
arm in the paper was run before that commit; this test keeps it from recurring."""
import numpy as np

from spatial.tracking import (link_frames_blind, link_frames_gated,
                              link_frames_soft, link_frames_soft_kernel)


def _data(seed=0, n=200, k=3):
    rng = np.random.default_rng(seed)
    return rng.uniform(-180, 180, (n, k)), rng.uniform(-60, 60, (n, k))


def _n(x):
    return np.nan_to_num(x[0])


def test_hard_gate_is_not_the_soft_linker():
    az, el = _data()
    assert not np.allclose(_n(link_frames_gated(az, el, 20.0)),
                           _n(link_frames_soft(az, el, 20.0)))


def test_gate_180_reduces_to_blind():
    az, el = _data()
    assert np.allclose(_n(link_frames_gated(az, el, 180.0)),
                       _n(link_frames_blind(az, el)))


def test_soft_reduces_to_hard_as_scale_vanishes():
    az, el = _data()
    assert np.allclose(_n(link_frames_soft(az, el, 1e-6)),
                       _n(link_frames_gated(az, el, 1e-6)))


def test_kernels_differ():
    az, el = _data()
    assert not np.allclose(_n(link_frames_soft_kernel(az, el, 20.0, "gauss")),
                           _n(link_frames_soft(az, el, 20.0)))
