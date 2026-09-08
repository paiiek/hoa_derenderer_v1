"""The JPDA arm: same kernel as `pda`, joint exclusivity added and nothing else."""
import numpy as np

from spatial.tracking import _jpda_marginals, link_frames_soft_kernel


def _w(d):
    return 1.0 / (1.0 + (d / 20.0) ** 2)


def test_single_track_reduces_to_pda():
    rng = np.random.default_rng(0)
    az = rng.uniform(-60, 60, (40, 1))
    el = rng.uniform(-20, 20, (40, 1))
    a1, e1 = link_frames_soft_kernel(az, el, 20.0, "pda")
    a2, e2 = link_frames_soft_kernel(az, el, 20.0, "jpda")
    assert np.nanmax(np.abs(a1 - a2)) < 1e-9 and np.nanmax(np.abs(e1 - e2)) < 1e-9


def test_marginals_are_probabilities_and_exclusive():
    cost = np.array([[5.0, 100.0], [5.0, 90.0]])
    beta = _jpda_marginals(cost, np.array([5.0, 100.0]), np.zeros(2), _w)
    assert np.allclose(beta.sum(1), 1.0)
    # one shared near peak: the joint events cannot give it to both tracks, so
    # each track's share of it is below what the pairwise weight alone gives
    assert beta[0, 0] < _w(5.0) / (1.0 + _w(5.0))
    assert beta[1, 0] < _w(5.0) / (1.0 + _w(5.0))
    # a peak feeds at most one track in expectation
    assert beta[:, 0].sum() <= 1.0 + 1e-12


def test_nan_peaks_carry_no_mass():
    cost = np.array([[3.0, 180.0], [180.0, 3.0]])
    beta = _jpda_marginals(cost, np.array([0.0, np.nan]), np.zeros(2), _w)
    assert beta[:, 1].sum() == 0.0
    assert np.allclose(beta.sum(1), 1.0)
