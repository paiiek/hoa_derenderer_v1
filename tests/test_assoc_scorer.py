"""N3: the learned association scorer must contain the shipped soft linker.

The whole design rests on one claim -- that the scorer is a residual on the
Cauchy weight, so a zero residual reproduces `spatial.tracking._link_soft`
exactly. If that is false, `softlearn` is a different linker with a different
front end and any delta against `soft` is uninterpretable. These tests pin it.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.assoc_scorer import AssocScorer, link_frames_softlearn  # noqa: E402
from spatial.conventions import unit_vector  # noqa: E402
from spatial.tracking import link_frames_soft  # noqa: E402


def _peaks(seed=0, n_fr=60, k=3):
    """Two/three wandering sources plus the odd dropout and outlier."""
    rng = np.random.default_rng(seed)
    az = np.zeros((n_fr, k))
    el = np.zeros((n_fr, k))
    a0 = rng.uniform(-180, 180, k)
    e0 = rng.uniform(-40, 40, k)
    for f in range(n_fr):
        a0 = (a0 + rng.normal(0, 6, k) + 180) % 360 - 180
        e0 = np.clip(e0 + rng.normal(0, 3, k), -80, 80)
        az[f], el[f] = a0, e0
        if rng.random() < 0.1:                      # an outlier peak
            j = rng.integers(k)
            az[f, j] = rng.uniform(-180, 180)
        if rng.random() < 0.08:                     # a silent frame
            az[f], el[f] = np.nan, np.nan
    return az, el


def _ang(a1, e1, a2, e2):
    d = []
    for f in range(a1.shape[0]):
        for j in range(a1.shape[1]):
            u, v = unit_vector(a1[f, j], e1[f, j]), unit_vector(a2[f, j], e2[f, j])
            if np.isfinite(u).all() and np.isfinite(v).all():
                d.append(np.degrees(np.arccos(np.clip(float(u @ v), -1, 1))))
            else:
                assert not np.isfinite(u).any() and not np.isfinite(v).any(), \
                    "one linker produced a track where the other did not"
    return np.array(d)


@pytest.mark.parametrize("seed,k", [(0, 3), (1, 2), (2, 3), (3, 2)])
def test_zero_residual_reproduces_link_soft(seed, k):
    az, el = _peaks(seed, k=k)
    score = np.abs(np.random.default_rng(seed + 99).normal(20, 8, az.shape))
    ref_az, ref_el = link_frames_soft(az, el, gate_deg=20.0)
    m = AssocScorer().double()                      # fc2 is zero-initialised
    got_az, got_el = link_frames_softlearn(az, el, score, m, gate_deg=20.0)
    d = _ang(ref_az, ref_el, got_az, got_el)
    assert d.max() < 1e-4, f"max angular divergence {d.max()} deg"


def test_nonzero_residual_actually_changes_the_tracks():
    """The negative control: if a trained scorer could not differ from Cauchy,
    the parity test above would pass for the wrong reason."""
    az, el = _peaks(0, k=3)
    score = np.abs(np.random.default_rng(7).normal(20, 8, az.shape))
    ref_az, ref_el = link_frames_soft(az, el, gate_deg=20.0)
    m = AssocScorer().double()
    torch.nn.init.normal_(m.fc2.weight, std=1.0)
    got_az, got_el = link_frames_softlearn(az, el, score, m, gate_deg=20.0)
    assert _ang(ref_az, ref_el, got_az, got_el).max() > 1.0


def test_scorer_is_tiny():
    assert AssocScorer().n_params() == 161


def test_scored_front_end_matches_narrowband_music():
    """`spatial/doa_scored.py` duplicates the narrowband MUSIC loop to return the
    peak heights; the duplicate must not drift from the original."""
    from spatial.doa import narrowband_music_peaks
    from spatial.doa_scored import narrowband_music_peaks_scored_n3
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (16000, 36)) * np.linspace(1, 0.2, 36)
    t0, a0, e0 = narrowband_music_peaks(x, 16000, 5, 2)
    t1, a1, e1, s1 = narrowband_music_peaks_scored_n3(x, 16000, 5, 2)
    assert np.array_equal(t0, t1)
    assert np.array_equal(np.nan_to_num(a0, nan=999), np.nan_to_num(a1, nan=999))
    assert np.array_equal(np.nan_to_num(e0, nan=999), np.nan_to_num(e1, nan=999))
    assert s1.shape == a1.shape
    fin = np.isfinite(s1)
    assert fin.any() and (s1[fin] > 0).all()


def test_global_refine_matches_soft_global():
    """The N3+N5 stack reuses N5's IRLS blocks but repeats its outer loop.

    Seeded with the Cauchy forward pass -- which is what `link_frames_soft_global`
    seeds itself with -- the two must be the same function. This is what stops
    the duplicated loop from drifting away from the N5 leg it borrows from.
    """
    from model.assoc_scorer import global_refine_from_seed
    from spatial.tracking import link_frames_soft, link_frames_soft_global
    az, el = _peaks(5, k=3)
    for lam in (1.0, 4.0):
        want = link_frames_soft_global(az, el, gate_deg=20.0, lam=lam)
        seed = link_frames_soft(az, el, gate_deg=20.0)
        got = global_refine_from_seed(az, el, seed[0], seed[1],
                                      gate_deg=20.0, lam=lam)
        # compared in ANGLE space the floor is arccos's own precision near
        # dot = 1 (~1e-6 deg), so the tracks are compared as raw angles
        # instead, where bit-level agreement is actually observable
        for arr_w, arr_g in zip(want, got):
            m = np.isfinite(arr_w) & np.isfinite(arr_g)
            assert np.array_equal(np.isfinite(arr_w), np.isfinite(arr_g))
            assert np.abs(arr_w[m] - arr_g[m]).max() < 1e-9, f"lam={lam}"
