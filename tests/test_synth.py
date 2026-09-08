"""Scene synthesis invariants -- these guard every training pair we will make."""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.synth import (  # noqa: E402
    ReverbSpec, SourceSpec, correlated_stems, random_walk_trajectory, structured_stems,
    spec_from_capture, synthesise_scene,
)
from spatial.conventions import (  # noqa: E402
    angular_error_deg, doa_from_foa_framewise, n_channels,
)
from spatial.trajectory import load_osc_csv  # noqa: E402

SR = 16000          # low rate keeps these tests fast; the maths is rate-agnostic
CTRL = 50.0
RNG = np.random.default_rng(5)
CAPTURES = sorted(glob.glob("/home/seung/amb_dataset/logs/pre_processed/*/*.csv"))


def _spec(dur=2.0, seed=0, label=""):
    rng = np.random.default_rng(seed)
    t, az, el, dist = random_walk_trajectory(dur, CTRL, rng)
    n = int(round((len(t) - 1) / CTRL * SR)) + 1
    return SourceSpec(dry=rng.standard_normal(n), az_deg=az, el_deg=el,
                      dist=dist, t_ctrl=t, label=label)


# --------------------------------------------------------------------------- #
# the invariants
# --------------------------------------------------------------------------- #
def test_sources_sum_to_the_mixture():
    """The scalar must be applied to targets and mixture alike."""
    scene = synthesise_scene([_spec(seed=1), _spec(seed=2), _spec(seed=3)], SR, order=1)
    assert np.allclose(np.sum(np.stack(scene.sources, 0), axis=0), scene.mixture)


def test_mixture_never_clips():
    scene = synthesise_scene([_spec(seed=i) for i in range(6)], SR, order=1,
                             headroom_db=3.0)
    assert np.abs(scene.mixture).max() == pytest.approx(10 ** (-3 / 20), rel=1e-9)
    assert np.abs(scene.mixture).max() < 1.0


def test_one_scalar_for_everything():
    """dry, per-source and mixture must all carry the same scale factor."""
    specs = [_spec(seed=7), _spec(seed=8)]
    raw_peak = np.abs(specs[0].dry).max()
    scene = synthesise_scene(specs, SR, order=1)
    assert np.abs(scene.dry[0]).max() == pytest.approx(raw_peak * scene.scale, rel=1e-12)


def test_scene_is_deterministic_from_its_seed():
    a = synthesise_scene([_spec(seed=42)], SR, order=1)
    b = synthesise_scene([_spec(seed=42)], SR, order=1)
    assert np.array_equal(a.mixture, b.mixture)


def test_higher_order_widens_the_target():
    for order in (1, 3, 5):
        scene = synthesise_scene([_spec(seed=4)], SR, order=order)
        assert scene.mixture.shape[1] == n_channels(order)
        scene.check()


# --------------------------------------------------------------------------- #
# undefined direction handling
# --------------------------------------------------------------------------- #
def test_undefined_stretch_is_silent_in_both_mixture_and_target():
    """A hole must not make the mixture and the per-source target disagree."""
    s1 = _spec(seed=11)
    s2 = _spec(seed=12)
    hole = slice(20, 40)
    s2.az_deg = s2.az_deg.copy(); s2.az_deg[hole] = np.nan
    s2.el_deg = s2.el_deg.copy(); s2.el_deg[hole] = np.nan

    scene = synthesise_scene([s1, s2], SR, order=1)
    scene.check()
    t0 = int(0.45 * SR)   # comfortably inside the hole (ctrl 20..40 at 50 fps)
    t1 = int(0.72 * SR)
    assert np.allclose(scene.sources[1][t0:t1], 0.0)
    assert np.allclose(scene.mixture[t0:t1], scene.sources[0][t0:t1])


# --------------------------------------------------------------------------- #
# input validation
# --------------------------------------------------------------------------- #
def test_rejects_empty_scene():
    with pytest.raises(ValueError, match="at least one source"):
        synthesise_scene([], SR, order=1)


def test_rejects_mismatched_lengths():
    a, b = _spec(dur=2.0, seed=1), _spec(dur=3.0, seed=2)
    with pytest.raises(ValueError):
        synthesise_scene([a, b], SR, order=1)


# --------------------------------------------------------------------------- #
# the whole loop: synthesise then measure back
# --------------------------------------------------------------------------- #
def test_single_source_scene_is_recoverable_by_the_dsp_baseline():
    """One source in a scene must be localisable to within a degree or so.

    This is the floor any learned model has to beat; if it fails, the generator
    and the estimator disagree about the convention.
    """
    spec = _spec(dur=4.0, seed=99)
    scene = synthesise_scene([spec], SR, order=1)
    tf, az_est, el_est = doa_from_foa_framewise(scene.mixture, SR, hop=0.02, win=0.04)
    ok = np.isfinite(az_est)
    az_ref = np.interp(tf, spec.t_ctrl, spec.az_deg)
    el_ref = np.interp(tf, spec.t_ctrl, spec.el_deg)
    err = angular_error_deg(az_ref[ok], el_ref[ok], az_est[ok], el_est[ok])
    assert np.median(err) < 2.0, f"median {np.median(err):.2f} deg"


def test_two_sources_confuse_the_dsp_baseline():
    """Sanity on the premise of the paper: the naive estimator breaks with two.

    If this ever passes trivially, the task is not hard and the paper has no
    subject -- so it is worth asserting that it does NOT.
    """
    a = _spec(dur=4.0, seed=201)
    b = _spec(dur=4.0, seed=202)
    scene = synthesise_scene([a, b], SR, order=1)
    tf, az_est, el_est = doa_from_foa_framewise(scene.mixture, SR, hop=0.02, win=0.04)
    ok = np.isfinite(az_est)
    errs = []
    for s in (a, b):
        az_ref = np.interp(tf, s.t_ctrl, s.az_deg)
        el_ref = np.interp(tf, s.t_ctrl, s.el_deg)
        errs.append(angular_error_deg(az_ref[ok], el_ref[ok], az_est[ok], el_est[ok]))
    # the single intensity vector can only ever point at one place
    best = np.minimum(*errs)
    assert np.median(best) > 5.0, (
        f"two-source mixture localised to {np.median(best):.2f} deg -- "
        "the naive baseline is not actually confused, re-examine the premise"
    )


# --------------------------------------------------------------------------- #
# captured trajectories
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not CAPTURES, reason="captured CSVs not present")
def test_scene_from_a_real_capture():
    traj = load_osc_csv(CAPTURES[0])
    dry = RNG.standard_normal(SR * 30)
    spec = spec_from_capture(dry, traj, SR, CTRL, label="cap0")
    assert len(spec.az_deg) == len(spec.t_ctrl)
    assert spec.t_ctrl[0] == 0.0
    scene = synthesise_scene([spec], SR, order=1)
    scene.check()
    assert scene.labels == ["cap0"]


# --------------------------------------------------------------------------- #
# the adversarial conditions: correlated stems and a reverberant field
# --------------------------------------------------------------------------- #
def test_correlated_stems_hit_the_requested_correlation():
    stems = correlated_stems(4, 40000, rho=0.7, rng=np.random.default_rng(11))
    for i in range(len(stems)):
        assert np.mean(stems[i] ** 2) == pytest.approx(1.0, abs=0.05)
        for j in range(i + 1, len(stems)):
            r = float(np.corrcoef(stems[i], stems[j])[0, 1])
            assert r == pytest.approx(0.7, abs=0.05), f"rho({i},{j}) = {r:.3f}"


def test_uncorrelated_stems_stay_uncorrelated():
    a, b = correlated_stems(2, 40000, rho=0.0, rng=np.random.default_rng(12))
    assert abs(float(np.corrcoef(a, b)[0, 1])) < 0.02


def test_structured_stems_hit_the_requested_correlation():
    """The sparse stems must mean the same `rho` the flat ones do."""
    stems = structured_stems(4, 40000, rho=0.7, rng=np.random.default_rng(11),
                             sr=16000)
    for i in range(len(stems)):
        assert np.mean(stems[i] ** 2) == pytest.approx(1.0, abs=0.05)
        for j in range(i + 1, len(stems)):
            r = float(np.corrcoef(stems[i], stems[j])[0, 1])
            assert r == pytest.approx(0.7, abs=0.05), f"rho({i},{j}) = {r:.3f}"


def test_structured_stems_are_sparse_where_noise_is_not():
    """The reason these exist: masking is meaningless on flat-spectrum stems.

    Guards the property the separation floor depends on -- if this ever
    regresses to noise-like, `separation_floor.md` silently stops measuring
    separation.
    """
    from scipy.signal import stft

    def kurtosis_of_spectrum(x):
        _, _, S = stft(x, fs=16000, nperseg=512)
        m = np.abs(S).ravel()
        m = m / (m.mean() + 1e-20)
        return float(np.mean(m ** 4))

    rng = np.random.default_rng(3)
    flat = correlated_stems(1, 40000, rho=0.0, rng=rng)[0]
    sparse = structured_stems(1, 40000, rho=0.0, rng=rng, sr=16000)[0]
    assert kurtosis_of_spectrum(sparse) > 5 * kurtosis_of_spectrum(flat)


def test_reverberant_scene_keeps_every_invariant():
    """Adding a tail must not break sum == mixture or the single scalar."""
    specs = [_spec(seed=21), _spec(seed=22)]
    scene = synthesise_scene(specs, SR, order=1, reverb=ReverbSpec(t60=0.5, drr_db=6.0))
    scene.check()          # sum == mixture, no clipping, all finite
    assert scene.reverb is not None
    for d, s in zip(scene.dry, specs):
        assert np.allclose(d, s.dry * scene.scale), "dry label must stay anechoic"


def test_reverberation_actually_reaches_the_mixture():
    specs = [_spec(seed=23)]
    dry_scene = synthesise_scene(specs, SR, order=1)
    wet_scene = synthesise_scene(specs, SR, order=1, reverb=ReverbSpec(t60=0.8, drr_db=0.0))
    a = dry_scene.mixture / dry_scene.scale
    b = wet_scene.mixture / wet_scene.scale
    assert not np.allclose(a, b), "reverb spec changed nothing"


def test_reverberation_degrades_the_dsp_baseline():
    """The measurement this condition exists for: a wet mix must be harder."""
    specs = [_spec(dur=4.0, seed=24)]

    def err(reverb):
        scene = synthesise_scene(specs, SR, order=1, reverb=reverb)
        t, az, el = doa_from_foa_framewise(scene.mixture, SR, hop=0.04, win=0.08)
        ref_az = np.interp(t, specs[0].t_ctrl, specs[0].az_deg)
        ref_el = np.interp(t, specs[0].t_ctrl, specs[0].el_deg)
        e = [angular_error_deg(ra, re, a, b) for ra, re, a, b in zip(ref_az, ref_el, az, el)
             if np.isfinite(a)]
        return float(np.median(e))

    assert err(None) < err(ReverbSpec(t60=0.8, drr_db=0.0))


def test_stereo_dry_is_summed_not_interleaved():
    """A (T, 2) dry stem must become T mono samples, not 2T interleaved ones.

    The real DML stems are stereo; `reshape(-1)` on them doubles the length and
    scrambles the waveform without raising, which would be invisible downstream.
    """
    if not CAPTURES:
        pytest.skip("captured CSVs not present")
    traj = load_osc_csv(CAPTURES[0])
    n = SR * 3
    left = RNG.standard_normal(n)
    right = RNG.standard_normal(n)
    stereo = np.stack([left, right], axis=1)
    mono = spec_from_capture(stereo, traj, SR, CTRL, label="st")
    ref = spec_from_capture((left + right) / 2.0, traj, SR, CTRL, label="mono")
    assert mono.dry.shape == ref.dry.shape
    assert np.allclose(mono.dry, ref.dry)
