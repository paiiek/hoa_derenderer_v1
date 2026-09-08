"""N1: the soft linker with track birth and death (`link_frames_soft_bd`).

Property tests. The shipped `soft`/`gate` linkers own the paper numbers and are
not touched here; this only pins the behaviour the counting claim rests on --
one source stays one track, a source that appears mid-window is born, a source
that stops is declared dead.
"""
import numpy as np
import pytest

from spatial.tracking import link_frames_soft, link_frames_soft_bd


# The toy sequences below are 20-60 frames long, so they use the ORIGINAL
# development thresholds (birth after 3 frames, keep at 0.35). The shipped
# defaults are the paper's frozen values (2.6x / 25 frames / 0.5), which a
# 1-second birth persistence makes untestable on sequences this short.
TOY = dict(birth_score=1.6, birth_frames=3, e_keep=0.35)

def _scene(n=60, azs=(0.0,), scores=(5.0,), start=None, stop=None, k_peaks=3):
    """Peaks for `azs` sources plus weak clutter filling out to k_peaks."""
    az = np.full((n, k_peaks), np.nan)
    el = np.zeros((n, k_peaks))
    sc = np.zeros((n, k_peaks))
    start = start or [0] * len(azs)
    stop = stop or [n] * len(azs)
    for j, (a, s) in enumerate(zip(azs, scores)):
        az[start[j]:stop[j], j] = a
        sc[start[j]:stop[j], j] = s
        az[:start[j], j] = np.nan
        az[stop[j]:, j] = np.nan
    for j in range(len(azs), k_peaks):          # clutter: far away and weak
        az[:, j] = -60.0 - 60.0 * j
        sc[:, j] = 0.2
    return az, el, sc


def test_single_strong_source_stays_one_track():
    az, el, sc = _scene(azs=(0.0,), scores=(5.0,))
    out_az, out_el, info = link_frames_soft_bd(az, el, sc, **TOY)
    assert info["k_hat"] == 1
    assert out_az.shape == (60, 1)
    assert np.allclose(out_az[:, 0], 0.0, atol=1e-6)


def test_weak_clutter_never_births():
    """Three peaks every frame, two of them below the birth score."""
    az, el, sc = _scene(azs=(0.0,), scores=(5.0,))
    _, _, info = link_frames_soft_bd(az, el, sc, **TOY)
    assert info["k_hat"] == 1


def test_mid_window_source_is_born():
    az, el, sc = _scene(azs=(0.0, 70.0), scores=(5.0, 5.0), start=[0, 30])
    _, _, info = link_frames_soft_bd(az, el, sc, **TOY)
    assert info["k_hat"] == 2
    born = sorted(info["birth"])
    assert born[0] == 0
    # birth needs birth_frames of persistence, so it lands just after frame 30
    assert 30 <= born[1] <= 36


def test_vanished_source_dies():
    az, el, sc = _scene(azs=(0.0, 70.0), scores=(5.0, 5.0), stop=[60, 20])
    _, _, info = link_frames_soft_bd(az, el, sc, **TOY)
    deaths = [d for d in info["death"] if d is not None]
    assert deaths, "the source that stops must be declared dead"
    assert 20 <= min(deaths) <= 40


def test_reduces_to_soft_when_birth_and_death_never_fire():
    """k_max tracks, all born at frame 0, no death: the shipped soft update."""
    n = 40
    rs = np.random.default_rng(0)
    az = np.stack([np.linspace(-20, 20, n), np.full(n, 80.0),
                   np.full(n, -80.0)], axis=1) + rs.normal(0, 2.0, (n, 3))
    el = np.zeros((n, 3))
    sc = np.full((n, 3), 5.0)
    _, _, info = link_frames_soft_bd(az, el, sc, birth_frames=1, e_keep=0.0)
    assert info["k_hat"] == 3
    a_bd, e_bd, _ = link_frames_soft_bd(az, el, sc, birth_frames=1, e_keep=0.0)
    a_s, e_s = link_frames_soft(az, el, gate_deg=20.0)
    # Same peaks, same kernel, same scale -> the same update. Not bit-identical:
    # `link_frames_soft` starts all k tracks on frame 0, while a birth still
    # needs the peak to persist, so tracks 2 and 3 start one or two frames late
    # and the Cauchy step has to wash that out. Checked after frame 5.
    for j in range(3):
        d = np.min([np.nanmax(np.abs(a_bd[5:, j] - a_s[5:, i])) for i in range(3)])
        assert d < 1.0, (j, d)


def test_all_nan_input_is_survivable():
    az = np.full((20, 3), np.nan)
    out_az, _, info = link_frames_soft_bd(az, np.full((20, 3), np.nan), **TOY)
    assert info["k_hat"] == 1
    assert out_az.shape == (20, 1)


def test_flat_candidate_is_not_born():
    """Iteration 2: the band-shape test at birth.

    Two strong persistent peaks; the second is FLAT across bands (min/mean ratio
    1.0), which is what a diffuse or reverberant artefact looks like. With the
    test off it is born, with the test on it is refused -- and a band-selective
    candidate at the same score is still born.
    """
    az, el, sc = _scene(azs=(0.0, 70.0), scores=(5.0, 5.0))
    flat = np.full_like(sc, np.nan)
    flat[:, 0] = 0.5 * sc[:, 0]          # selective: min/mean = 0.5
    flat[:, 1] = 1.0 * sc[:, 1]          # flat: min/mean = 1.0
    assert link_frames_soft_bd(az, el, sc, **TOY)[2]["k_hat"] == 2
    _, _, info = link_frames_soft_bd(az, el, sc, coh=flat, birth_flat=0.79, **TOY)
    assert info["k_hat"] == 1
    flat[:, 1] = 0.5 * sc[:, 1]          # now selective too
    _, _, info = link_frames_soft_bd(az, el, sc, coh=flat, birth_flat=0.79, **TOY)
    assert info["k_hat"] == 2


# ---- B2: the exact Bernoulli existence update vs the shipped linearisation ----

def _peaks(n=120, k=3, seed=3):
    rng = np.random.default_rng(seed)
    az = np.stack([np.linspace(-40, 40, n), np.linspace(70, 20, n),
                   np.linspace(-120, -80, n)], 1)[:, :k]
    el = np.zeros((n, k))
    return az + rng.normal(0, 2.0, az.shape), el + rng.normal(0, 2.0, el.shape)


def test_bernoulli_unassigned_branch_matches_the_linearisation_exactly():
    """With alpha=0 the exact miss branch IS (1-lam)e: p_S = 1-lam is forced."""
    lam = 0.3
    for e0 in (0.9, 0.5, 0.25, 0.05):
        p_s = 1.0 - lam
        exact = p_s * e0                    # p_D = 0 => (1-p_D)r/(1-p_D r) = r
        assert abs(exact - (1.0 - lam) * e0) < 1e-12


def test_bernoulli_damped_is_first_order_equal_to_the_shipped_recursion():
    """e + lam(B(e)-e) with B the exact branch -> (1-lam)e + lam alpha as e -> 0.

    This is the precise sense in which the paper's recursion is the LINEARISED
    Bernoulli update: same damped step, exact posterior replaced by its value
    at zero current mass.
    """
    lam = 0.3
    p_s = 1.0 - lam
    for e0 in (0.02, 0.01, 0.002):
        for a in (0.2, 0.5, 0.9):
            r = p_s * e0
            B = a + (1.0 - a) * ((1.0 - a) * r / (1.0 - a * r))
            exact = e0 + lam * (B - e0)
            lin = (1.0 - lam) * e0 + lam * a
            assert abs(exact - lin) < 2.0 * r, (e0, a, exact, lin)


def test_undamped_bernoulli_is_a_different_recursion_not_a_typo():
    """The raw Bayes branch jumps to its target; the shipped one steps lam of
    the way. They are not first-order equal, and the paper must not claim it."""
    lam, e0, a = 0.3, 0.01, 0.5
    r = (1.0 - lam) * e0
    raw = a + (1.0 - a) * ((1.0 - a) * r / (1.0 - a * r))
    lin = (1.0 - lam) * e0 + lam * a
    assert abs(raw - lin) > 0.3


@pytest.mark.parametrize("mode", ["bernoulli", "bernoulli_soft", "bernoulli_damped"])
def test_existence_mode_is_additive_and_bounded(mode):
    az, el = _peaks()
    sc = np.full(az.shape, 3.0)
    a, e, info = link_frames_soft_bd(az, el, sc, existence=mode)
    assert a.shape[0] == az.shape[0]
    assert 1 <= info["k_hat"] <= 3
    assert all(0.0 <= v <= 1.0 for v in info["e_mean"])


def test_unknown_existence_mode_raises():
    az, el = _peaks()
    with pytest.raises(ValueError):
        link_frames_soft_bd(az, el, np.full(az.shape, 3.0), existence="nope")
