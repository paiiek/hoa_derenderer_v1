"""Textbook PDA / JPDA (H leg): the filter is a filter, not a kernel.

These arms exist to answer the reviewer question the `*-shaped` arms cannot:
what does real Bar-Shalom PDA (1975) and real Fortmann/Bar-Shalom/Scheffe JPDA
(1983) do on this front end. So the tests check the machinery itself -- the
Kalman reduction, the association probabilities, the joint exclusivity -- and
then that both arms carry two crossing sources through clutter.
"""
import numpy as np
import pytest

from spatial.tracking import (_pda_gate_g2, _pda_joint_marginals,
                              _pda_matrices, link_frames_pda)


def _kf_reference(z, q, r_deg, n):
    """Plain Kalman filter, constant velocity, one track, every measurement used."""
    F, Q, H, R = _pda_matrices(q, r_deg)
    x = np.array([z[0, 0], z[0, 1], 0.0, 0.0])
    P = np.diag([r_deg ** 2, r_deg ** 2, 100.0, 100.0]) + 1e-9 * np.eye(4)
    out = [x[:2].copy()]
    for f in range(1, n):
        x = F @ x
        P = F @ P @ F.T + Q
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ (z[f] - H @ x)
        P = P - K @ S @ K.T
        P = 0.5 * (P + P.T)
        out.append(x[:2].copy())
    return np.array(out)


def test_reduces_to_kalman_with_pd_one_and_one_measurement():
    """p_D = 1, no clutter, one measurement per track -> the plain KF, exactly."""
    n = 40
    az = (np.arange(n) * 1.5).reshape(n, 1)
    el = (5.0 + 0.1 * np.arange(n)).reshape(n, 1)
    a, e = link_frames_pda(az.copy(), el.copy(), mode="pda", q=1.0, r_deg=5.0,
                           p_gate=1.0 - 1e-12, clutter=1e-3, p_D=1.0)
    ref = _kf_reference(np.stack([az[:, 0], el[:, 0]], 1), 1.0, 5.0, n)
    assert np.allclose(a[:, 0], ref[:, 0], atol=1e-9)
    assert np.allclose(e[:, 0], ref[:, 1], atol=1e-9)


def test_jpda_also_reduces_to_kalman_in_the_degenerate_case():
    n = 30
    az = (np.arange(n) * -2.0).reshape(n, 1)
    el = np.zeros((n, 1))
    a, e = link_frames_pda(az.copy(), el.copy(), mode="jpda", q=1.0, r_deg=5.0,
                           p_gate=1.0 - 1e-12, clutter=1e-3, p_D=1.0)
    ref = _kf_reference(np.stack([az[:, 0], el[:, 0]], 1), 1.0, 5.0, n)
    assert np.allclose(a[:, 0], ref[:, 0], atol=1e-9)


def test_gate_is_the_chi_square_quantile_with_two_dof():
    # chi2_2 quantile has the closed form -2 ln(1 - p); check against scipy-free
    # reference values.
    assert _pda_gate_g2(0.99) == pytest.approx(9.2103403, rel=1e-6)
    assert _pda_gate_g2(0.999) == pytest.approx(13.8155106, rel=1e-6)


def test_jpda_marginals_are_probabilities_and_exclusive():
    rng = np.random.default_rng(0)
    for _ in range(20):
        k, m = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        like = rng.random((k, m)) * (rng.random((k, m)) > 0.3)
        beta = _pda_joint_marginals(like, p_D=0.9)
        assert beta.shape == (k, m + 1)
        assert (beta >= -1e-12).all()
        # per track: the marginals over measurements plus the miss mass are 1
        assert np.allclose(beta.sum(1), 1.0, atol=1e-9)
        # per measurement: exclusivity means the column sums to at most 1
        assert (beta[:, :m].sum(0) <= 1.0 + 1e-9).all()
        # a pair outside the gate never gets mass
        assert (beta[:, :m][like <= 0.0] == 0.0).all()


def test_jpda_enforces_exclusivity_where_pda_does_not():
    """Two tracks, one shared measurement: PDA gives both ~all of it, JPDA cannot."""
    like = np.array([[10.0], [10.0]])
    bj = _pda_joint_marginals(like, p_D=0.9)
    assert bj[:, 0].sum() <= 1.0 + 1e-9
    assert bj[0, 0] == pytest.approx(bj[1, 0])


def _crossing(n=60, k=2, clutter_n=2, seed=0, noise=2.0):
    """Two sources crossing in azimuth, plus uniform clutter peaks."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    truth = np.stack([-60.0 + 2.0 * t, 60.0 - 2.0 * t], 1)          # cross at t=30
    el_t = np.zeros((n, k))
    cols = k + clutter_n
    az = np.full((n, cols), np.nan)
    el = np.full((n, cols), np.nan)
    for f in range(n):
        meas = [(truth[f, i] + rng.normal(0, noise), rng.normal(0, noise))
                for i in range(k)]
        meas += [(rng.uniform(-180, 180), rng.uniform(-30, 30))
                 for _ in range(clutter_n)]
        if f > 0:              # frame 0 stays ordered: that is where tracks are born
            rng.shuffle(meas)
        az[f], el[f] = [m[0] for m in meas], [m[1] for m in meas]
    return az, el, truth, el_t


def _track_error(a, truth):
    """Best fixed track-to-source pairing, mean absolute azimuth error."""
    k = truth.shape[1]
    best = np.inf
    for perm in ([0, 1], [1, 0]):
        e = np.mean([np.abs((a[:, perm[i]] - truth[:, i] + 180) % 360 - 180).mean()
                     for i in range(k)])
        best = min(best, e)
    return best


@pytest.mark.parametrize("mode", ["pda", "jpda"])
def test_follows_two_sources_through_clutter_before_they_cross(mode):
    """Both filters hold both sources against uniform clutter, k given."""
    az, el, truth, _ = _crossing()
    a, _e = link_frames_pda(az, el, mode=mode, q=4.0, r_deg=4.0, p_gate=0.99,
                            clutter=1e-4, p_D=0.95, n_tracks=2)
    assert _track_error(a[:20], truth[:20]) < 10.0


def test_jpda_survives_the_crossing_and_pda_coalesces():
    """The textbook contrast, on a deterministic crossing.

    PDA associates each track independently, so at the crossing both tracks see
    both peaks and merge -- track coalescence, the known PDA failure JPDA was
    introduced to fix. JPDA's joint exclusivity keeps them apart. This is the
    behaviour the arms are in the paper to exhibit, so it is asserted.
    """
    az, el, truth, _ = _crossing()
    kw = dict(q=4.0, r_deg=4.0, p_gate=0.99, clutter=1e-4, p_D=0.95, n_tracks=2)
    ap, _ = link_frames_pda(az.copy(), el.copy(), mode="pda", **kw)
    aj, _ = link_frames_pda(az.copy(), el.copy(), mode="jpda", **kw)
    sep_p = np.abs((ap[:, 0] - ap[:, 1] + 180) % 360 - 180)
    sep_j = np.abs((aj[:, 0] - aj[:, 1] + 180) % 360 - 180)
    assert np.median(sep_p[-15:]) < 5.0            # coalesced
    assert np.median(sep_j[-15:]) > 30.0           # still two tracks
    assert _track_error(aj, truth) < _track_error(ap, truth)


def test_shape_and_finiteness_are_preserved():
    az, el, _t, _e = _crossing(n=25, clutter_n=1)
    for mode in ("pda", "jpda"):
        a, e = link_frames_pda(az.copy(), el.copy(), mode=mode)
        assert a.shape == az.shape and e.shape == el.shape
        assert np.isfinite(a).all() and np.isfinite(e).all()
        assert (np.abs(a) <= 180.0 + 1e-9).all() and (np.abs(e) <= 90.0 + 1e-9).all()


def test_all_nan_frames_coast_without_crashing():
    az, el, _t, _e = _crossing(n=20, clutter_n=0)
    az[5:9] = np.nan
    el[5:9] = np.nan
    for mode in ("pda", "jpda"):
        a, e = link_frames_pda(az.copy(), el.copy(), mode=mode)
        assert np.isfinite(a[5:9]).all()          # coasted on the prediction


def test_rejects_unknown_mode():
    az, el, _t, _e = _crossing(n=5, clutter_n=0)
    with pytest.raises(ValueError):
        link_frames_pda(az, el, mode="imm")
