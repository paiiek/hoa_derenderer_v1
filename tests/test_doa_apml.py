"""The escalation estimator: AP-ML refinement on top of the MUSIC pick.

Three properties, all of which the measurement depends on and none of which the
dB tables would tell you about if they broke:

  * with a zero refinement radius it must reproduce MUSIC EXACTLY. The escalation
    claim is "same evidence, better read"; if the expensive path quietly changed
    the covariance or the grid, every paired dB against the shipped arm would be
    measuring two front ends instead of one.
  * it must never move a frame to a WORSE joint ML cost. The guard exists because
    unconstrained AP walked estimates onto the loud source under level spread.
  * it must not collapse its estimates together. That collapse is the measured
    failure mode (30.9 -> 16.9 deg median pairwise separation on a 3-source probe)
    and the refinement radius is what holds it off.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spatial.conventions import unit_vector  # noqa: E402
from spatial.doa import apml_peaks, narrowband_music_peaks  # noqa: E402
from spatial.render import render_static  # noqa: E402

ORDER = 3
SR = 24000


def _three_source_mix(dur=0.6, quiet=0.1):
    """Three sources with the level spread this corpus actually has (20 dB)."""
    rng = np.random.default_rng(0)
    n = int(SR * dur)
    return (render_static(rng.normal(size=n), 0.0, 0.0, ORDER)
            + render_static(rng.normal(size=n) * quiet, 25.0, 10.0, ORDER)
            + render_static(rng.normal(size=n) * quiet, 50.0, -8.0, ORDER))


def test_zero_radius_reproduces_music_exactly():
    x = _three_source_mix()
    _, az_m, el_m = narrowband_music_peaks(x, SR, ORDER, 3)
    _, az_a, el_a, moved = apml_peaks(x, SR, ORDER, 3, max_move_deg=0.0)
    assert moved == 0, "AP moved a frame despite a zero refinement radius"
    np.testing.assert_array_equal(np.nan_to_num(az_m, nan=999.0),
                                  np.nan_to_num(az_a, nan=999.0))
    np.testing.assert_array_equal(np.nan_to_num(el_m, nan=999.0),
                                  np.nan_to_num(el_a, nan=999.0))


def test_frame_mask_leaves_unmasked_frames_untouched():
    """Escalation is per frame, and a frame outside the mask must be MUSIC."""
    x = _three_source_mix()
    _, az_m, el_m = narrowband_music_peaks(x, SR, ORDER, 3)
    mask = np.zeros(len(az_m), bool)
    mask[: len(az_m) // 2] = True
    _, az_a, el_a, _ = apml_peaks(x, SR, ORDER, 3, frame_mask=mask)
    np.testing.assert_array_equal(np.nan_to_num(az_m[~mask], nan=999.0),
                                  np.nan_to_num(az_a[~mask], nan=999.0))


def test_refinement_never_lowers_the_joint_ml_cost():
    from spatial.conventions import sh_matrix, n_channels
    from spatial.doa import _ap_ml_frame, _band_covs, grid_642, WIN

    x = _three_source_mix()
    m = n_channels(ORDER)
    gaz, gel = grid_642(642)
    y = sh_matrix(np.radians(gaz), np.radians(gel), ORDER)
    w = y / np.linalg.norm(y, axis=1, keepdims=True)
    dirs = np.stack([unit_vector(a, e) for a, e in zip(gaz, gel)])
    seg = np.asarray(x[: int(WIN * SR), :m], dtype=np.float64)
    Rs = _band_covs(seg, m, 512, 256, ((4, 36), (36, 84), (84, 164), (164, 256)),
                    np.hanning(512))
    assert Rs, "no usable bands in the probe window"

    def cost(ids):
        A = w[list(ids)].conj().T
        P = A @ np.linalg.pinv(A.conj().T @ A) @ A.conj().T
        return sum(np.real(np.trace(P @ R)) / np.real(np.trace(R)) for R in Rs)

    init = [10, 200, 400]
    out = _ap_ml_frame(Rs, w, 3, init, dirs=dirs, max_move_deg=15.0)
    assert cost(out) >= cost(init) - 1e-9, "AP accepted a worse joint ML cost"


def test_estimates_do_not_collapse_together():
    x = _three_source_mix()
    _, az_a, el_a, _ = apml_peaks(x, SR, ORDER, 3, max_move_deg=15.0)
    rows = np.flatnonzero(np.isfinite(az_a).all(1))
    assert len(rows), "no frame produced three finite directions"
    seps = []
    for f in rows:
        d = np.stack([unit_vector(a, e) for a, e in zip(az_a[f], el_a[f])])
        c = d @ d.T
        np.fill_diagonal(c, -1.0)
        seps.append(np.degrees(np.arccos(np.clip(c.max(), -1, 1))))
    # the peak-suppression cone is 30 deg and the radius is 15, so two estimates
    # can approach but must not land on top of each other
    assert float(np.median(seps)) > 10.0, \
        f"estimates collapsed: median pairwise separation {np.median(seps):.1f} deg"
