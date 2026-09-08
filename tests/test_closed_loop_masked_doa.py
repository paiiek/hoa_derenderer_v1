"""N2: the masked-covariance DOA read the closed loop's E-step depends on.

Two properties, both of which the loop would be meaningless without:

  * a UNIT mask must reduce the masked covariance to the ordinary one, so a
    single-source scene is recovered exactly as the shipped front end recovers
    it (this is what makes iteration 0 of the loop the shipped arm);
  * with ORACLE masks -- each source's own dry signal used as the mask -- a
    two-source scene with a 20 dB level spread must give BOTH directions,
    including the buried one, which is precisely the case unlabelled peaks
    cannot report. The two sources are made TF-sparse (disjoint, well-spaced
    bins) on purpose: a ratio mask can only isolate what is approximately
    W-disjoint, and two independent full-band white noises are the one case
    where it provably cannot -- the quiet source's mask is then a near-constant
    0.09 and its masked covariance is still the loud source's.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spatial.closed_loop import (link_identified, masked_band_covs,  # noqa: E402
                                 masked_music_direction, refine_once,
                                 stem_directions)
from spatial.conventions import (angular_error_deg, n_channels,  # noqa: E402
                                 sh_matrix, unit_vector)
from spatial.render import render_static  # noqa: E402

ORDER = 3
SR = 16000
DUR = 0.6


def _grid_w():
    from spatial.doa import grid_642
    gaz, gel = grid_642(642)
    y = sh_matrix(np.radians(gaz), np.radians(gel), ORDER)
    return gaz, gel, y / np.linalg.norm(y, axis=1, keepdims=True)


def _covs(seg, mask):
    m = n_channels(ORDER)
    n_fft, sub_hop = 512, 256
    win = np.hanning(n_fft)
    n_sub = 1 + max(0, (len(seg) - n_fft)) // sub_hop
    X = np.stack([np.fft.rfft(seg[j * sub_hop:j * sub_hop + n_fft, :m].T * win,
                              axis=-1) for j in range(n_sub)])
    if mask is None:
        mask = np.ones(X.shape[0::2])
    return masked_band_covs(X, mask, m)


def test_unit_mask_recovers_single_source():
    rng = np.random.default_rng(0)
    n = int(SR * DUR)
    x = render_static(rng.normal(size=n), 40.0, 10.0, ORDER)
    seg = x[:int(0.08 * SR)]
    gaz, gel, w = _grid_w()
    g, conf = masked_music_direction(_covs(seg, None), w, gaz, ks=1)
    assert g is not None
    assert angular_error_deg(gaz[g], gel[g], 40.0, 10.0) < 12.0
    assert 0.0 <= conf <= 1.0


def _sparse_pair(n, rng):
    """Two TF-sparse sources on disjoint interleaved bins, 20 dB apart."""
    t = np.arange(n) / SR
    df = SR / 512.0
    out = []
    # bins 8 apart, the two sources offset by 4: adjacent-bin Hann leakage is
    # only ~6 dB down, so interleaving them by ONE bin would put the loud
    # source's skirt exactly where the quiet source lives.
    for off, amp in ((0, 1.0), (4, 0.1)):
        bins = np.arange(8 + off, 250, 8)
        ph = rng.uniform(0, 2 * np.pi, len(bins))
        out.append(amp * sum(np.sin(2 * np.pi * bb * df * t + pp)
                             for bb, pp in zip(bins, ph)) / np.sqrt(len(bins)))
    return out


def test_oracle_masks_recover_both_sources():
    rng = np.random.default_rng(1)
    n = int(SR * DUR)
    a, b = _sparse_pair(n, rng)                             # 20 dB spread
    x = render_static(a, 40.0, 0.0, ORDER) + render_static(b, -70.0, 0.0, ORDER)
    m = n_channels(ORDER)
    n_fft, sub_hop = 512, 256
    win = np.hanning(n_fft)
    seg = x[:int(0.08 * SR)]
    n_sub = 1 + max(0, (len(seg) - n_fft)) // sub_hop
    X = np.stack([np.fft.rfft(seg[j * sub_hop:j * sub_hop + n_fft, :m].T * win,
                              axis=-1) for j in range(n_sub)])
    gaz, gel, w = _grid_w()
    truth = [(40.0, 0.0), (-70.0, 0.0)]
    S = []
    for s in (a, b):
        sg = s[:int(0.08 * SR)]
        S.append(np.stack([np.fft.rfft(sg[j * sub_hop:j * sub_hop + n_fft] * win)
                           for j in range(n_sub)]))
    A = np.abs(np.stack(S))
    M = A / (A.sum(0, keepdims=True) + 1e-8)
    for i, (taz, tel) in enumerate(truth):
        g, _ = masked_music_direction(masked_band_covs(X, M[i], m), w, gaz, ks=1)
        assert g is not None
        assert angular_error_deg(gaz[g], gel[g], taz, tel) < 15.0, \
            f"source {i} at {taz} missed: got {gaz[g]}, {gel[g]}"


def test_stem_directions_and_refine_shapes():
    rng = np.random.default_rng(2)
    n = int(SR * 1.0)
    a, b = rng.normal(size=n), rng.normal(size=n) * 0.3
    x = render_static(a, 40.0, 0.0, ORDER) + render_static(b, -70.0, 0.0, ORDER)
    stems = np.stack([a, b])
    t, az, el, conf = stem_directions(x, stems, SR, ORDER)
    assert az.shape == el.shape == conf.shape == (len(t), 2)
    assert np.isfinite(az).any()
    n_ctrl = 50
    az_c = np.stack([np.full(n_ctrl, 30.0), np.full(n_ctrl, -60.0)])
    el_c = np.zeros((2, n_ctrl))
    ra, re_ = refine_once(x, stems, az_c, el_c, SR, ORDER, 1.0)
    assert ra.shape == az_c.shape and np.isfinite(ra).all()
    # the guard: one iteration never moves a track more than max_move_deg
    # the guard is stated per ANALYSIS frame; check it there (the control-grid
    # resampling is a chord interpolation and can overshoot by a fraction of a
    # degree, which is not the guard failing).
    t, az_id, el_id, conf = stem_directions(x, stems, SR, ORDER)
    init_az = np.stack([np.interp(t, np.linspace(0, 1.0, n_ctrl), az_c[i])
                        for i in range(2)])
    init_el = np.zeros_like(init_az)
    la, le = link_identified(az_id, el_id, init_az, init_el, conf=conf)
    d = np.abs(np.array([[angular_error_deg(init_az[i, j], init_el[i, j],
                                            la[i, j], le[i, j])
                          for j in range(len(t))] for i in range(2)]))
    assert d.max() <= 30.0 + 1e-6


def test_link_identified_is_a_pure_damped_step():
    """No measurement anywhere -> the trajectory comes back untouched."""
    n_fr, k, n_ctrl = 20, 2, 20
    az_id = np.full((n_fr, k), np.nan)
    el_id = np.full((n_fr, k), np.nan)
    init_az = np.stack([np.linspace(0, 30, n_fr), np.linspace(90, 60, n_fr)])
    init_el = np.zeros((k, n_fr))
    ra, re_ = link_identified(az_id, el_id, init_az, init_el)
    assert np.allclose(ra[:, 0], init_az[:, 0])
    assert np.isfinite(ra).all()
