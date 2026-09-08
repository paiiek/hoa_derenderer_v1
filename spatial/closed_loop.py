"""N2 -- closed-loop EM de-rendering: the separator's stems re-weight association.

The shipped pipeline is open loop. Narrowband MUSIC emits k UNLABELLED peaks per
frame, a soft (Cauchy, c=20 deg) linker gives them identity by angular proximity
alone, and the trajectory-conditioned separator consumes the result and is never
consulted again. The windows where the soft linker LOSES to the hard gate are
65% three-source with a ~24 dB level spread: a dominant interferer's peak sits
inside the quiet source's kernel and drags its track, and angular distance is
structurally unable to tell the two peaks apart -- they differ in WHAT they
carry, not in where they are.

The separated stems know what each track carries. This module closes the loop:

  E-step  stems -> per-source TF masks M_i = |Y_i| / (sum_j |Y_j| + eps) on the
          SAME sub-frame STFT the front end analyses with (n_fft 512, hop 256
          inside the 80 ms / 40 ms window of `narrowband_music_peaks`), then a
          MASKED per-band covariance R_i = sum M_i^2 X X^H and a rank-1 MUSIC
          read of it. The output is a SOURCE-SPECIFIC direction v_i(f): identity
          comes from the stem, not from a Hungarian match.
  M-step  the same Cauchy update as the shipped linker, but track i is updated
          towards v_i(f) -- no assignment problem left to get wrong -- then the
          separator is re-run on the refined trajectory.

Iterate. Everything here is additive: with `--closed-loop 0` no function in this
file is called and the shipped arm is bit-identical.

`wu2025trajectories` refines trajectories against separated signals in
simulation; the loop has not been closed at the ASSOCIATION step on a real
corpus, which is what this measures.
"""
from __future__ import annotations

import numpy as np

from .conventions import (angles_from_vector, angular_error_deg,  # noqa: F401
                          n_channels as n_channels_for, sh_matrix, unit_vector)
from .doa import HOP, WIN, grid_642

BANDS = ((4, 36), (36, 84), (84, 164), (164, 256))
EPS = 1e-8


def masked_band_covs(X, mask, m, bands=BANDS):
    """Per-band spatial covariance of ONE source, weighted by its TF mask.

    `X` is (n_sub, C, F) -- the same snapshot tensor `narrowband_music_peaks`
    builds -- and `mask` is (n_sub, F) in [0, 1]. R = sum_tf M^2 X X^H / sum M^2:
    the mask enters squared because it is a gain applied to an amplitude and the
    covariance is quadratic, and the normalisation keeps the trace comparable
    across sources of very different level (which is the whole point on a corpus
    with a 24 dB spread). With M == 1 everywhere this reduces EXACTLY to the
    unmasked band covariance of the shipped front end.
    """
    out = []
    for lo, hi in bands:
        hi = min(hi, X.shape[-1])
        if hi - lo < m // 2:                       # too few bins to condition R
            continue
        Xb = X[:, :, lo:hi]                                    # (n_sub, C, Fb)
        wb = (mask[:, lo:hi] ** 2)                             # (n_sub, Fb)
        den = float(wb.sum())
        if den < 1e-12:
            out.append(None)
            continue
        R = np.einsum("nf,ncf,ndf->cd", wb, Xb, Xb.conj()) / den
        R = 0.5 * (R + R.conj().T)
        tr = max(float(np.real(np.trace(R))), 1e-20)
        out.append(R / tr * m + 1e-8 * np.eye(m))
    return out


def masked_music_direction(Rs, w, dirs, ks=1):
    """Rank-`ks` MUSIC on masked band covariances -> one direction + confidence.

    k=1 by construction: the mask is meant to have left one source in the band,
    so the estimator is asked the question it can actually answer. Bands are
    combined the shipped way (each pseudo-spectrum normalised by its own median,
    summed incoherently) so a loud band cannot outvote the rest. The confidence
    returned is the eigenvalue gap (lam_1 - lam_2)/lam_1 averaged over the bands
    that contributed -- the standard subspace-separation margin, truth-free.
    """
    spec = np.zeros(len(dirs))
    gaps, used = [], 0
    for R in Rs:
        if R is None:
            continue
        m = R.shape[0]
        lam, V = np.linalg.eigh(R)                             # ascending
        En = V[:, : m - ks]
        q = np.maximum((np.abs(w @ En) ** 2).sum(1), 1e-12)
        p = 1.0 / q
        spec += p / max(float(np.median(p)), 1e-20)
        hi = lam[m - ks]
        nx = lam[m - ks - 1] if m - ks - 1 >= 0 else 0.0
        gaps.append(max(float(hi - nx), 0.0) / max(float(hi), 1e-20))
        used += 1
    if not used:
        return None, 0.0
    g = int(np.argmax(spec))
    return g, float(np.mean(gaps))


def sharpen(M, mode="ratio", power=1.0):
    """Turn the ratio mask into the mask the masked covariance actually needs.

    The plain ratio mask M_i = |Y_i| / sum_j |Y_j| is NOT enough here, and the
    smoke run said so: on three-source windows with a 24 dB spread the quiet
    track's mask is a broad ~0.3 across the bins the loud source owns, and since
    R_i is quadratic in the mask that leaves the loud source's covariance still
    dominant -- the quiet track's "own" direction snaps to the interferer and
    the loop moves the track the wrong way (measured: 4.3 -> 12.9 deg on one
    k=3 window).

      ratio   the mask as it comes (what the loop's first version used)
      power   M^p renormalised: a continuous sharpening, p=1 is `ratio`
      binary  winner-take-all per TF bin -- the W-disjoint-orthogonality
              assumption stated outright, which is the assumption under which a
              mask can isolate at all
    """
    if mode == "binary":
        B = (M >= M.max(axis=0, keepdims=True) - 1e-12).astype(float)
        return B / np.maximum(B.sum(axis=0, keepdims=True), 1.0)
    if mode == "power" and power != 1.0:
        P = np.power(np.clip(M, 0.0, 1.0), power)
        return P / (P.sum(axis=0, keepdims=True) + EPS)
    return M


def stem_directions(x, stems, sr, order, n_fft=512, bands=BANDS, ks=1,
                    n_dir=642, mask_mode="ratio", mask_power=1.0, ctx=0):
    """E-step. Mixture + separated stems -> a per-source direction per frame.

    Returns (t, az, el, conf) with az/el/conf of shape (n_frames, k) and NaN
    where a frame is silent or a source's mask carried no energy. The frame grid
    is the front end's own (80 ms window, 40 ms hop), so the result drops
    straight into the linker.
    """
    gaz, gel = grid_642(n_dir)
    y = sh_matrix(np.radians(gaz), np.radians(gel), order)      # (G, C)
    w = y / np.linalg.norm(y, axis=1, keepdims=True)

    m = n_channels_for(order)
    k = stems.shape[0]
    n_win, n_hop = int(WIN * sr), int(HOP * sr)
    n_fr = max(0, 1 + (len(x) - n_win) // n_hop)
    t = np.empty(n_fr)
    az = np.full((n_fr, k), np.nan)
    el = np.full((n_fr, k), np.nan)
    conf = np.zeros((n_fr, k))
    peak_pow = float(np.max(x[:, 0] ** 2)) if len(x) else 0.0
    win_fn = np.hanning(n_fft)
    sub_hop = n_fft // 2

    for f in range(n_fr):
        s = f * n_hop
        t[f] = (s + n_win / 2) / sr
        if float(np.mean(x[s:s + n_win, 0] ** 2)) < peak_pow * 1e-6:
            continue
        # CONTEXT POOLING (iteration 2, --closed-loop-ctx). The masked covariance
        # of source i is built from ~1/k of the window's TF bins, so at k=3 the
        # rank-1 read on it is noisy exactly where the loop is needed -- the
        # measured cause of the k=3 loss. Widening the segment by `ctx` hops on
        # each side triples the snapshots at ctx=1 WITHOUT touching the mask (the
        # alternative, softening the mask, is the configuration already measured
        # to diverge). The frame's identity and time stamp are unchanged; only
        # the evidence its covariance is estimated from is wider. Trajectories
        # are smooth at a 40 ms hop, so a source's direction is near-constant
        # across +/-1 frame; the cost is smearing at a fast crossing.
        lo_s = max(0, s - ctx * n_hop)
        hi_s = min(len(x), s + n_win + ctx * n_hop)
        seg = np.asarray(x[lo_s:hi_s, :m], dtype=np.float64)
        n_sub = 1 + max(0, (len(seg) - n_fft)) // sub_hop
        if n_sub < 1:
            continue
        X = np.stack([np.fft.rfft(seg[j * sub_hop: j * sub_hop + n_fft].T * win_fn,
                                  axis=-1) for j in range(n_sub)])   # (n_sub,C,F)
        sg = np.asarray(stems[:, lo_s:hi_s], dtype=np.float64)
        S = np.stack([np.stack([np.fft.rfft(sg[i, j * sub_hop: j * sub_hop + n_fft]
                                            * win_fn) for j in range(n_sub)])
                      for i in range(k)])                            # (k,n_sub,F)
        A = np.abs(S)
        M = A / (A.sum(axis=0, keepdims=True) + EPS)                 # (k,n_sub,F)
        M = sharpen(M, mask_mode, mask_power)
        for i in range(k):
            Rs = masked_band_covs(X, M[i], m, bands)
            g, c = masked_music_direction(Rs, w, gaz, ks=ks)
            if g is None:
                continue
            az[f, i], el[f, i], conf[f, i] = gaz[g], gel[g], c
    return t, az, el, conf


def link_identified(az_id, el_id, init_az, init_el, gate_deg=20.0,
                    max_move_deg=30.0, conf=None):
    """M-step. Cauchy update of each track towards ITS OWN stem direction.

    Identical arithmetic to `spatial.tracking._link_soft`'s default branch --
    a = 1/(1+(d/c)^2), the state slerped a fraction `a` of the way to the
    measurement -- with the assignment problem deleted: the measurement for
    track i is the direction read from track i's own stem. `conf`, if given,
    scales the step by the band eigen-gap so a frame whose masked covariance had
    no signal subspace to speak of moves the track less.

    DIVERGENCE GUARD (stated, not tuned): the refined track is never allowed to
    end a frame more than `max_move_deg` from the direction the PREVIOUS iterate
    had at that frame. If it would, the update is scaled back along the great
    circle so the move is exactly `max_move_deg`. This bounds one iteration's
    drift without ever forbidding it: N iterations can still travel N times as
    far, which is what makes the loop able to fix a swapped track at all.
    """
    n_fr, k = az_id.shape
    out_az = np.array(init_az, dtype=float).copy()
    out_el = np.array(init_el, dtype=float).copy()
    pos = np.stack([out_az[:, 0].copy(), out_el[:, 0].copy()], axis=1)
    for f in range(n_fr):
        new = pos.copy()
        for i in range(k):
            if not (np.isfinite(az_id[f, i]) and np.isfinite(el_id[f, i])):
                continue
            u = unit_vector(new[i, 0], new[i, 1])
            v = unit_vector(az_id[f, i], el_id[f, i])
            d = float(angular_error_deg(new[i, 0], new[i, 1],
                                        az_id[f, i], el_id[f, i]))
            c = max(gate_deg, 1e-6)
            a = 1.0 / (1.0 + (d / c) ** 2)
            if conf is not None:
                a *= float(np.clip(conf[f, i], 0.0, 1.0))
            wv = (1.0 - a) * u + a * v
            nrm = float(np.linalg.norm(wv))
            if nrm < 1e-9:                    # antipodal: keep the track
                continue
            cand = angles_from_vector(wv / nrm)
            # damping against the previous iterate at this frame
            ref_a, ref_e = out_az[i, f], out_el[i, f]
            mv = float(angular_error_deg(ref_a, ref_e, cand[0], cand[1]))
            if mv > max_move_deg:
                r = unit_vector(ref_a, ref_e)
                cv = unit_vector(cand[0], cand[1])
                lam = max_move_deg / mv
                # SLERP, not a normalised lerp: a chord blend at fraction lam
                # subtends MORE than lam * mv, so a lerp here would leak past
                # the bound it is supposed to enforce (measured: 30.13 deg for
                # a 30 deg cap). Rotate along the great circle instead.
                om = np.radians(mv)
                so = np.sin(om)
                if so < 1e-9:
                    continue
                bl = (np.sin((1.0 - lam) * om) * r + np.sin(lam * om) * cv) / so
                nb = float(np.linalg.norm(bl))
                if nb < 1e-9:
                    continue
                cand = angles_from_vector(bl / nb)
            new[i] = cand
        pos = new
        out_az[:, f], out_el[:, f] = pos[:, 0], pos[:, 1]
    return out_az, out_el


def refine_once(mix, stems, az_c, el_c, sr, order, dur, gate_deg=20.0,
                max_move_deg=30.0, use_conf=True, n_fft=512, bands=BANDS,
                mask_mode="ratio", mask_power=1.0, ctx=0):
    """One full E+M pass. `az_c`/`el_c` are (k, n_ctrl) on the control grid.

    The control-grid trajectory is read back onto the analysis-frame grid, the
    stems give each track its own measurement there, the Cauchy step is applied,
    and the result is interpolated back to the control grid the separator wants.
    Returns (az_c, el_c) of the same shape.
    """
    t, az_id, el_id, conf = stem_directions(mix, stems, sr, order, n_fft=n_fft,
                                            bands=bands, mask_mode=mask_mode,
                                            mask_power=mask_power, ctx=ctx)
    if len(t) == 0:
        return az_c, el_c
    k, n_ctrl = az_c.shape
    tc = np.linspace(0.0, dur, n_ctrl)
    init_az = np.stack([np.interp(t, tc, az_c[i]) for i in range(k)])
    init_el = np.stack([np.interp(t, tc, el_c[i]) for i in range(k)])
    r_az, r_el = link_identified(az_id, el_id, init_az, init_el,
                                 gate_deg=gate_deg, max_move_deg=max_move_deg,
                                 conf=conf if use_conf else None)
    out_az = np.stack([np.interp(tc, t, r_az[i]) for i in range(k)])
    out_el = np.stack([np.interp(tc, t, r_el[i]) for i in range(k)])
    return out_az, out_el
