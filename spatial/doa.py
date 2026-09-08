"""Classical direction estimation from an ambisonic signal.

Moved out of `tools/baseline_sweep.py` so that the training loop can use it: as
long as it lived in a script under `tools/`, "condition the separator on an
ESTIMATED trajectory" meant importing a sweep tool from a dataset, and the
separator went on being trained on oracle trajectories it would never see again
at test time. `tools/baseline_sweep.py` now imports from here, so the estimator
the floor is measured with and the estimator training sees are the same code.

The grid, the window and the 30-degree peak-suppression cone are the ones the
published floors were measured with (`docs/30_results/baseline_floor.md`); do
not tune them here without re-measuring those.
"""
from __future__ import annotations

import numpy as np

from .conventions import n_channels as n_channels_for, sh_matrix, unit_vector

__all__ = ["grid_642", "steered_power_peaks", "count_sources_mdl", "apml_peaks",
           "HOP", "WIN"]

HOP, WIN = 0.04, 0.08          # seconds


def grid_642(n_dir: int = 642):
    """Fibonacci direction grid, degrees. Returns (az, el)."""
    i = np.arange(n_dir) + 0.5
    el = np.degrees(np.arcsin(1 - 2 * i / n_dir))
    az = np.degrees(np.pi * (1 + 5 ** 0.5) * i) % 360.0 - 180.0
    return az, el


def count_sources_mdl(x, order, k_max: int = 3, n_snap: int = 0):
    """Blind source count from the SH covariance eigenvalues, MDL criterion.

    Wax & Kailath's information-theoretic criterion, applied to the ambisonic
    channel covariance: for each candidate d, compare the geometric and arithmetic
    means of the M-d smallest eigenvalues (equal under white noise, unequal when a
    source is hiding in them) and add a parameter-count penalty.

    This exists to break a dependency, not to be clever. The previous counter
    clustered the trajectory HEAD's slots, so the "classical" arms were handed a
    count that came from the learned model -- the arms were not independent, and
    the count moved whenever the head did (67 / 65 / 56 % across three heads).
    Eigenvalues of the mixture depend on no model at all.

    MDL is parameter-free, which is the other reason to prefer it: nothing here
    needs calibrating on a validation split, so nothing here can be tuned into
    looking good.

    **MEASURED, AND IT DOES NOT WORK HERE. Do not use it as a counter.** On val
    seeds it returns k_max for every single scene, in both conditions, so its 55%
    is the base rate of k=3 and nothing else -- a majority-class classifier. Three
    variants were tried and all three saturate identically:

      * whole-window covariance          -> always 3
      * 80 ms windows, median over frames -> always 3   (so it is not the motion)
      * per-STFT-bin narrowband covariance, median over the loudest quarter of
        bins                              -> always 3   (so it is not the bandwidth)

    The assumption that fails is the white noise subspace: with 36 channels and
    thousands of snapshots the MDL penalty is negligible against the likelihood
    term, and the tail eigenvalues are never white -- moving sources smear their
    own subspace, and `structured_stems` correlates the sources by construction at
    rho > 0. Adding a threshold to rescue it would reintroduce exactly the tunable
    knob this function existed to avoid. Kept as a recorded negative.
    """
    x = np.asarray(x, dtype=np.float64)
    m = n_channels_for(order)
    x = x[:, :m]
    n = n_snap or x.shape[0]
    R = (x.T @ x) / max(n, 1)
    ev = np.sort(np.linalg.eigvalsh(R))[::-1]
    ev = np.maximum(ev, 1e-20)

    best, best_val = 0, np.inf
    for d in range(0, min(k_max, m - 1) + 1):
        tail = ev[d:]
        g = np.exp(np.mean(np.log(tail)))
        a = np.mean(tail)
        if a <= 0:
            continue
        ll = -n * (m - d) * np.log(g / a)
        pen = 0.5 * d * (2 * m - d) * np.log(n)
        val = ll + pen
        if val < best_val:
            best, best_val = d, val
    return int(np.clip(best, 1, k_max))


def steered_power_peaks(x, sr, order, k, n_dir: int = 642, cone_deg: float = 30.0):
    """Per-frame SH beamforming; return (t, az[k], el[k]) picking k peaks.

    Frames whose omni power is more than 60 dB below the signal's peak are left
    NaN rather than given a direction -- an estimator asked for a direction in
    silence will always supply one, and charging it later is a scoring bug we
    have already paid for once (`harmonic_floor.md`).
    """
    gaz, gel = grid_642(n_dir)
    y = sh_matrix(np.radians(gaz), np.radians(gel), order)      # (G, n_ch)
    # SN3D beam weights: plain matched filter, normalised per direction
    w = y / np.linalg.norm(y, axis=1, keepdims=True)
    dirs = np.stack([unit_vector(a, e) for a, e in zip(gaz, gel)])

    n_win, n_hop = int(WIN * sr), int(HOP * sr)
    n_fr = max(0, 1 + (len(x) - n_win) // n_hop)
    t = np.empty(n_fr)
    az = np.full((n_fr, k), np.nan)
    el = np.full((n_fr, k), np.nan)
    peak_pow = float(np.max(x[:, 0] ** 2)) if len(x) else 0.0
    for f in range(n_fr):
        s = f * n_hop
        seg = x[s:s + n_win]
        t[f] = (s + n_win / 2) / sr
        if float(np.mean(seg[:, 0] ** 2)) < peak_pow * 1e-6:
            continue
        power = ((seg @ w.T) ** 2).sum(0)                        # (G,)
        picked = []
        p = power.copy()
        for _ in range(k):
            g = int(np.argmax(p))
            picked.append(g)
            # suppress a cone around the pick so peaks are distinct
            cos = dirs @ dirs[g]
            p[cos > np.cos(np.radians(cone_deg))] = -np.inf
        az[f] = gaz[picked]
        el[f] = gel[picked]
    return t, az, el


def music_peaks(x, sr, order, k, n_dir: int = 642, cone_deg: float = 30.0,
                k_sub: int = 3, deflate: bool = False):
    """`steered_power_peaks` with the readout swapped for MUSIC, nothing else.

    The subspace evidence bought the learned head +1.13 dB, and this project's
    own rule is that a method claim has to beat the STRONGEST classical arm
    (`b4_real_eval.classic_tracks`). Once MUSIC exists, the strongest classical
    arm is no longer the Bartlett one -- so the classical arm gets the same
    upgrade, and the head has to win against it or the win was the evidence's
    and not the head's.

    Deliberately the same framing, the same 642-point grid, the same 60 dB
    silence rule, and the same cone suppression as the Bartlett version, so the
    only thing that differs between the two arms is the spectrum. `k_sub`
    defaults to 3 exactly as the head's `SubspaceSpectrum` does, rather than
    being handed the scene's true count, which would make this arm an oracle the
    head is not.
    """
    gaz, gel = grid_642(n_dir)
    y = sh_matrix(np.radians(gaz), np.radians(gel), order)      # (G, n_ch)
    w = y / np.linalg.norm(y, axis=1, keepdims=True)
    dirs = np.stack([unit_vector(a, e) for a, e in zip(gaz, gel)])

    m = n_channels_for(order)
    n_win, n_hop = int(WIN * sr), int(HOP * sr)
    n_fr = max(0, 1 + (len(x) - n_win) // n_hop)
    t = np.empty(n_fr)
    az = np.full((n_fr, k), np.nan)
    el = np.full((n_fr, k), np.nan)
    peak_pow = float(np.max(x[:, 0] ** 2)) if len(x) else 0.0
    ks = int(np.clip(k_sub, 1, m - 1))
    for f in range(n_fr):
        s = f * n_hop
        seg = np.asarray(x[s:s + n_win, :m], dtype=np.float64)
        t[f] = (s + n_win / 2) / sr
        if float(np.mean(seg[:, 0] ** 2)) < peak_pow * 1e-6:
            continue
        R0 = (seg.T @ seg) / max(len(seg), 1)
        tr = max(float(np.trace(R0)), 1e-20)
        R0 = R0 / tr * m + 1e-8 * np.eye(m)

        def spectrum(R, rank):
            rank = int(np.clip(rank, 1, m - 1))
            _, V = np.linalg.eigh(R)         # ascending: first m-rank span the noise
            En = V[:, : m - rank]
            return 1.0 / np.maximum(((w @ En) ** 2).sum(1), 1e-12)

        picked = []
        if deflate:
            R = R0.copy()
            for j in range(k):
                p = spectrum(R, ks - j)
                for g_prev in picked:        # never re-report a direction already taken
                    p[dirs @ dirs[g_prev] > np.cos(np.radians(cone_deg))] = -np.inf
                g = int(np.argmax(p))
                picked.append(g)
                # project this source's steering vector out, so the next pass looks
                # at what is left rather than at the loudest thing again
                a = w[g]
                P = np.eye(m) - np.outer(a, a) / max(float(a @ a), 1e-20)
                R = P @ R @ P + 1e-8 * np.eye(m)
        else:
            p = spectrum(R0, ks)
            for _ in range(k):
                g = int(np.argmax(p))
                picked.append(g)
                cos = dirs @ dirs[g]
                p[cos > np.cos(np.radians(cone_deg))] = -np.inf
        az[f] = gaz[picked]
        el[f] = gel[picked]
    return t, az, el


def narrowband_music_peaks(x, sr, order, k, n_dir: int = 642, cone_deg: float = 30.0,
                           k_sub: int = 3, n_fft: int = 512,
                           bands=((4, 36), (36, 84), (84, 164), (164, 256))):
    """MUSIC the way MUSIC is defined -- per frequency band, not broadband.

    Why this exists. `music_peaks` builds ONE covariance from the raw time samples
    of an 80 ms window. For wideband audio that covariance is not rank-k: a single
    source spreads rank across its own spectrum, so the rank-k signal subspace
    MUSIC assumes is not there to find, and the violation gets worse as sources are
    added -- which is exactly the measured failure (4.7 deg at k=2, 19.4 deg at
    k=3). Narrowband is not an enhancement here, it is the assumption the estimator
    was derived under.

    Two things fall out of doing it per band. Averaging the covariance across the
    bins of a band is frequency smoothing, the standard decorrelation for COHERENT
    sources, which is what reverberation makes of a source and its reflections. And
    it supplies enough snapshots for a 36-channel covariance: one STFT frame gives
    one snapshot per bin, so a 32-to-92-bin band times the frames in the window is
    comfortably above 36, where a per-bin covariance would be rank-deficient and
    its noise subspace arbitrary.

    Band pseudo-spectra are combined incoherently, each normalised by its own
    median first so a loud band cannot outvote the rest.
    """
    gaz, gel = grid_642(n_dir)
    y = sh_matrix(np.radians(gaz), np.radians(gel), order)      # (G, C)
    w = y / np.linalg.norm(y, axis=1, keepdims=True)
    dirs = np.stack([unit_vector(a, e) for a, e in zip(gaz, gel)])

    m = n_channels_for(order)
    n_win, n_hop = int(WIN * sr), int(HOP * sr)
    n_fr = max(0, 1 + (len(x) - n_win) // n_hop)
    t = np.empty(n_fr)
    az = np.full((n_fr, k), np.nan)
    el = np.full((n_fr, k), np.nan)
    peak_pow = float(np.max(x[:, 0] ** 2)) if len(x) else 0.0
    ks = int(np.clip(k_sub, 1, m - 1))
    win_fn = np.hanning(n_fft)
    sub_hop = n_fft // 2

    for f in range(n_fr):
        s = f * n_hop
        seg = np.asarray(x[s:s + n_win, :m], dtype=np.float64)
        t[f] = (s + n_win / 2) / sr
        if float(np.mean(seg[:, 0] ** 2)) < peak_pow * 1e-6:
            continue
        n_sub = 1 + max(0, (len(seg) - n_fft)) // sub_hop
        if n_sub < 1:
            continue
        # (n_sub, C, F) complex -- the snapshots this window has to offer
        X = np.stack([np.fft.rfft(seg[j * sub_hop: j * sub_hop + n_fft].T * win_fn,
                                  axis=-1) for j in range(n_sub)])
        spec = np.zeros(len(gaz))
        used = 0
        for lo, hi in bands:
            hi = min(hi, X.shape[-1])
            if hi - lo < m // 2:                 # too few bins to condition R
                continue
            Xb = X[:, :, lo:hi]                                    # (n_sub, C, Fb)
            # frequency smoothing + time averaging in one contraction
            R = np.einsum("ncf,ndf->cd", Xb, Xb.conj()) / (Xb.shape[0] * Xb.shape[2])
            R = 0.5 * (R + R.conj().T)
            tr = max(float(np.real(np.trace(R))), 1e-20)
            R = R / tr * m + 1e-8 * np.eye(m)
            _, V = np.linalg.eigh(R)             # ascending
            En = V[:, : m - ks]
            q = np.maximum((np.abs(w @ En) ** 2).sum(1), 1e-12)
            p = 1.0 / q
            spec += p / max(float(np.median(p)), 1e-20)
            used += 1
        if not used:
            continue
        picked = []
        p = spec.copy()
        for _ in range(k):
            g = int(np.argmax(p))
            picked.append(g)
            p[dirs @ dirs[g] > np.cos(np.radians(cone_deg))] = -np.inf
        az[f] = gaz[picked]
        el[f] = gel[picked]
    return t, az, el


def _band_covs(seg, m, n_fft, sub_hop, bands, win_fn):
    """The per-band spatial covariances of one analysis window.

    Lifted out of `narrowband_music_peaks` unchanged so the escalation estimator
    reads the SAME evidence as the shipped one. If the expensive path saw a
    different covariance we would be comparing two front ends, not two ways of
    reading one -- and the escalation claim is specifically about the reading.
    """
    n_sub = 1 + max(0, (len(seg) - n_fft)) // sub_hop
    if n_sub < 1:
        return []
    X = np.stack([np.fft.rfft(seg[j * sub_hop: j * sub_hop + n_fft].T * win_fn,
                              axis=-1) for j in range(n_sub)])
    out = []
    for lo, hi in bands:
        hi = min(hi, X.shape[-1])
        if hi - lo < m // 2:                 # too few bins to condition R
            continue
        Xb = X[:, :, lo:hi]
        R = np.einsum("ncf,ndf->cd", Xb, Xb.conj()) / (Xb.shape[0] * Xb.shape[2])
        R = 0.5 * (R + R.conj().T)
        tr = max(float(np.real(np.trace(R))), 1e-20)
        out.append(R / tr * m + 1e-8 * np.eye(m))
    return out


def _band_confidence(R, ks):
    """How much this band's covariance actually SEPARATES a rank-ks signal space.

    The shipped estimator normalises every band by its own pseudo-spectrum median
    and adds them with equal weight, so a band whose eigenvalues are flat -- no
    signal subspace to speak of, just noise or a single dominant reflection --
    votes as loudly as a band that resolves three sources cleanly. This returns
    the eigenvalue gap at the assumed rank, `(lam_ks - lam_ks+1) / lam_ks`, in
    [0, 1]: the standard subspace-separation margin, and it needs no truth.

    It is a WEIGHT, not a gate: a band is never dropped, only down-voted, so the
    estimator degrades continuously and the arm cannot lose a band it needed.
    """
    lam = np.linalg.eigvalsh(R)                  # ascending
    m = len(lam)
    hi = lam[m - ks]                             # smallest signal eigenvalue
    nx = lam[m - ks - 1] if m - ks - 1 >= 0 else 0.0
    return float(max(hi - nx, 0.0) / max(hi, 1e-20))


def _pick_deflate(Rs, w, k, dirs, cone_deg, ks, weights=None):
    """Pick k directions by SEQUENTIAL DEFLATION instead of cone blanking.

    The shipped pick blanks a 30-degree cone after each peak, which is a spatial
    veto: it assumes whatever else is inside that cone is the same source. Under
    the 20 dB level spread this corpus has, a quiet source inside the loud one's
    cone is simply unreportable. Deflation removes the FOUND SOURCE's steering
    direction from the covariance instead -- project it out and recompute the
    pseudo-spectrum -- so a second source at 12 degrees can still be picked if its
    own energy survives the projection. It costs k eigendecompositions per band
    per frame rather than one, which is why it lives on the escalation path.

    The cone is kept as a floor at `cone_deg / 3`: without any minimum separation
    deflation happily returns the same direction twice off a residual ridge.
    """
    Rw = [R.copy() for R in Rs]
    m = w.shape[1]
    picked = []
    floor = cone_deg / 3.0
    for _ in range(k):
        spec = np.zeros(len(w))
        for bi, R in enumerate(Rw):
            _, V = np.linalg.eigh(R)
            En = V[:, : m - ks]
            p = 1.0 / np.maximum((np.abs(w @ En) ** 2).sum(1), 1e-12)
            p = p / max(float(np.median(p)), 1e-20)
            spec += p * (1.0 if weights is None else weights[bi])
        for g0 in picked:                        # only the minimum-separation floor
            spec[dirs @ dirs[g0] > np.cos(np.radians(floor))] = -np.inf
        g = int(np.argmax(spec))
        picked.append(g)
        a = w[g].conj()
        a = a / max(float(np.linalg.norm(a)), 1e-20)
        P = np.eye(m) - np.outer(a, a.conj())
        for bi in range(len(Rw)):
            Rw[bi] = P @ Rw[bi] @ P.conj().T + 1e-8 * np.eye(m)
    return picked


def _ap_ml_frame(Rs, w, k, init, n_sweep=4, dirs=None, max_move_deg=15.0):
    """Alternating-projection deterministic ML for k directions (Ziskind & Wax).

    Why this is the escalation path and peak-picking is not. MUSIC picks its k
    directions ONE AT A TIME and blanks a 30-degree cone after each -- a greedy
    read of the pseudo-spectrum that assumes the peaks are separable. That
    assumption is exactly what fails when three sources share a window: the
    measured k=3 error is 10.6 degrees against 4.7 at k=2, and narrowing the cone
    did not fix it (cone 20/15/10 all flat-to-worse), which says the cost is in
    the greedy decomposition and not in the suppression radius. Deterministic ML
    scores the k directions JOINTLY -- it maximises the mixture energy captured by
    the k-dimensional steering subspace -- so no direction is committed before the
    others are known. Its price is a k-dimensional search, and AP pays it by
    cycling one coordinate at a time from a MUSIC initialisation.

    Per coordinate update, with the other k-1 steering vectors held in A_i, the
    standard AP criterion is

        theta_i = argmax_theta  a(theta)^H P_perp R P_perp a(theta)
                                / a(theta)^H P_perp a(theta)

    with P_perp the projector orthogonal to A_i. Bands are combined incoherently
    with the same per-band median normalisation the shipped estimator uses, so a
    loud band cannot outvote the rest here either.

    `init` is the MUSIC pick. AP is a local method and inherits its basin; when
    it cannot beat the initialisation on the ML cost the caller keeps MUSIC, so
    this can only move a window if the joint cost genuinely prefers it.

    **Escalation REFINES the greedy pick, it does not re-decide it**, and that is
    a constraint the measurement forced. Unconstrained AP-ML pulls its estimates
    together -- on a 3-source probe the median pairwise separation collapsed from
    30.9 to 16.9 degrees (true 25), and with the 20 dB level spread this corpus
    actually has, the error got WORSE (4.79 -> 6.74 deg). The mechanism is in the
    criterion: deterministic ML maximises captured energy, so parking two of the k
    steering vectors on the loud source buys more likelihood than spending one on
    a source 20 dB down. Restricting each coordinate to `max_move_deg` of its own
    initialisation removes that move without adding a tunable knob -- the radius
    is half the peak-suppression cone the shipped estimator already commits to.
    """
    idx = list(init)
    m = w.shape[1]
    eye = np.eye(m)

    def cost(ids):                     # ML cost of a whole k-set, for the guard
        A = w[list(ids)].conj().T                       # (m, k)
        try:
            P = A @ np.linalg.pinv(A.conj().T @ A) @ A.conj().T
        except np.linalg.LinAlgError:
            return -np.inf
        return float(sum(np.real(np.trace(P @ R)) / max(float(np.real(np.trace(R))), 1e-20)
                         for R in Rs))

    base = cost(idx)
    for _ in range(n_sweep):
        moved = False
        for i in range(k):
            others = [idx[j] for j in range(k) if j != i]
            A = w[others].conj().T                      # (m, k-1)
            if A.shape[1]:
                Q, _ = np.linalg.qr(A)
                Pp = eye - Q @ Q.conj().T
            else:
                Pp = eye
            if dirs is not None:
                # the refinement neighbourhood of THIS source's initial pick
                near = dirs @ dirs[init[i]] >= np.cos(np.radians(max_move_deg))
            else:
                near = np.ones(len(w), bool)
            B = w.conj() @ Pp.conj().T                  # (G, m): P_perp a(theta)
            den = np.maximum(np.real(np.einsum("gc,gc->g", B, B.conj())), 1e-12)
            acc = np.zeros(len(w))
            for R in Rs:
                num = np.real(np.einsum("gc,cd,gd->g", B.conj(), R, B))
                v = num / den
                acc += v / max(float(np.median(np.abs(v))), 1e-20)
            acc = np.where(near, acc, -np.inf)
            g = int(np.argmax(acc))
            if g != idx[i] and g not in others:
                trial = list(idx)
                trial[i] = g
                # AP is only allowed to move if the JOINT cost improves. Without
                # this guard a band-normalisation artefact can walk a source off
                # its true direction and the estimator gets worse in exactly the
                # windows it was escalated for.
                c = cost(trial)
                if c > base:
                    idx, base, moved = trial, c, True
        if not moved:
            break
    return idx


def apml_peaks(x, sr, order, k, n_dir: int = 642, cone_deg: float = 30.0,
               k_sub: int = 3, n_fft: int = 512, n_sweep: int = 4,
               bands=((4, 36), (36, 84), (84, 164), (164, 256)),
               frame_mask=None, max_move_deg: float = 15.0, ctx_mult: int = 1,
               deflate_pick: bool = False, band_weight: bool = False):
    """MUSIC initialisation, then joint AP-ML refinement -- the expensive path.

    `frame_mask` escalates per FRAME rather than per window when given; the whole
    point is to spend the compute where the cheap read is unsure, and a window is
    only hard in part. Frames outside the mask keep the MUSIC answer exactly.

    `ctx_mult` widens the segment the AP-ML covariance is built from -- and ONLY
    that covariance -- to `ctx_mult` analysis windows centred on the frame. It is
    the snapshot-shortage lever. The hypothesis it tests: the k=3 failure is not
    the greedy decomposition alone but a covariance that has too few independent
    snapshots to separate three sources at 36 channels. One 80 ms window offers
    `1 + (n_win - n_fft) // (n_fft // 2)` sub-frames per band; widening the
    context multiplies that without touching the reported time resolution.

    ⚠ This BREAKS the invariant `_band_covs` was factored out to hold -- with
    `ctx_mult > 1` the expensive path no longer reads exactly the same evidence
    as the shipped one, so a win is 'more evidence AND a better reading', not a
    better reading alone. The MUSIC initialisation is deliberately left on the
    ORIGINAL single-window covariance, so escalation still only REFINES the
    greedy pick and never re-decides it; the wider covariance enters only through
    the joint ML cost. Report the distinction rather than hiding it.

    `deflate_pick` replaces the cone-blanked greedy initialisation with sequential
    deflation (`_pick_deflate`); `band_weight` replaces the equal band vote with
    the subspace-gap weight (`_band_confidence`). Both are off by default so the
    escalation arm reproduces the pre-registered run byte for byte, and both are
    levers on the SAME evidence -- unlike `ctx_mult`, they add no information.
    """
    gaz, gel = grid_642(n_dir)
    y = sh_matrix(np.radians(gaz), np.radians(gel), order)
    w = y / np.linalg.norm(y, axis=1, keepdims=True)
    dirs = np.stack([unit_vector(a, e) for a, e in zip(gaz, gel)])

    m = n_channels_for(order)
    n_win, n_hop = int(WIN * sr), int(HOP * sr)
    n_fr = max(0, 1 + (len(x) - n_win) // n_hop)
    t = np.empty(n_fr)
    az = np.full((n_fr, k), np.nan)
    el = np.full((n_fr, k), np.nan)
    peak_pow = float(np.max(x[:, 0] ** 2)) if len(x) else 0.0
    ks = int(np.clip(k_sub, 1, m - 1))
    win_fn = np.hanning(n_fft)
    n_moved = 0

    for f in range(n_fr):
        s = f * n_hop
        seg = np.asarray(x[s:s + n_win, :m], dtype=np.float64)
        t[f] = (s + n_win / 2) / sr
        if float(np.mean(seg[:, 0] ** 2)) < peak_pow * 1e-6:
            continue
        Rs = _band_covs(seg, m, n_fft, n_fft // 2, bands, win_fn)
        if not Rs:
            continue
        bw = [_band_confidence(R, ks) for R in Rs] if band_weight else None
        if bw is not None and not any(v > 0 for v in bw):
            bw = None                       # every band flat: fall back to equal
        if deflate_pick:
            picked = _pick_deflate(Rs, w, k, dirs, cone_deg, ks, weights=bw)
        else:
            spec = np.zeros(len(gaz))
            for bi, R in enumerate(Rs):
                _, V = np.linalg.eigh(R)
                En = V[:, : m - ks]
                p = 1.0 / np.maximum((np.abs(w @ En) ** 2).sum(1), 1e-12)
                p = p / max(float(np.median(p)), 1e-20)
                spec += p * (1.0 if bw is None else bw[bi])
            picked, p = [], spec.copy()
            for _ in range(k):
                g = int(np.argmax(p))
                picked.append(g)
                p[dirs @ dirs[g] > np.cos(np.radians(cone_deg))] = -np.inf
        if frame_mask is None or (f < len(frame_mask) and frame_mask[f]):
            Rs_ml = Rs
            if ctx_mult > 1:
                half = (n_win * ctx_mult) // 2
                cen = s + n_win // 2
                a0, b0 = max(0, cen - half), min(len(x), cen + half)
                wide = np.asarray(x[a0:b0, :m], dtype=np.float64)
                Rs_ml = _band_covs(wide, m, n_fft, n_fft // 2, bands, win_fn) or Rs
            ref = _ap_ml_frame(Rs_ml, w, k, picked, n_sweep=n_sweep, dirs=dirs,
                               max_move_deg=max_move_deg)
            n_moved += int(list(ref) != list(picked))
            picked = ref
        az[f] = gaz[picked]
        el[f] = gel[picked]
    return t, az, el, n_moved


def dpd_music_peaks(x, sr, order, k, n_dir: int = 642, cone_deg: float = 30.0,
                    n_fft: int = 256, sub_hop: int = 128,
                    n_bins: int = 16, n_frames: int = 4,
                    bin_step: int = 8, frame_step: int = 2,
                    thresh: float = 3.0, lo_bin: int = 4, hi_bin: int = 120,
                    soft: bool = False):
    """Direct-path dominance: use only the time-frequency blocks a single wave owns.

    Nadiri & Rafaely (IEEE TASLP 2014) for spherical arrays under high
    reverberation. Speech and music are sparse in time-frequency, so some blocks
    are dominated by one source's DIRECT path while others are a sum of that
    source and its reflections. A block owned by one plane wave has an
    approximately rank-1 smoothed covariance, and only those blocks carry a
    direction worth believing; the rest are what drags a full-band estimate off.

    So each block gets a local covariance smoothed over `n_bins` frequency bins
    and `n_frames` sub-frames -- the smoothing both decorrelates the coherent
    reflections and supplies the snapshots a 36-channel covariance needs -- and is
    kept only if its first singular value dominates the second by `thresh`. Kept
    blocks vote for the direction their principal vector matches best, and the k
    peaks are read off the accumulated histogram rather than off a spectrum.

    Why this is the arm to beat: our own measurements put the classical arm ahead
    of the learned head, and each time the arm has been strengthened the learned
    margin has shrunk. This is the strongest form the literature offers.
    """
    gaz, gel = grid_642(n_dir)
    y = sh_matrix(np.radians(gaz), np.radians(gel), order)
    w = y / np.linalg.norm(y, axis=1, keepdims=True)          # (G, C) real
    dirs = np.stack([unit_vector(a, e) for a, e in zip(gaz, gel)])

    m = n_channels_for(order)
    n_win, n_hop = int(WIN * sr), int(HOP * sr)
    n_fr = max(0, 1 + (len(x) - n_win) // n_hop)
    t = np.empty(n_fr)
    az = np.full((n_fr, k), np.nan)
    el = np.full((n_fr, k), np.nan)
    peak_pow = float(np.max(x[:, 0] ** 2)) if len(x) else 0.0
    win_fn = np.hanning(n_fft)
    hi_bin = min(hi_bin, n_fft // 2 + 1)

    for f in range(n_fr):
        s = f * n_hop
        seg = np.asarray(x[s:s + n_win, :m], dtype=np.float64)
        t[f] = (s + n_win / 2) / sr
        if float(np.mean(seg[:, 0] ** 2)) < peak_pow * 1e-6:
            continue
        n_sub = 1 + max(0, len(seg) - n_fft) // sub_hop
        if n_sub < n_frames:
            continue
        X = np.stack([np.fft.rfft(seg[j * sub_hop: j * sub_hop + n_fft].T * win_fn,
                                  axis=-1) for j in range(n_sub)])       # (n_sub,C,F)

        blocks = []
        for b0 in range(lo_bin, hi_bin - n_bins + 1, bin_step):
            for j0 in range(0, n_sub - n_frames + 1, frame_step):
                Xb = X[j0:j0 + n_frames, :, b0:b0 + n_bins]              # (J,C,K)
                Xb = Xb.transpose(1, 0, 2).reshape(m, -1)                # (C, J*K)
                blocks.append(Xb @ Xb.conj().T / Xb.shape[1])
        if not blocks:
            continue
        R = np.stack(blocks)                                             # (B,C,C)
        R = 0.5 * (R + np.conj(np.transpose(R, (0, 2, 1))))
        ev, V = np.linalg.eigh(R)                # ascending eigenvalues
        s1, s2 = ev[:, -1], ev[:, -2]
        keep = s1 > thresh * np.maximum(s2, 1e-20)
        if not keep.any():
            continue
        U1 = V[keep][:, :, -1]                                           # (B',C)
        score = np.abs(U1 @ w.T) ** 2                                    # (B',G)
        if soft:
            # Hard voting puts one count on one of 642 grid points per block, so
            # with a few hundred kept blocks the histogram is sparse and the second
            # and third peaks are read out of its noise. Accumulating each block's
            # whole matched profile, normalised so no block outvotes another, keeps
            # the surface continuous the way a spectrum is.
            votes = (score / np.maximum(score.sum(axis=1, keepdims=True), 1e-20)).sum(0)
        else:
            votes = np.bincount(np.argmax(score, axis=1),
                                minlength=len(gaz)).astype(float)
        picked = []
        p = votes.copy()
        for _ in range(k):
            g = int(np.argmax(p))
            picked.append(g)
            p[dirs @ dirs[g] > np.cos(np.radians(cone_deg))] = -np.inf
        az[f] = gaz[picked]
        el[f] = gel[picked]
    return t, az, el


def narrowband_music_peaks_scored(x, sr, order, k, n_dir: int = 642,
                                  cone_deg: float = 30.0, k_sub: int = 3,
                                  n_fft: int = 512,
                                  bands=((4, 36), (36, 84), (84, 164), (164, 256)),
                                  return_coh: bool = False):
    """`narrowband_music_peaks` plus the pseudo-spectrum value of every peak.

    Additive twin of the shipped estimator -- same grid, same band covariances,
    same normalisation, same cone-deflation peak picker -- returning one extra
    array: for each picked grid point, the combined pseudo-spectrum value there
    divided by the number of bands that contributed. Because each band is
    normalised by its own median before being summed, a score of 1 means "as
    strong as the median direction in this frame" and a well-separated source
    sits far above it. That number is what a birth/death tracker needs to decide
    whether an unassigned peak is a source or the third-best hole in a two-source
    spectrum; the shipped function does not expose it, and is left untouched so
    the paper numbers cannot move.

    With `return_coh=True` a fifth array is returned: the ACROSS-BAND
    consistency of each picked direction, defined as the MINIMUM over the
    contributing bands of that band's own median-normalised pseudo-spectrum
    value at the picked grid point (the score above is the mean of the same
    quantities). This is the single-plane-wave test in the form this front end
    can supply for free: a direct path is above the median direction in every
    band it is audible in, while a specular reflection, a grating lobe of the
    array, or a spectral-leakage artefact is strong in some bands and absent in
    others, so its minimum collapses while its mean can stay high. It is the
    same evidence `dpd_music_peaks` thresholds per time-frequency block
    (Nadiri & Rafaely), read per PEAK instead of per block, and it costs nothing
    extra because the band spectra are already summed here.

    Returns (t, az, el, score) or (t, az, el, score, coh) with every array of
    shape (n_fr, k). `return_coh=False` is the shipped path and returns exactly
    what it returned before this argument existed.
    """
    gaz, gel = grid_642(n_dir)
    y = sh_matrix(np.radians(gaz), np.radians(gel), order)      # (G, C)
    w = y / np.linalg.norm(y, axis=1, keepdims=True)
    dirs = np.stack([unit_vector(a, e) for a, e in zip(gaz, gel)])

    m = n_channels_for(order)
    n_win, n_hop = int(WIN * sr), int(HOP * sr)
    n_fr = max(0, 1 + (len(x) - n_win) // n_hop)
    t = np.empty(n_fr)
    az = np.full((n_fr, k), np.nan)
    el = np.full((n_fr, k), np.nan)
    sc = np.full((n_fr, k), np.nan)
    coh = np.full((n_fr, k), np.nan)
    peak_pow = float(np.max(x[:, 0] ** 2)) if len(x) else 0.0
    ks = int(np.clip(k_sub, 1, m - 1))
    win_fn = np.hanning(n_fft)
    sub_hop = n_fft // 2

    for f in range(n_fr):
        s = f * n_hop
        seg = np.asarray(x[s:s + n_win, :m], dtype=np.float64)
        t[f] = (s + n_win / 2) / sr
        if float(np.mean(seg[:, 0] ** 2)) < peak_pow * 1e-6:
            continue
        n_sub = 1 + max(0, (len(seg) - n_fft)) // sub_hop
        if n_sub < 1:
            continue
        X = np.stack([np.fft.rfft(seg[j * sub_hop: j * sub_hop + n_fft].T * win_fn,
                                  axis=-1) for j in range(n_sub)])
        spec = np.zeros(len(gaz))
        per_band = []
        used = 0
        for lo, hi in bands:
            hi = min(hi, X.shape[-1])
            if hi - lo < m // 2:
                continue
            Xb = X[:, :, lo:hi]
            R = np.einsum("ncf,ndf->cd", Xb, Xb.conj()) / (Xb.shape[0] * Xb.shape[2])
            R = 0.5 * (R + R.conj().T)
            tr = max(float(np.real(np.trace(R))), 1e-20)
            R = R / tr * m + 1e-8 * np.eye(m)
            _, V = np.linalg.eigh(R)
            En = V[:, : m - ks]
            q = np.maximum((np.abs(w @ En) ** 2).sum(1), 1e-12)
            p = 1.0 / q
            pn = p / max(float(np.median(p)), 1e-20)
            spec += pn
            if return_coh:
                per_band.append(pn)
            used += 1
        if not used:
            continue
        picked, vals, cvals = [], [], []
        p = spec.copy()
        for _ in range(k):
            g = int(np.argmax(p))
            picked.append(g)
            vals.append(float(spec[g]) / used)
            if return_coh:
                cvals.append(float(min(float(b[g]) for b in per_band)))
            p[dirs @ dirs[g] > np.cos(np.radians(cone_deg))] = -np.inf
        az[f] = gaz[picked]
        el[f] = gel[picked]
        sc[f] = vals
        if return_coh:
            coh[f] = cvals
    if return_coh:
        return t, az, el, sc, coh
    return t, az, el, sc
