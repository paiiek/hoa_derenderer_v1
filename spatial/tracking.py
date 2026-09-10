"""Frame-to-frame linking of per-frame direction estimates into tracks.

Moved out of `tools/eval_joint.py` because this stopped being evaluation code:
`link_frames_gated` is currently the strongest trajectory estimator this project
has (`docs/30_results/joint_estimation.md` 5), better than the learned head and
better than the truth-assisted per-frame assignment it was written to lose to.
It belongs where the training loop can reach it.

Three linkers, kept together because their differences are the measurement:

    blind    -- nearest neighbour to the last position, always accept
    tracked  -- constant-velocity prediction, gate, coast on reject.  WORSE than
                blind; kept as the recorded negative, not as an option to use
    gated    -- nearest neighbour to the last position, gate, HOLD on reject
    soft     -- the same, with the gate as a COST rather than a verdict: the track
                moves a fraction of the way to the peak, and the fraction falls
                off with distance.  `gate_deg` becomes the half-way scale instead
                of a cliff, so no new knob is introduced

The gate is the whole difference between the last two: a peak further than
`gate_deg` from where the track was is not that track, and holding still beats
following a peak that belongs to something else -- which is what happens while a
source is silent. Calibrate it on val seeds only.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .conventions import angular_error_deg, angles_from_vector, unit_vector

__all__ = ["link_frames_blind", "link_frames_tracked", "link_frames_gated",
           "link_frames_soft"]


def _cost_matrix(pos_az, pos_el, az_est_f, el_est_f, k):
    cost = np.empty((k, k))
    for i in range(k):
        for j in range(k):
            cost[i, j] = angular_error_deg(pos_az[i], pos_el[i],
                                           az_est_f[j], el_est_f[j])
    return np.nan_to_num(cost, nan=180.0)


def link_frames_blind(az_est, el_est):
    """Nearest-neighbour linking, with no reference to truth and no refusal.

    The first labelling is arbitrary -- fine, because scoring is
    permutation-invariant -- but a swap in the middle of a scene is a real error
    and is charged as one, whereas a truth-assisted assignment repairs every such
    swap for free.
    """
    n_fr, k = az_est.shape
    out_az = np.full((n_fr, k), np.nan)
    out_el = np.full((n_fr, k), np.nan)
    prev_az = prev_el = None
    for f in range(n_fr):
        if not np.isfinite(az_est[f]).any():
            continue
        if prev_az is None:
            col = np.arange(k)
        else:
            _, col = linear_sum_assignment(
                _cost_matrix(prev_az, prev_el, az_est[f], el_est[f], k))
        out_az[f] = az_est[f, col]
        out_el[f] = el_est[f, col]
        # carry the last finite direction forward, so a silent frame does not
        # break the chain of identity the tracker is built on
        prev_az = np.where(np.isfinite(out_az[f]), out_az[f],
                           prev_az if prev_az is not None else out_az[f])
        prev_el = np.where(np.isfinite(out_el[f]), out_el[f],
                           prev_el if prev_el is not None else out_el[f])
    return out_az, out_el


def link_frames_tracked(az_est, el_est, gate_deg=30.0, alpha=0.5):
    """Constant-velocity tracking with gating and coasting. MEASURED WORSE.

    Written to strengthen the classical arm; it lost to plain nearest neighbour
    in both conditions (-2.77 vs -0.92 dB anechoic, +2.76 vs +6.29 all-condition).
    Disabling the coast alone recovers -2.77 to -1.69, so coasting is about 1.1 dB
    of the deficit and predictive matching the remaining 0.8: the per-frame peaks
    jump enough that an extrapolated velocity is mostly noise, and coasting on it
    drifts away from a source that is merely quiet. Kept so the negative stays
    reproducible -- do not reach for this one.
    """
    n_fr, k = az_est.shape
    out_az = np.full((n_fr, k), np.nan)
    out_el = np.full((n_fr, k), np.nan)
    pos = None
    vel = np.zeros((k, 2))
    for f in range(n_fr):
        if not np.isfinite(az_est[f]).any():
            continue
        if pos is None:
            pos = np.stack([az_est[f], el_est[f]], axis=1)
            out_az[f], out_el[f] = az_est[f], el_est[f]
            continue
        pred = pos + vel
        pred[:, 0] = (pred[:, 0] + 180.0) % 360.0 - 180.0
        pred[:, 1] = np.clip(pred[:, 1], -90.0, 90.0)
        cost = _cost_matrix(pred[:, 0], pred[:, 1], az_est[f], el_est[f], k)
        r, c = linear_sum_assignment(cost)
        new = pred.copy()
        for i, j in zip(r, c):
            if cost[i, j] <= gate_deg and np.isfinite(az_est[f, j]):
                new[i] = (az_est[f, j], el_est[f, j])
        d = new - pos
        d[:, 0] = (d[:, 0] + 180.0) % 360.0 - 180.0
        vel = alpha * d + (1.0 - alpha) * vel
        pos = new
        out_az[f], out_el[f] = pos[:, 0], pos[:, 1]
    return out_az, out_el


def link_frames_gated(az_est, el_est, gate_deg=20.0):
    """Nearest neighbour to the last accepted position, gated, holding on reject.

    `gate_deg=180` reduces exactly to `link_frames_blind`, which is the check
    that this is the same linker plus a refusal and nothing else.
    """
    n_fr, k = az_est.shape
    out_az = np.full((n_fr, k), np.nan)
    out_el = np.full((n_fr, k), np.nan)

    pos = None
    for f in range(n_fr):
        if not np.isfinite(az_est[f]).any():
            continue
        if pos is None:
            pos = np.stack([az_est[f], el_est[f]], axis=1)
            out_az[f], out_el[f] = az_est[f], el_est[f]
            continue
        cost = _cost_matrix(pos[:, 0], pos[:, 1], az_est[f], el_est[f], k)
        r, c = linear_sum_assignment(cost)
        new = pos.copy()
        for i, j in zip(r, c):
            if cost[i, j] <= gate_deg and np.isfinite(az_est[f, j]):
                new[i] = (az_est[f, j], el_est[f, j])
        pos = new
        out_az[f], out_el[f] = pos[:, 0], pos[:, 1]
    return out_az, out_el


def link_frames_soft(az_est, el_est, gate_deg=20.0):
    """The gated linker with continuity as a COST instead of a hard verdict.

    `link_frames_gated` makes a binary decision per frame: a peak within
    `gate_deg` replaces the track outright, one outside it is discarded and the
    track holds. Both halves of that are lossy. A peak at 19 degrees is taken at
    full confidence and a peak at 21 is thrown away entirely, and a source that
    genuinely moves faster than the gate can never be followed -- the track sits
    still and the error grows without bound until the source comes back.

    Here the same Hungarian assignment is kept, but the update is a step of size

        alpha(d) = 1 / (1 + (d / gate_deg)^2)

    toward the peak, interpolated on the sphere so the wrap at +-180 degrees
    cannot manufacture motion. At d << gate this is the accept branch, at
    d >> gate it is the hold branch, and in between the track drifts toward
    evidence it is not sure of instead of ignoring it. `gate_deg` keeps its
    meaning -- it is the distance at which a peak is believed half as much -- so
    this adds no tunable the shipped arm had not already committed to.

    NOT a claim that soft beats hard: it is the fourth lever on the tracker axis
    and is measured against the gated arm on val like the other three.
    """
    return _link_soft(az_est, el_est, gate_deg, kernel="cauchy")


def link_frames_soft_kernel(az_est, el_est, gate_deg=20.0, kernel="cauchy"):
    """The same linker with a different robust weight, for the ablation.

    `cauchy` is the shipped one. It is not an arbitrary curve: with the gate as
    the scale c, alpha(d) = 1/(1+(d/c)^2) is exactly the IRLS weight of the
    Cauchy M-estimator rho(e) = (c^2/2) log(1+(e/c)^2) -- verified numerically to
    1e-10 -- so one update is one Gauss-Newton step on that loss and the gate we
    delete comes back as the robust scale. `gauss` is a different M-estimator
    weight at the same scale, and exists to answer the obvious reviewer
    question: is the result about THIS kernel, or about softness itself?

    `pda` is the probabilistic-data-association-flavoured variant: instead of
    the Hungarian partner alone, every candidate peak in the frame contributes
    to a track, weighted by the same kernel and normalised. That is the shape of
    Bar-Shalom's update without the Bayesian machinery (no clutter density, no
    detection probability, no covariance), and it is here because a reviewer who
    knows PDA will ask what the full soft association buys.

    `jpda` adds the one thing `pda` lacks: joint exclusivity. Same kernel,
    same scale, same leftover-mass convention, but association probabilities
    come from the enumerated joint events in which a peak feeds at most one
    track (Fortmann/Bar-Shalom). It exists to answer whether the `pda` loss
    is the softness or the missing exclusivity.
    """
    return _link_soft(az_est, el_est, gate_deg, kernel=kernel)


def link_frames_soft_fb(az_est, el_est, gate_deg=20.0, kernel="cauchy"):
    """Forward-backward smoothing of the soft linker.

    The shipped linker is CAUSAL, and a reviewer of a tracking paper will ask why
    -- de-rendering is an offline editing task, so a smoother costs nothing we
    care about. Run the soft update forward and again on the reversed frames,
    align the two passes' track orderings once per window (Hungarian on mean
    angular distance, because the two passes can label the same source
    differently), and average on the sphere.

    Measured, not assumed: if this buys nothing it goes in the ablation table as
    a null, which is a better answer to the question than an argument.
    """
    fa, fe = _link_soft(az_est, el_est, gate_deg, kernel)
    ba, be = _link_soft(az_est[::-1], el_est[::-1], gate_deg, kernel)
    ba, be = ba[::-1], be[::-1]
    k = az_est.shape[1]
    cost = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            d = _angdist(fa[:, i], fe[:, i], ba[:, j], be[:, j])
            cost[i, j] = np.nanmean(d) if np.isfinite(d).any() else 180.0
    r, c = linear_sum_assignment(np.nan_to_num(cost, nan=180.0))
    out_az, out_el = fa.copy(), fe.copy()
    for i, j in zip(r, c):
        for f in range(len(fa)):
            u, v = unit_vector(fa[f, i], fe[f, i]), unit_vector(ba[f, j], be[f, j])
            if not (np.isfinite(u).all() and np.isfinite(v).all()):
                continue
            w = u + v
            n = float(np.linalg.norm(w))
            if n < 1e-9:
                continue
            out_az[f, i], out_el[f, i] = angles_from_vector(w / n)
    return out_az, out_el


def _angdist(az_a, el_a, az_b, el_b):
    ua = np.stack([unit_vector(a, e) for a, e in zip(az_a, el_a)])
    ub = np.stack([unit_vector(a, e) for a, e in zip(az_b, el_b)])
    return np.degrees(np.arccos(np.clip((ua * ub).sum(-1), -1.0, 1.0)))


def _jpda_marginals(cost, az_f, el_f, weight):
    """Marginal association probabilities of the joint (exclusive) events.

    Enumerates every injective partial assignment of tracks to the finite
    peaks of this frame. Event weight = product over assigned pairs of
    `weight(d_ij)`; an unassigned track contributes a factor 1, mirroring the
    unit self-mass of the `pda` branch so that with a single track the two
    branches coincide exactly. Returns beta of shape (k, k+1) whose last
    column is the no-peak mass; rows sum to 1.
    """
    k = cost.shape[0]
    valid = [j for j in range(k) if np.isfinite(az_f[j]) and np.isfinite(el_f[j])]
    w = np.zeros((k, k))
    for i in range(k):
        for j in valid:
            w[i, j] = weight(float(cost[i, j]))
    beta = np.zeros((k, k + 1))
    total = 0.0

    def rec(i, used, prob, assign):
        nonlocal total
        if i == k:
            total += prob
            for ii, jj in enumerate(assign):
                beta[ii, jj if jj is not None else k] += prob
            return
        rec(i + 1, used, prob, assign + [None])          # track i takes no peak
        for j in valid:
            if j in used or w[i, j] <= 0.0:
                continue
            rec(i + 1, used | {j}, prob * w[i, j], assign + [j])

    rec(0, frozenset(), 1.0, [])
    return beta / max(total, 1e-300)


def _link_soft(az_est, el_est, gate_deg, kernel):
    n_fr, k = az_est.shape
    out_az = np.full((n_fr, k), np.nan)
    out_el = np.full((n_fr, k), np.nan)

    def weight(d):
        c = max(gate_deg, 1e-6)
        if kernel == "gauss":
            return float(np.exp(-0.5 * (d / c) ** 2))
        if kernel == "huber":
            # Huber M-estimator IRLS weight: quadratic inside c, linear beyond
            return 1.0 if d <= c else float(c / d)
        if kernel == "const":
            # Control for "is it robustness, or just softness?": a constant
            # step size that ignores d entirely, so the update is plain
            # exponential smoothing toward the assigned peak. 1/2 is the
            # matched constant -- it is the Cauchy weight at d = c -- so this
            # arm differs from the shipped linker only in that the weight no
            # longer falls away as the peak moves off the track.
            return 0.5
        if kernel == "gm":
            # Geman-McClure IRLS weight: redescends faster than Cauchy
            return float(1.0 / (1.0 + (d / c) ** 2) ** 2)
        return 1.0 / (1.0 + (d / c) ** 2)

    pos = None
    for f in range(n_fr):
        if not np.isfinite(az_est[f]).any():
            continue
        if pos is None:
            pos = np.stack([az_est[f], el_est[f]], axis=1)
            out_az[f], out_el[f] = az_est[f], el_est[f]
            continue
        cost = _cost_matrix(pos[:, 0], pos[:, 1], az_est[f], el_est[f], k)
        r, c = linear_sum_assignment(cost)
        new = pos.copy()
        beta = (_jpda_marginals(cost, az_est[f], el_est[f], weight)
                if kernel == "jpda" else None)
        for i, j in zip(r, c):
            if not (np.isfinite(az_est[f, j]) and np.isfinite(el_est[f, j])):
                continue
            u = unit_vector(new[i, 0], new[i, 1])
            if kernel == "jpda":
                # Joint probabilistic data association: the same kernel and the
                # same leftover-mass convention as `pda`, but the association
                # is a JOINT event -- one peak feeds at most one track and one
                # track takes at most one peak. Every injective partial map
                # track->peak is enumerated (k <= 4 here, so this is cheap),
                # scored as the product of the kernel weights of its assigned
                # pairs (an unassigned track carries the same unit mass the
                # `pda` branch gives its own position), and the per-track
                # marginals beta_ij are read off. The ONLY difference from
                # `pda` is the exclusivity; that is the point of the arm.
                # beta: (k, k+1), column k = the no-peak mass
                ws = [float(beta[i, k])]
                vs = [u]
                for jj in range(k):
                    if beta[i, jj] <= 0.0:
                        continue
                    ws.append(float(beta[i, jj]))
                    vs.append(unit_vector(az_est[f, jj], el_est[f, jj]))
                wv = np.sum([w * v for w, v in zip(ws, vs)], axis=0)
            elif kernel == "pda":
                # every peak contributes, weighted and normalised, with the
                # track's own position carrying the leftover mass -- the "no
                # usable measurement" hypothesis PDA keeps explicitly.
                ws, vs = [1.0], [u]
                for jj in range(k):
                    if not (np.isfinite(az_est[f, jj]) and np.isfinite(el_est[f, jj])):
                        continue
                    dj = float(cost[i, jj])
                    ws.append(weight(dj))
                    vs.append(unit_vector(az_est[f, jj], el_est[f, jj]))
                wsum = float(np.sum(ws))
                wv = np.sum([w * v for w, v in zip(ws, vs)], axis=0) / max(wsum, 1e-12)
            else:
                d = float(cost[i, j])
                a = weight(d)
                v = unit_vector(az_est[f, j], el_est[f, j])
                wv = (1.0 - a) * u + a * v
            nrm = float(np.linalg.norm(wv))
            if nrm < 1e-9:                 # antipodal: keep the track, do not guess
                continue
            new[i] = angles_from_vector(wv / nrm)
        pos = new
        out_az[f], out_el[f] = pos[:, 0], pos[:, 1]
    return out_az, out_el



# --------------------------------------------------------------------------
# N4 / N5 (docs/40_novelty/PLAN_NOVELTY_2026-08-28.md). Additive: nothing above
# this line is touched, so `soft`/`gate` keep the shipped paper numbers.
# --------------------------------------------------------------------------


def link_frames_soft_adapt(az_est, el_est, gate_deg=20.0, c_floor=5.0,
                           window=32, kappa=2.3849):
    """Soft linking with the robust scale c estimated ONLINE, per track.

    The shipped `link_frames_soft` is one damped IRLS step of the Cauchy
    M-estimator with the scale c fixed at the hard gate's 20 degrees. A scale
    sweep on val (NUMBERS.md X26) shows the optimum is interior (~40 deg), i.e.
    20 deg is inherited, not estimated -- exactly the kind of unargued constant
    a reviewer calls a tuned knob. Robust statistics has a standard answer:
    do not fix the scale, estimate it from the residuals.

    Per track t we keep the last `window` assigned-peak distances d (the
    residual of the measurement from the track's own position -- already
    centred at zero, since a track that is following its source has d ~ 0), and
    set

        c_t = max(c_floor, kappa * 1.4826 * median(|d|))

    1.4826 is the usual consistency factor making the MAD an unbiased estimate
    of a Gaussian sigma; kappa = 2.3849 is the standard Cauchy/Lorentzian
    tuning constant (the value giving 95% asymptotic efficiency under Gaussian
    errors for this rho), and is quoted, not fitted. Until `window` residuals
    have accumulated the track uses c = gate_deg, so a window that never
    accumulates evidence reduces exactly to the shipped linker.

    That leaves `c_floor` (a floor, so a briefly still track cannot collapse its
    own scale to zero and freeze) and `window` as the only hand-set numbers, and
    both are stated rather than swept. The claim under test is narrow: does
    letting each track find its own scale beat the single inherited 20 degrees?
    """
    n_fr, k = az_est.shape
    out_az = np.full((n_fr, k), np.nan)
    out_el = np.full((n_fr, k), np.nan)

    hist = [[] for _ in range(k)]
    pos = None
    for f in range(n_fr):
        if not np.isfinite(az_est[f]).any():
            continue
        if pos is None:
            pos = np.stack([az_est[f], el_est[f]], axis=1)
            out_az[f], out_el[f] = az_est[f], el_est[f]
            continue
        cost = _cost_matrix(pos[:, 0], pos[:, 1], az_est[f], el_est[f], k)
        r, c = linear_sum_assignment(cost)
        new = pos.copy()
        for i, j in zip(r, c):
            if not (np.isfinite(az_est[f, j]) and np.isfinite(el_est[f, j])):
                continue
            d = float(cost[i, j])
            c_t = adaptive_scale(hist[i], gate_deg, c_floor, window, kappa)
            a = 1.0 / (1.0 + (d / max(c_t, 1e-6)) ** 2)
            u = unit_vector(new[i, 0], new[i, 1])
            v = unit_vector(az_est[f, j], el_est[f, j])
            wv = (1.0 - a) * u + a * v
            nrm = float(np.linalg.norm(wv))
            hist[i].append(d)
            if len(hist[i]) > window:
                hist[i].pop(0)
            if nrm < 1e-9:
                continue
            new[i] = angles_from_vector(wv / nrm)
        pos = new
        out_az[f], out_el[f] = pos[:, 0], pos[:, 1]
    return out_az, out_el


def adaptive_scale(hist, gate_deg, c_floor=5.0, window=32, kappa=2.3849):
    """c_t from the recent residuals of one track. See `link_frames_soft_adapt`.

    Falls back to `gate_deg` until the window is full, so a short window of
    evidence never moves the scale on the strength of two or three frames.
    """
    if len(hist) < window:
        return float(gate_deg)
    return float(max(c_floor, kappa * 1.4826 * float(np.median(np.abs(hist)))))


def _assign_measurements(az_est, el_est, tr_az, tr_el):
    """Per-frame Hungarian assignment of the raw peaks to a given track set.

    Returns (m_az, m_el) of the same shape, NaN where a track has no finite
    peak in that frame.
    """
    n_fr, k = az_est.shape
    m_az = np.full((n_fr, k), np.nan)
    m_el = np.full((n_fr, k), np.nan)
    for f in range(n_fr):
        if not (np.isfinite(az_est[f]).any() and np.isfinite(tr_az[f]).any()):
            continue
        cost = _cost_matrix(tr_az[f], tr_el[f], az_est[f], el_est[f], k)
        r, c = linear_sum_assignment(cost)
        for i, j in zip(r, c):
            if np.isfinite(az_est[f, j]) and np.isfinite(el_est[f, j]):
                m_az[f, i], m_el[f, i] = az_est[f, j], el_est[f, j]
    return m_az, m_el


def _irls_smooth_track(m_az, m_el, u0, c_of_frame, lam, iters=8):
    """One track: argmin_u  sum_f rho_c(d(u_f, m_f)) + lam * sum_f ||u_f-u_{f+1}||^2.

    IRLS on the Cauchy loss: the weight of the data term is the same
    alpha(d) = 1/(1+(d/c)^2) the online linker uses, the smoothness term is
    quadratic, so each iteration is three independent tridiagonal solves (one
    per Cartesian component) and a re-normalisation back onto the sphere.
    `c_of_frame` is an array so the N4 adaptive scale can be dropped in.
    """
    from scipy.linalg import solve_banded

    n = len(m_az)
    meas = np.full((n, 3), np.nan)
    for f in range(n):
        if np.isfinite(m_az[f]) and np.isfinite(m_el[f]):
            meas[f] = unit_vector(m_az[f], m_el[f])
    have = np.isfinite(meas).all(1)
    u = u0.copy()
    if n == 1 or lam < 0:
        return u
    for _ in range(iters):
        d = np.zeros(n)
        d[have] = np.degrees(np.arccos(np.clip((u[have] * meas[have]).sum(1),
                                               -1.0, 1.0)))
        w = np.zeros(n)
        w[have] = 1.0 / (1.0 + (d[have] / np.maximum(c_of_frame[have], 1e-6)) ** 2)
        # tridiagonal system (W + lam L) x = W m, L the 1-D Laplacian
        main = w.copy()
        main[:-1] += lam
        main[1:] += lam
        lower = np.full(n, -lam)
        upper = np.full(n, -lam)
        ab = np.zeros((3, n))
        ab[0, 1:] = upper[:-1]
        ab[1] = np.maximum(main, 1e-9)
        ab[2, :-1] = lower[1:]
        rhs = np.zeros((n, 3))
        rhs[have] = w[have, None] * meas[have]
        nxt = np.stack([solve_banded((1, 1), ab, rhs[:, a]) for a in range(3)], 1)
        nrm = np.linalg.norm(nxt, axis=1, keepdims=True)
        ok = nrm[:, 0] > 1e-9
        u[ok] = nxt[ok] / nrm[ok]
    return u


def link_frames_soft_global(az_est, el_est, gate_deg=20.0, lam=1.0,
                            outer=3, adaptive=False, c_floor=5.0,
                            window=32, kappa=2.3849, robust=True):
    """OFFLINE global robust trajectory fit (N5).

    The shipped soft linker is one damped IRLS step per frame, taken causally
    and never revisited: an early bad step is carried forever. De-rendering is
    an offline editing task, so nothing forces that. Here the SAME Cauchy loss
    is minimised over the whole window at once,

        min_{u_f}  sum_f rho_c( angle(u_f, m_f) )  +  lam * sum_f ||u_f - u_{f+1}||^2

    over unit vectors, by IRLS: the robust weights alpha(d) are exactly those of
    the online linker, the smoothness term is quadratic, so each iteration is a
    tridiagonal solve per Cartesian component followed by a re-normalisation
    onto the sphere. The assignment m_f comes from the existing forward soft
    pass (`_link_soft`, untouched) and is re-run against the smoothed track for
    `outer` rounds, so a crossing the causal pass got wrong can be repaired by
    the parts of the trajectory on either side of it.

    lam is the ONE new number, in units of (unit-vector)^2 per frame; it is
    chosen on val over the pre-registered grid {0.5, 1, 2, 4} and every value
    tried is logged. lam = 0 removes the smoothness term entirely, at which
    point the fit is per-frame and reduces to the forward pass's own estimate.

    `adaptive=True` uses the N4 per-track online scale instead of gate_deg
    (tracker `softglobaladapt`).
    """
    n_fr, k = az_est.shape
    tr_az, tr_el = _link_soft(az_est, el_est, gate_deg, kernel="cauchy")
    for _ in range(max(1, outer)):
        m_az, m_el = _assign_measurements(az_est, el_est, tr_az, tr_el)
        new_az, new_el = tr_az.copy(), tr_el.copy()
        for i in range(k):
            u0 = np.zeros((n_fr, 3))
            for f in range(n_fr):
                if np.isfinite(tr_az[f, i]) and np.isfinite(tr_el[f, i]):
                    u0[f] = unit_vector(tr_az[f, i], tr_el[f, i])
                elif f > 0:
                    u0[f] = u0[f - 1]
            nrm = np.linalg.norm(u0, axis=1)
            if not (nrm > 1e-9).any():
                continue
            u0[nrm <= 1e-9] = np.array([1.0, 0.0, 0.0])
            u0 /= np.linalg.norm(u0, axis=1, keepdims=True)
            if adaptive:
                cf = np.empty(n_fr)
                hist = []
                for f in range(n_fr):
                    cf[f] = adaptive_scale(hist, gate_deg, c_floor, window, kappa)
                    if np.isfinite(m_az[f, i]) and np.isfinite(tr_az[f, i]):
                        hist.append(float(_angdist(
                            np.array([tr_az[f, i]]), np.array([tr_el[f, i]]),
                            np.array([m_az[f, i]]), np.array([m_el[f, i]]))[0]))
                        if len(hist) > window:
                            hist.pop(0)
            else:
                # robust=False makes the data term quadratic (c -> inf, every
                # weight 1): the CONTROL that separates "the global fit helps
                # because the loss is robust" from "it helps because these
                # trajectories are smooth". Seeding and assignment are
                # unchanged, so only the loss differs.
                cf = np.full(n_fr, float(gate_deg) if robust else 1e9)
            u = _irls_smooth_track(m_az[:, i], m_el[:, i], u0, cf, lam)
            for f in range(n_fr):
                if np.isfinite(tr_az[f, i]):
                    new_az[f, i], new_el[f, i] = angles_from_vector(u[f])
        tr_az, tr_el = new_az, new_el
    return tr_az, tr_el


def link_frames_soft_bd(az_est, el_est, score=None, gate_deg=20.0, k_max=3,
                        lam=0.3, e_init=0.5, birth_score=2.6, birth_frames=25,
                        e_floor=0.25, death_frames=8, e_keep=0.5,
                        valid_mult=3.0, coh=None, birth_coh=0.0,
                        birth_flat=1.0, existence="linear", p_s=None):
    """The soft linker with track BIRTH and DEATH, so k is estimated, not given.

    The shipped `link_frames_soft` turns the association gate into a weight:
    a peak at distance d moves its track a fraction alpha(d) = 1/(1+(d/c)^2) of
    the way, with c = `gate_deg`. That softens WHICH peak a track follows but
    still assumes the number of tracks is known -- under a blind count the whole
    soft gain disappears (X28), and every counting error observed there is an
    UNDER-count: the peaks are on the sphere, no track is allotted to them.

    This extends the same one-line idea from association to existence. The front
    end always emits `k_max` peaks per frame (the picker is free, the count is
    not), every track carries an existence mass e in [0,1], and the same alpha is
    re-read as a per-frame detection probability:

        assigned track    e <- (1 - lam) e + lam alpha(d)
        unassigned track  e <- (1 - lam) e                 (alpha = 0)

    which is the deterministic (single-hypothesis, no clutter density) limit of a
    Bernoulli/PHD existence filter: the exponential-forgetting recursion left
    when the Bayes existence update is linearised around the current mass and the
    posterior is collapsed onto one track per hypothesis. Birth and death are the
    two thresholds that recursion needs and cannot invent: an unassigned peak
    whose pseudo-spectrum score exceeds `birth_score` and which persists within
    `gate_deg` for `birth_frames` consecutive frames starts a track at `e_init`;
    a track whose mass stays under `e_floor` for `death_frames` frames stops.

    With `birth_coh` > 0 a candidate must ALSO pass a single-plane-wave test
    before it can be born. `coh` comes from
    `narrowband_music_peaks_scored(..., return_coh=True)`: the MINIMUM over
    frequency bands of the peak's median-normalised pseudo-spectrum value, where
    the birth score is the MEAN of the same quantities. A direct path is above
    the median direction in every band it is audible in; a specular reflection or
    an array artefact is strong in some bands and absent in others, so its
    minimum collapses while its mean stays high. This is the evidence
    `dpd_music_peaks` thresholds per time-frequency block, read per PEAK.
    `birth_coh = 0` disables the test and reproduces run 1 of this linker exactly.

    MEASURED (synthetic val seeds): that absolute test does not discriminate --
    a picked peak is above the median direction in every band almost by
    construction, so any threshold below 0.9 is a no-op and 1.0 kills every
    birth. The discriminating statistic is the SHAPE, and it runs the other way:
    coh/score is the minimum-to-mean ratio across bands, and a genuine source is
    band-SELECTIVE (loud where it has energy, ordinary elsewhere, ratio 0.74
    median on true third sources) while a spurious peak is FLAT -- median-level
    in every band at once, ratio 0.89 -- which is what a diffuse field, a
    reverberant tail or a grating lobe looks like. `birth_flat` is the largest
    ratio a candidate may have and still be born; 1.0 accepts everything.

    k_hat is the number of tracks whose mean existence over their live frames is
    at least `e_keep`, clipped to [1, k_max]. Position updates are exactly
    `_link_soft`'s spherical interpolation, so if birth and death never fire this
    reduces to the shipped linker at k = k_max.

    One validation radius is needed that `link_frames_soft` does not have: a
    peak further than `valid_mult * gate_deg` from a track is not a measurement
    of it at all (alpha < 0.1 there), and with a variable number of tracks an
    exclusive assignment would otherwise hand a track the only peak left on the
    far side of the sphere and keep it alive on it. Outside that radius the
    track is treated as undetected in this frame.

    Trajectories are clamped to a track's live span (its first position held
    backwards, its last held forwards), because the separator downstream needs a
    direction in every frame; the birth frame is reported in `info` instead.

    Returns (out_az, out_el, info), arrays of shape (n_fr, k_hat), with
    `info` = {"k_hat", "birth", "death", "e_mean"}.
    """
    az_est = np.asarray(az_est, dtype=float)
    el_est = np.asarray(el_est, dtype=float)
    n_fr, n_pk = az_est.shape
    if score is None:
        score = np.where(np.isfinite(az_est), float(birth_score), np.nan)
    score = np.asarray(score, dtype=float)
    c = max(gate_deg, 1e-6)

    def alpha(d):
        return 1.0 / (1.0 + (d / c) ** 2)

    tracks = []          # dicts: pos, e, low, birth, death, es, traj
    cand = []            # tentative peaks awaiting confirmation

    def new_track(f, a_deg, e_deg):
        tr = {"pos": np.array([a_deg, e_deg], float), "e": e_init, "low": 0,
              "birth": f, "death": None, "es": [],
              "traj": np.full((n_fr, 2), np.nan)}
        tr["traj"][f] = tr["pos"]
        tracks.append(tr)
        return tr

    p_surv = (1.0 - lam) if p_s is None else float(p_s)

    def age(t, a, f, det=False):
        """One existence step (a = alpha, or 0 for an unassigned track).

        `existence="linear"` is the shipped recursion, the exponential
        forgetting left when the Bayes existence update is LINEARISED about the
        current mass.  The two `bernoulli` options are the exact clutter-free,
        single-hypothesis Bernoulli update (B2), for the control that says
        whether the linearisation moves k-hat at all:

            predict          r <- p_S r                    (p_S = 1 - lam)
            detected         r <- 1
            missed           r <- (1 - p_D) r / (1 - p_D r),   p_D = alpha(d)

        The mapping p_S = 1 - lam is not a fit: an UNASSIGNED track has alpha=0,
        so p_D=0, so its exact miss branch is r <- p_S r, which is identical to
        the shipped unassigned branch term for term.  The two recursions can
        therefore differ only on the ASSIGNED branch, which is exactly where
        the linearisation lives.

        `bernoulli` takes the assignment as a certain detection (r <- 1).
        `bernoulli_soft` treats it as a detection with probability alpha(d) and
        a miss with 1 - alpha(d) and mixes the two exact branches.

        Neither of those two is term-for-term comparable with the shipped
        recursion, because the shipped assigned branch carries a STEP SIZE the
        Bayes update does not have: e <- e + lam (alpha - e) moves only a
        fraction lam of the way to its target, where Bayes jumps to it.
        `bernoulli_damped` separates the two: it takes the same damped step
        toward the EXACT posterior, e <- e + lam (B(e) - e) with B the
        bernoulli_soft branch.  Since B(e) = alpha + O(p_S e), that mode
        reduces to the shipped recursion to first order in the current mass --
        which is precisely the linearisation the paper performs, so it is the
        variant that isolates the linearisation from everything else.
        """
        if existence == "linear":
            t["e"] = (1.0 - lam) * t["e"] + lam * a
        else:
            r = p_surv * t["e"]
            p_d = a if det else 0.0
            miss = ((1.0 - p_d) * r / max(1.0 - p_d * r, 1e-12)
                    if p_d > 0.0 else r)
            if not det:
                t["e"] = miss
            elif existence == "bernoulli":
                t["e"] = 1.0
            elif existence == "bernoulli_soft":
                t["e"] = a * 1.0 + (1.0 - a) * miss
            elif existence == "bernoulli_damped":
                t["e"] = t["e"] + lam * (a * 1.0 + (1.0 - a) * miss - t["e"])
            else:
                raise ValueError(f"unknown existence mode {existence!r}")
            t["e"] = float(min(max(t["e"], 0.0), 1.0))
        t["es"].append(t["e"])
        t["traj"][f] = t["pos"]
        t["low"] = t["low"] + 1 if t["e"] < e_floor else 0
        if t["low"] >= death_frames:
            t["death"] = f

    for f in range(n_fr):
        live = [t for t in tracks if t["death"] is None]
        pk = [j for j in range(n_pk)
              if np.isfinite(az_est[f, j]) and np.isfinite(el_est[f, j])]
        if not pk:
            for t in live:
                age(t, 0.0, f)
            continue
        used = set()
        if not tracks:
            # seed on the strongest peak of the first frame that has any
            j = max(pk, key=lambda j: (float(score[f, j])
                                       if np.isfinite(score[f, j]) else 0.0))
            t0 = new_track(f, az_est[f, j], el_est[f, j])
            t0["es"].append(t0["e"])
            used.add(j)
            live = []
        if live:
            cost = np.full((len(live), len(pk)), 180.0)
            for i, t in enumerate(live):
                for jj, j in enumerate(pk):
                    cost[i, jj] = angular_error_deg(t["pos"][0], t["pos"][1],
                                                    az_est[f, j], el_est[f, j])
            cost = np.nan_to_num(cost, nan=180.0)
            r, cc = linear_sum_assignment(cost)
            v_deg = valid_mult * gate_deg
            assigned = {int(i): (pk[int(jj)], float(cost[i, jj]))
                        for i, jj in zip(r, cc) if cost[i, jj] <= v_deg}
            for i, t in enumerate(live):
                if i in assigned:
                    j, d = assigned[i]
                    used.add(j)
                    a = alpha(d)
                    u = unit_vector(t["pos"][0], t["pos"][1])
                    v = unit_vector(az_est[f, j], el_est[f, j])
                    wv = (1.0 - a) * u + a * v
                    nrm = float(np.linalg.norm(wv))
                    if nrm >= 1e-9:
                        t["pos"] = np.array(angles_from_vector(wv / nrm), float)
                    age(t, a, f, det=True)
                else:
                    age(t, 0.0, f)

        # birth: unassigned peaks that are loud and persistent
        if len([t for t in tracks if t["death"] is None]) < k_max:
            for j in pk:
                if j in used:
                    continue
                s = float(score[f, j]) if np.isfinite(score[f, j]) else 0.0
                if s < birth_score:
                    continue
                ratio = None
                if (birth_coh > 0.0 or birth_flat < 1.0) and coh is not None:
                    cj = float(coh[f, j]) if np.isfinite(coh[f, j]) else 0.0
                    if birth_coh > 0.0 and cj < birth_coh:
                        continue
                    ratio = cj / max(s, 1e-9)
                hit = None
                for cd in cand:
                    if angular_error_deg(cd["pos"][0], cd["pos"][1],
                                         az_est[f, j], el_est[f, j]) <= gate_deg:
                        hit = cd
                        break
                if hit is None:
                    cand.append({"pos": np.array([az_est[f, j], el_est[f, j]]),
                                 "n": 1, "last": f,
                                 "r": [] if ratio is None else [ratio]})
                    continue
                if hit["last"] < f - 1:              # not consecutive: restart
                    hit["n"] = 0
                    hit["r"] = []
                hit["pos"] = np.array([az_est[f, j], el_est[f, j]])
                hit["n"] += 1
                hit["last"] = f
                if ratio is not None:
                    hit["r"].append(ratio)
                if hit["n"] >= birth_frames and birth_flat < 1.0 and hit["r"]:
                    # The band-shape test is applied to the candidate's WHOLE
                    # persistence window, not to each frame separately. A
                    # per-frame veto compounds: at a 38% per-frame pass rate
                    # (measured on synthetic third peaks) no candidate survives
                    # `birth_frames` frames of it, which is how val run 2 ended
                    # up estimating k=1 on 143 of 160 windows. The median over
                    # the window is the same test with the frame-to-frame noise
                    # averaged out, which is what a persistence rule is for.
                    if float(np.median(hit["r"])) > birth_flat:
                        continue
                if hit["n"] >= birth_frames:
                    t = new_track(f, az_est[f, j], el_est[f, j])
                    t["es"].append(t["e"])
                    cand = [cd for cd in cand if cd is not hit]
                    break
        cand = [cd for cd in cand if cd["last"] >= f - 1]

    if not tracks:
        return (np.full((n_fr, 1), np.nan), np.full((n_fr, 1), np.nan),
                {"k_hat": 1, "birth": [], "death": [], "e_mean": []})

    e_mean = [float(np.mean(t["es"])) if t["es"] else 0.0 for t in tracks]
    keep = [i for i, e in enumerate(e_mean) if e >= e_keep]
    if not keep:
        keep = [int(np.argmax(e_mean))]
    keep = sorted(keep, key=lambda i: -e_mean[i])[:k_max]
    keep = sorted(keep, key=lambda i: tracks[i]["birth"])
    k_hat = len(keep)

    out_az = np.full((n_fr, k_hat), np.nan)
    out_el = np.full((n_fr, k_hat), np.nan)
    for col, i in enumerate(keep):
        tr = tracks[i]["traj"]
        ok = np.where(np.isfinite(tr[:, 0]))[0]
        if len(ok) == 0:
            continue
        # a track is written every frame between birth and death, so clamping
        # the index to that live span is the whole fill
        idx = np.clip(np.arange(n_fr), ok[0], ok[-1])
        out_az[:, col] = tr[idx, 0]
        out_el[:, col] = tr[idx, 1]
    info = {"k_hat": int(k_hat),
            "birth": [int(tracks[i]["birth"]) for i in keep],
            "death": [None if tracks[i]["death"] is None else int(tracks[i]["death"])
                      for i in keep],
            "e_mean": [round(e_mean[i], 4) for i in keep]}
    return out_az, out_el, info


def _rts_1d(z, q, r, dt=1.0):
    """Fixed-interval RTS smoother for one scalar component of a CV model.

    State x = [p, v], F = [[1, dt], [0, 1]], H = [1, 0], measurement noise r,
    continuous-white-noise-acceleration process noise
    Q = q * [[dt^3/3, dt^2/2], [dt^2/2, dt]].  `z` may contain NaN: those frames
    are predict-only (no measurement), which is the standard missed-detection
    handling and is what a coasting track needs.

    Returns the smoothed position series (length n).
    """
    n = len(z)
    F = np.array([[1.0, dt], [0.0, 1.0]])
    Q = q * np.array([[dt ** 3 / 3.0, dt ** 2 / 2.0], [dt ** 2 / 2.0, dt]])
    H = np.array([[1.0, 0.0]])
    xf = np.zeros((n, 2))
    Pf = np.zeros((n, 2, 2))
    xp = np.zeros((n, 2))
    Pp = np.zeros((n, 2, 2))
    first = next((i for i in range(n) if np.isfinite(z[i])), None)
    if first is None:
        return np.asarray(z, float).copy()
    x = np.array([z[first], 0.0])
    P = np.diag([r, max(q, 1e-12) * 10.0 + r])
    for f in range(n):
        if f == 0:
            xp[f], Pp[f] = x, P
        else:
            xp[f] = F @ xf[f - 1]
            Pp[f] = F @ Pf[f - 1] @ F.T + Q
        x_, P_ = xp[f], Pp[f]
        if np.isfinite(z[f]):
            S = float((H @ P_ @ H.T)[0, 0]) + r
            K = (P_ @ H.T / S).ravel()
            x_ = x_ + K * (z[f] - float((H @ x_)[0]))
            P_ = (np.eye(2) - np.outer(K, H)) @ P_
        xf[f], Pf[f] = x_, P_
    xs = xf.copy()
    Ps = Pf.copy()
    for f in range(n - 2, -1, -1):
        Pp1 = Pp[f + 1]
        try:
            C = Pf[f] @ F.T @ np.linalg.inv(Pp1 + 1e-12 * np.eye(2))
        except np.linalg.LinAlgError:                      # pragma: no cover
            C = np.zeros((2, 2))
        xs[f] = xf[f] + C @ (xs[f + 1] - xp[f + 1])
        Ps[f] = Pf[f] + C @ (Ps[f + 1] - Pp1) @ C.T
    return xs[:, 0]


def smooth_tracks_rts(az, el, qr=1.0, dt=1.0):
    """M1: a Rauch-Tung-Striebel smoother on a constant-velocity model, applied
    to the CAUSAL soft linker's output.  The classical offline baseline.

    The paper's offline contribution (`link_frames_soft_global`) is a global
    robust fit; a tracking reviewer's first question is what the textbook
    fixed-interval smoother gives on the same tracks.  This is that baseline,
    and it is deliberately the plain one: no robust data term, no re-assignment,
    no revisiting of the association -- only Kalman filtering plus the RTS
    backward recursion on top of whatever the causal linker produced.

    State is Cartesian on the unit sphere: the three components of the direction
    vector are smoothed by three independent scalar CV smoothers and the result
    is re-normalised.  This is the standard way to avoid the +-180 deg wrap
    (an (az, el) state needs explicit unwrapping and still degenerates at the
    poles); the price is that the state leaves the sphere between the update and
    the re-normalisation, which for the small frame-to-frame motion here is the
    same small-angle identification the shipped IRLS step already makes.

    One tunable: `qr` = q / r, the process-to-measurement noise ratio (the
    absolute scale cancels in the smoother's gains, so the ratio is the whole
    parameter).  qr -> inf trusts the measurements and returns the input;
    qr -> 0 fits a great-circle constant-velocity arc through the whole window.

    Additive: nothing else in this module calls it.
    """
    az = np.asarray(az, dtype=float)
    el = np.asarray(el, dtype=float)
    n_fr, k = az.shape
    out_az, out_el = az.copy(), el.copy()
    for i in range(k):
        v = np.full((n_fr, 3), np.nan)
        for f in range(n_fr):
            if np.isfinite(az[f, i]) and np.isfinite(el[f, i]):
                v[f] = unit_vector(az[f, i], el[f, i])
        if not np.isfinite(v).any():
            continue
        s = np.stack([_rts_1d(v[:, a], q=float(qr), r=1.0, dt=dt)
                      for a in range(3)], axis=1)
        nrm = np.linalg.norm(s, axis=1)
        for f in range(n_fr):
            if nrm[f] > 1e-9 and np.isfinite(s[f]).all():
                out_az[f, i], out_el[f, i] = angles_from_vector(s[f] / nrm[f])
    return out_az, out_el


def link_frames_soft_rts(az_est, el_est, gate_deg=20.0, qr=1.0):
    """The causal soft linker followed by the RTS/CV smoother (M1 baseline)."""
    az, el = _link_soft(az_est, el_est, gate_deg, kernel="cauchy")
    return smooth_tracks_rts(az, el, qr=qr)


# --------------------------------------------------------------------------
# H (docs/40_novelty/H_pda_jpda_tune.md): TEXTBOOK PDA and JPDA.
#
# Everything above named `pda`/`jpda` is a KERNEL inside `_link_soft` -- an
# alpha-weighted multi-measurement update with no filter behind it. The arms
# below are the real thing, with the machinery the paper says the shaped arms
# lack: a per-track Kalman state on a constant-velocity model, an innovation
# covariance S, a chi-square validation gate, a Poisson clutter density and a
# detection probability, and (for JPDA) enumerated feasible joint events.
#
#   Bar-Shalom & Tse 1975 (PDA), Fortmann, Bar-Shalom & Scheffe 1983 (JPDA).
#
# Scope: these are ASSOCIATION baselines. The number of tracks is k, given, and
# tracks are born once at the first frame that has finite peaks and never die --
# exactly what the shaped arms do, so counting is not part of the comparison.
# --------------------------------------------------------------------------

# Track state is [az, el, az_dot, el_dot] in DEGREES and degrees/frame, with the
# azimuth residual wrapped to (-180, 180]. The state is not on the sphere, so
# this inherits the usual az/el distortion near the poles; the corpus is close
# to horizontal (|el| is small) and the alternative -- a Cartesian state that
# leaves the sphere between predict and update -- is the one `smooth_tracks_rts`
# already documents. The choice is stated, not tuned.
_PDA_P0_VEL = 100.0        # deg^2/frame^2, initial velocity variance
_PDA_P0_ACC = 1e-9


def _wrap180(d):
    return (d + 180.0) % 360.0 - 180.0


def _pda_gate_g2(p_gate):
    """Chi-square quantile for 2 degrees of freedom, closed form."""
    p = min(max(float(p_gate), 1e-9), 1.0 - 1e-12)
    return float(-2.0 * np.log(1.0 - p))


def _pda_matrices(q, r_deg, dt=1.0):
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    Q = np.zeros((4, 4))
    Q[0, 0] = Q[1, 1] = q * dt ** 3 / 3.0
    Q[0, 2] = Q[2, 0] = Q[1, 3] = Q[3, 1] = q * dt ** 2 / 2.0
    Q[2, 2] = Q[3, 3] = q * dt
    H = np.zeros((2, 4))
    H[0, 0] = H[1, 1] = 1.0
    R = np.eye(2) * float(r_deg) ** 2
    return F, Q, H, R


def _pda_joint_marginals(like, p_D):
    """JPDA marginals from an exhaustive enumeration of feasible joint events.

    `like[i, j]` is p_D * N(nu_ij; 0, S_i) / lambda for a validated pair and 0
    for a pair outside track i's gate. A feasible joint event assigns each track
    at most one measurement and each measurement to at most one track; its
    probability is proportional to the product of `like[i, j]` over assigned
    pairs times (1 - p_D * P_G) for every unassigned track. Returns beta of
    shape (k, m + 1); column m is the "no measurement" mass and rows sum to 1.
    """
    k, m = like.shape
    beta = np.zeros((k, m + 1))
    total = 0.0
    miss = max(1.0 - float(p_D), 1e-12)

    def rec(i, used, prob, assign):
        nonlocal total
        if i == k:
            total += prob
            for ii, jj in enumerate(assign):
                beta[ii, jj if jj is not None else m] += prob
            return
        rec(i + 1, used, prob * miss, assign + [None])
        for j in range(m):
            if j in used or like[i, j] <= 0.0:
                continue
            rec(i + 1, used | {j}, prob * like[i, j], assign + [j])

    rec(0, frozenset(), 1.0, [])
    if total <= 0.0:
        beta[:, m] = 1.0
        return beta
    return beta / total


def link_frames_pda(az_est, el_est, mode="pda", q=1.0, r_deg=5.0,
                    p_gate=0.99, clutter=1e-3, p_D=0.95, dt=1.0, n_tracks=None):
    """Textbook PDA / JPDA over the same narrowband-MUSIC peaks.

    Parameters
    ----------
    mode      : "pda" (each track associates independently) or "jpda" (feasible
                joint events enumerated, tracks and measurements one-to-one).
    q         : continuous-time process-noise intensity, deg^2/frame^3.
    r_deg     : measurement standard deviation, degrees (isotropic in az/el).
    p_gate    : gate probability P_G; the Mahalanobis gate is chi2_2(p_gate).
    clutter   : Poisson clutter density lambda, false peaks per deg^2 per frame.
    p_D       : detection probability.
    n_tracks  : number of tracks, default = the number of measurement columns.
                In the shipped arm the front end returns exactly k peaks and k
                is given, so the default is what every real run uses; the
                parameter exists so a test can add clutter columns.

    Returns (az, el) of shape `az_est.shape`, the filtered track states, in the
    same fixed track order as `_link_soft`.
    """
    if mode not in ("pda", "jpda"):
        raise ValueError(f"mode must be 'pda' or 'jpda', got {mode!r}")
    n_fr, n_col = az_est.shape
    k = int(n_col if n_tracks is None else n_tracks)
    out_az = np.full((n_fr, k), np.nan)
    out_el = np.full((n_fr, k), np.nan)
    F, Q, H, R = _pda_matrices(q, r_deg, dt)
    g2 = _pda_gate_g2(p_gate)
    lam = max(float(clutter), 1e-12)
    P_G = float(p_gate)

    x = None
    for f in range(n_fr):
        finite = [j for j in range(n_col)
                  if np.isfinite(az_est[f, j]) and np.isfinite(el_est[f, j])]
        if not finite:
            if x is not None:                       # coast: predict only
                x = x @ F.T
                P[:] = np.einsum("ab,ibc,dc->iad", F, P, F) + Q
                out_az[f], out_el[f] = x[:, 0], x[:, 1]
            continue
        if x is None:
            # track i is born on measurement column i of the first frame that
            # has any finite peak -- the same birth the shaped arms use; a
            # column that is NaN there starts on the first finite one instead.
            x = np.zeros((k, 4))
            for i in range(k):
                j = i if (i < n_col and np.isfinite(az_est[f, i])
                          and np.isfinite(el_est[f, i])) else finite[0]
                x[i, 0], x[i, 1] = az_est[f, j], el_est[f, j]
            P = np.stack([np.diag([r_deg ** 2, r_deg ** 2,
                                   _PDA_P0_VEL, _PDA_P0_VEL]) for _ in range(k)])
            P += _PDA_P0_ACC * np.eye(4)
            out_az[f], out_el[f] = x[:, 0], x[:, 1]
            continue

        # ---- predict
        xp = x @ F.T
        Pp = np.einsum("ab,ibc,dc->iad", F, P, F) + Q

        z = np.array([[az_est[f, j], el_est[f, j]] for j in finite])
        m = len(finite)
        nu = np.zeros((k, m, 2))
        S = np.zeros((k, 2, 2))
        Sinv = np.zeros((k, 2, 2))
        K = np.zeros((k, 4, 2))
        like = np.zeros((k, m))
        for i in range(k):
            S[i] = H @ Pp[i] @ H.T + R
            Sinv[i] = np.linalg.inv(S[i])
            K[i] = Pp[i] @ H.T @ Sinv[i]
            det = max(float(np.linalg.det(S[i])), 1e-30)
            for jj in range(m):
                d_az = _wrap180(z[jj, 0] - xp[i, 0])
                d_el = z[jj, 1] - xp[i, 1]
                nu[i, jj] = (d_az, d_el)
                d2 = float(nu[i, jj] @ Sinv[i] @ nu[i, jj])
                if d2 <= g2:                        # inside the validation gate
                    # parametric PDA likelihood ratio: p_D N(nu; 0, S) / lambda
                    like[i, jj] = (p_D * np.exp(-0.5 * d2)
                                   / (2.0 * np.pi * np.sqrt(det)) / lam)

        # ---- association probabilities
        if mode == "jpda":
            beta = _pda_joint_marginals(like, p_D)
        else:
            beta = np.zeros((k, m + 1))
            for i in range(k):
                den = (1.0 - p_D * P_G) + like[i].sum()
                if den <= 0.0:
                    beta[i, m] = 1.0
                    continue
                beta[i, :m] = like[i] / den
                beta[i, m] = (1.0 - p_D * P_G) / den

        # ---- update with the combined innovation and the spread term
        xn = xp.copy()
        Pn = Pp.copy()
        for i in range(k):
            b0 = float(beta[i, m])
            nu_c = (beta[i, :m, None] * nu[i]).sum(0)
            xn[i] = xp[i] + K[i] @ nu_c
            Pc = Pp[i] - K[i] @ S[i] @ K[i].T
            spread = np.zeros((2, 2))
            for jj in range(m):
                spread += beta[i, jj] * np.outer(nu[i, jj], nu[i, jj])
            spread -= np.outer(nu_c, nu_c)
            Pn[i] = b0 * Pp[i] + (1.0 - b0) * Pc + K[i] @ spread @ K[i].T
            Pn[i] = 0.5 * (Pn[i] + Pn[i].T)
        xn[:, 0] = _wrap180(xn[:, 0])
        xn[:, 1] = np.clip(xn[:, 1], -90.0, 90.0)
        x, P = xn, Pn
        out_az[f], out_el[f] = x[:, 0], x[:, 1]
    return out_az, out_el
