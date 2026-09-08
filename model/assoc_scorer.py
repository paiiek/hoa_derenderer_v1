"""N3 -- a tiny learned association scorer.

The paper's negative result is that a 14.6M-parameter learned trajectory head
loses 5.16 dB to classical narrowband MUSIC plus a hand-written association
step. Its positive result is that softening that association step -- replacing
the hard 20-degree gate with the Cauchy weight alpha(d) = 1/(1+(d/c)^2) -- is
worth +0.55 dB on val. Read together they suggest a thesis worth testing rather
than asserting: *learning belongs in the association step, not in the front
end*. The front end is a well-posed estimation problem that MUSIC already
solves; association is a decision problem under uncertainty, where the
hand-written curve is a guess.

So: keep the whole classical pipeline, keep the Hungarian assignment hard, and
learn ONLY the scalar update weight alpha for the assigned (track, peak) pair,
from features a tracker can actually see. 161 parameters against the head's
14.6M -- if the thesis is right, this is where the learnable signal is.

Parameterisation. The scorer does not predict alpha directly; it predicts a
LOGIT RESIDUAL around the Cauchy weight:

    alpha = sigmoid( logit(alpha_cauchy(d)) + s * f(x) )

with the last layer zero-initialised, so an untrained scorer reproduces
`spatial.tracking._link_soft` exactly (to ~1e-6 deg, the alpha clamp) and
training starts from the shipped arm rather than from noise. That also makes the
comparison honest in the only way that matters: the learned arm can only be
better or worse than Cauchy by whatever the residual buys, and "the residual is
zero" is a reachable answer, not an excluded one.

Features (all bounded, no dataset statistics baked in):

    0  d / c                       distance to the assigned peak, gate units
    1  alpha_cauchy(d)             what the shipped curve would have said
    2  log1p(score_j) / 5          MUSIC pseudo-spectrum height of that peak
    3  score_j / sum_j' score_j'   its height relative to the frame's other peaks
    4  d_other / c                 distance from the peak to the NEAREST OTHER
                                   track -- the ambiguity the Hungarian
                                   assignment resolved by fiat
    5  alpha_prev                  the weight this track took last frame
    6  motion / c                  how far this track moved last frame
    7  k - 2                       source count (0 or 1 in this corpus)

Nothing here is truth-derived, so the scorer is usable at test time exactly as
it is at training time.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

__all__ = ["AssocScorer", "unroll_soft_learned", "link_frames_softlearn",
           "N_FEAT"]

N_FEAT = 8
_A_CLAMP = 1e-6                    # keeps logit(alpha_cauchy) finite at d = 0


class AssocScorer(nn.Module):
    """A 2-layer MLP on `N_FEAT` features, read as a logit residual on Cauchy.

    `hidden=16` gives 161 parameters. That is not a compromise forced by data;
    it is the point of the experiment. If association is where the learnable
    signal lives, a scorer four orders of magnitude smaller than the dead head
    should be able to find some of it.
    """

    def __init__(self, hidden: int = 16, out_scale: float = 2.0, drop=()):
        super().__init__()
        # `drop` zeroes the listed feature columns before the MLP sees them, so
        # an ablated scorer has the same parameter count and the same Cauchy
        # base and differs ONLY in what it is allowed to look at. Feature 1 can
        # never be dropped: it is not an input to the MLP alone, it IS the base
        # the residual is taken around, and zeroing it would change the arm
        # rather than ablate a feature.
        assert 1 not in drop, "feature 1 is the Cauchy base, not an input"
        self.drop = tuple(sorted(int(i) for i in drop))
        self.fc1 = nn.Linear(N_FEAT, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        self.out_scale = float(out_scale)
        nn.init.zeros_(self.fc2.weight)          # start exactly at Cauchy
        nn.init.zeros_(self.fc2.bias)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """feat: (..., N_FEAT) -> alpha in (0, 1), shape (...)."""
        a_c = feat[..., 1].clamp(_A_CLAMP, 1.0 - _A_CLAMP)
        base = torch.log(a_c) - torch.log1p(-a_c)
        if self.drop:
            keep = torch.ones(N_FEAT, dtype=feat.dtype, device=feat.device)
            keep[list(self.drop)] = 0.0
            feat = feat * keep
        h = torch.tanh(self.fc1(feat))
        r = self.fc2(h).squeeze(-1)
        return torch.sigmoid(base + self.out_scale * r)


def _unit_t(az_deg, el_deg):
    a, e = torch.deg2rad(az_deg), torch.deg2rad(el_deg)
    return torch.stack([torch.cos(e) * torch.cos(a),
                        torch.cos(e) * torch.sin(a),
                        torch.sin(e)], dim=-1)


def _ang_deg(u, v):
    """Angle between unit vectors, in degrees, with a gradient-safe clamp."""
    c = (u * v).sum(-1).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    return torch.rad2deg(torch.arccos(c))


def unroll_soft_learned(az_est, el_est, score, model, gate_deg=20.0,
                        dtype=torch.float64):
    """Run `_link_soft`'s update with a LEARNED alpha, differentiably.

    Same skeleton as `spatial.tracking._link_soft`: same first-frame
    initialisation, same Hungarian assignment on the angular cost between the
    track positions and this frame's peaks (hard, computed on detached values,
    so no gradient flows through the discrete decision), same spherical
    interpolation, same antipodal guard. The ONLY difference is that the step
    size comes from `model` instead of the fixed Cauchy curve.

    Returns (pos, valid, alphas): pos is (n_fr, k, 3) unit vectors with
    gradient; valid is a (n_fr,) bool array, False on frames the linker leaves
    NaN (before the first usable frame, and on frames with no finite peak, which
    `_link_soft` also leaves NaN for the caller to fill); alphas is the pair
    (learned alpha, Cauchy alpha) over every scored pair in the window, which is
    what the optional prior penalty in the trainer is computed on.
    """
    from scipy.optimize import linear_sum_assignment

    az_est = np.asarray(az_est, dtype=np.float64)
    el_est = np.asarray(el_est, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    n_fr, k = az_est.shape
    c = max(float(gate_deg), 1e-6)

    v_all = _unit_t(torch.as_tensor(az_est, dtype=dtype),
                    torch.as_tensor(el_est, dtype=dtype))          # (n_fr,k,3)
    finite = np.isfinite(az_est) & np.isfinite(el_est)

    out = [None] * n_fr
    valid = np.zeros(n_fr, dtype=bool)
    pos = None                                   # (k,3) torch, unit
    prev_alpha = np.full(k, 1.0)
    motion = np.zeros(k)
    kfeat = float(k - 2)
    a_out, a_cau = [], []                        # for the optional Cauchy prior

    for f in range(n_fr):
        if not finite[f].any():
            # `_link_soft` leaves such a frame NaN rather than carrying the
            # track forward; the caller fills it from the nearest valid frame.
            continue
        if pos is None:
            pos = v_all[f]
            out[f] = pos
            valid[f] = True
            continue
        pn = pos.detach().cpu().numpy()                       # (k,3)
        vn = v_all[f].detach().cpu().numpy()
        dot = np.clip(pn @ vn.T, -1.0, 1.0)
        cost = np.degrees(np.arccos(dot))
        cost = np.where(finite[f][None, :], cost, 180.0)
        cost = np.nan_to_num(cost, nan=180.0)
        r, cl = linear_sum_assignment(cost)

        s_f = np.nan_to_num(score[f], nan=0.0)
        s_sum = max(float(s_f[finite[f]].sum()), 1e-12)
        new = list(pos.unbind(0))
        na = prev_alpha.copy()
        nm = motion.copy()

        pairs, feats = [], []
        for i, j in zip(r, cl):
            if not finite[f, j]:
                continue
            d = float(cost[i, j])
            # distance from THIS peak to the nearest other track: how contested
            # the assignment was
            d_oth = 180.0
            for ii in range(k):
                if ii != i:
                    d_oth = min(d_oth, float(cost[ii, j]))
            pairs.append((i, j))
            feats.append([
                min(d / c, 9.0),
                1.0 / (1.0 + (d / c) ** 2),
                float(np.log1p(max(s_f[j], 0.0)) / 5.0),
                float(s_f[j] / s_sum),
                min(d_oth / c, 9.0),
                float(prev_alpha[i]),
                min(float(motion[i]) / c, 9.0),
                kfeat,
            ])
        if pairs:
            ft = torch.tensor(feats, dtype=dtype)          # (m, N_FEAT)
            av = model(ft)                                 # (m,)
            a_cau.append(ft[:, 1])
            a_out.append(av)
            for m_i, (i, j) in enumerate(pairs):
                a = av[m_i]
                wv = (1.0 - a) * pos[i] + a * v_all[f, j]
                nrm = torch.linalg.norm(wv)
                if float(nrm.detach()) < 1e-9:    # antipodal: keep the track
                    continue
                new[i] = wv / nrm
                na[i] = float(a.detach())
                nm[i] = float(_ang_deg(new[i].detach(), pos[i].detach()))
        pos = torch.stack(new, 0)
        prev_alpha, motion = na, nm
        out[f] = pos
        valid[f] = True

    alphas = (torch.cat(a_out), torch.cat(a_cau)) if a_out else (None, None)
    if pos is None:
        return None, valid, alphas
    zero = torch.zeros(k, 3, dtype=dtype)
    return (torch.stack([o if o is not None else zero for o in out], 0),
            valid, alphas)


def link_frames_softlearn(az_est, el_est, score, model, gate_deg=20.0):
    """Inference wrapper with the same (az, el) signature as the other linkers.

    Uses the same unroll the loss was computed through, so the arm that is
    evaluated and the arm that was trained are literally the same code path.
    """
    with torch.no_grad():
        pos, valid, _ = unroll_soft_learned(az_est, el_est, score, model, gate_deg)
    n_fr, k = np.asarray(az_est).shape
    out_az = np.full((n_fr, k), np.nan)
    out_el = np.full((n_fr, k), np.nan)
    if pos is None:
        return out_az, out_el
    p = pos.detach().cpu().numpy()
    az = np.degrees(np.arctan2(p[..., 1], p[..., 0]))
    el = np.degrees(np.arcsin(np.clip(p[..., 2], -1.0, 1.0)))
    out_az[valid] = az[valid]
    out_el[valid] = el[valid]
    return out_az, out_el


def global_refine_from_seed(az_est, el_est, tr_az, tr_el, gate_deg=20.0,
                            lam=4.0, outer=3):
    """N5's offline global robust fit, started from a GIVEN track set (N3+N5).

    `spatial.tracking.link_frames_soft_global` seeds itself from the Cauchy
    forward pass on its first line and is otherwise exactly this loop. Rather
    than change that function's signature while the N5 leg is live, the outer
    loop is repeated here and its two building blocks -- `_assign_measurements`
    and `_irls_smooth_track` -- are imported and reused unchanged, so the
    arithmetic that does the work is shared, not copied.

    `tests/test_assoc_scorer.py::test_global_refine_matches_soft_global` pins
    the duplication: seeded with the Cauchy forward pass, this must reproduce
    `link_frames_soft_global` exactly. If N5 changes its outer loop, that test
    fails rather than the two silently diverging.
    """
    import numpy as _np

    from spatial.conventions import angles_from_vector, unit_vector
    from spatial.tracking import _assign_measurements, _irls_smooth_track

    n_fr, k = az_est.shape
    tr_az, tr_el = tr_az.copy(), tr_el.copy()
    for _ in range(max(1, outer)):
        m_az, m_el = _assign_measurements(az_est, el_est, tr_az, tr_el)
        new_az, new_el = tr_az.copy(), tr_el.copy()
        for i in range(k):
            u0 = _np.zeros((n_fr, 3))
            for f in range(n_fr):
                if _np.isfinite(tr_az[f, i]) and _np.isfinite(tr_el[f, i]):
                    u0[f] = unit_vector(tr_az[f, i], tr_el[f, i])
                elif f > 0:
                    u0[f] = u0[f - 1]
            nrm = _np.linalg.norm(u0, axis=1)
            if not (nrm > 1e-9).any():
                continue
            u0[nrm <= 1e-9] = _np.array([1.0, 0.0, 0.0])
            u0 /= _np.linalg.norm(u0, axis=1, keepdims=True)
            cf = _np.full(n_fr, float(gate_deg))
            u = _irls_smooth_track(m_az[:, i], m_el[:, i], u0, cf, lam)
            for f in range(n_fr):
                if _np.isfinite(tr_az[f, i]):
                    new_az[f, i], new_el[f, i] = angles_from_vector(u[f])
        tr_az, tr_el = new_az, new_el
    return tr_az, tr_el
