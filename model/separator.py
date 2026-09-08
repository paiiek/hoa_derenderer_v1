"""A trajectory-conditioned post-filter on the steered ambisonic beam.

The measured floors define this architecture rather than the other way round:

* `separation_floor.md` showed that steering at the TRUE trajectory and reading
  the beam out already gives a stem (4.5 dB at k=3, 17.5 dB at k=2 anechoic), and
  that an oracle mask bracket sits well above it. The gap is what a model has to
  earn, so the model is built to start exactly at the floor: it predicts a mask
  on the steered beam, and **a unit mask reproduces the classical readout**.
  `tests/test_model.py` asserts that identity, which is what makes "we improve on
  the floor" a statement about the same quantity rather than two measurements.

* Conditioning enters through the physics -- the beam is steered by the
  trajectory -- not by concatenating angles to a feature vector. A moving source
  moves the weights, and an undefined segment steers at nothing (zero weights).

Features per source are deliberately few: the beam's own magnitude, the omni
magnitude, their ratio, and the beam-to-omni phase difference. The ratio is the
signal that says "this bin is dominated by the look direction"; the phase term is
what tells a diffuse tail from a direct arrival. Anything more is a later
ablation, not a starting point.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .beam import sh_matrix_torch, steer_stft, steering_torch

N_FFT, HOP = 512, 128
EPS = 1e-8


def stft(x, n_fft=N_FFT, hop=HOP):
    """(B, C, T) -> (B, C, F, N) complex."""
    b, c, t = x.shape
    win = torch.hann_window(n_fft, device=x.device)
    X = torch.stft(x.reshape(b * c, t), n_fft=n_fft, hop_length=hop, window=win,
                   return_complex=True, center=True)
    return X.reshape(b, c, X.shape[-2], X.shape[-1])


def istft(X, length, n_fft=N_FFT, hop=HOP):
    win = torch.hann_window(n_fft, device=X.device)
    return torch.istft(X, n_fft=n_fft, hop_length=hop, window=win, center=True,
                       length=length)


def resample_traj(az, el, n_frames):
    """Control-rate trajectory (B, K, C) -> STFT-frame rate (B, K, N).

    Nearest-neighbour on purpose: linear interpolation across a NaN hole would
    invent a direction inside a segment the data says is undefined.
    """
    b, k, c = az.shape
    idx = torch.linspace(0, c - 1, n_frames, device=az.device).round().long()
    return az[..., idx], el[..., idx]


class MaskNet(nn.Module):
    """Per-source mask predictor. Sources share weights and are batched."""

    def __init__(self, n_feat=4, hidden=128, n_layers=2, film=False):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(n_feat, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
        )
        self.gru = nn.GRU(32 * ((N_FFT // 2 + 1) // 4), hidden, n_layers,
                          batch_first=True, bidirectional=True)
        self.pool = nn.AvgPool2d((4, 1))
        self.out = nn.Linear(2 * hidden, N_FFT // 2 + 1)
        # FiLM on the frame's direction. The direction already reaches the network
        # implicitly, through which way the beam was pointed -- but only as
        # whatever survived the beamforming, and the mask net has no way to know
        # HOW confident that steering was or where it sat on the sphere. A
        # trajectory is a time-varying direction, so the natural place to inject
        # it is per frame, which is what FiLM does and a fixed feature stack
        # cannot. Modulating the 32 conv channels (broadcast over frequency)
        # keeps this at 4k parameters rather than the 500k it would cost after
        # the pool.
        self.film = nn.Sequential(
            nn.Conv1d(3, 64, 1), nn.LeakyReLU(0.1), nn.Conv1d(64, 64, 1),
        ) if film else None

    def forward(self, feat, dirs=None):
        # feat: (B, n_feat, F, N); dirs: (B, 3, N) unit vectors per frame
        h = self.enc(feat)
        if self.film is not None and dirs is not None:
            g, b_ = self.film(dirs).chunk(2, dim=1)          # (B, 32, N) each
            h = h * (1.0 + g.unsqueeze(2)) + b_.unsqueeze(2)
        h = self.pool(h)                      # (B, 32, F/4, N)
        b, c, f, n = h.shape
        h = h.permute(0, 3, 1, 2).reshape(b, n, c * f)
        h, _ = self.gru(h)
        m = self.out(h).permute(0, 2, 1)       # (B, F, N)
        return torch.nn.functional.softplus(m)


class TrajectorySeparator(nn.Module):
    def __init__(self, order=5, hidden=128, film=False, ar=False, ar_detach=False):
        super().__init__()
        self.order = int(order)
        self.ar = bool(ar)
        self.ar_detach = bool(ar_detach)
        self.net = MaskNet(n_feat=5 if ar else 4, hidden=hidden, film=film)

    def beams(self, mixture, az, el):
        """Steered beam and omni STFTs. Returns (B,K,F,N) complex, (B,F,N), dirs."""
        X = stft(mixture)                                   # (B,C,F,N)
        n_frames = X.shape[-1]
        az_f, el_f = resample_traj(az, el, n_frames)         # (B,K,N)
        b, k, _ = az_f.shape
        # the differentiable path: identical to the numpy one to 1e-5
        # (tests/test_beam.py) and the only one a gradient can reach the
        # trajectory through, which joint training needs
        w = steering_torch(az_f.reshape(b * k, -1), el_f.reshape(b * k, -1),
                           self.order)                       # (B*K, N, C)
        Xr = X.unsqueeze(1).expand(-1, k, -1, -1, -1).reshape(b * k, *X.shape[1:])
        B = steer_stft(Xr, w).reshape(b, k, X.shape[-2], n_frames)
        # unit vectors per frame, as the conditioning signal for FiLM. NaN means
        # "no direction here", and it must render as a defined value or the mask
        # net receives NaN and poisons the whole batch -- zeros, matching what
        # render_moving does with an undefined direction.
        a = torch.deg2rad(torch.nan_to_num(az_f.reshape(b * k, -1)))
        e = torch.deg2rad(torch.nan_to_num(el_f.reshape(b * k, -1)))
        dirs = torch.stack([torch.cos(e) * torch.cos(a),
                            torch.cos(e) * torch.sin(a),
                            torch.sin(e)], dim=1)            # (B*K, 3, N)
        return B, X[:, 0], dirs

    def forward(self, mixture, az, el, mask=True):
        B, W, dirs = self.beams(mixture, az, el)
        if not mask:                       # the classical floor, exactly
            return B
        b, k, f, n = B.shape
        Wx = W.unsqueeze(1).expand_as(B)
        mb, mw = B.abs(), Wx.abs()
        # cos of the beam-to-omni phase difference, WITHOUT torch.angle. The
        # identity is exact -- Re(B conj(W)) / (|B||W|) -- and the difference is
        # the gradient: angle() is undefined at zero and returns NaN there, which
        # is invisible while az/el are constants (no gradient reaches it) and
        # fatal the moment they are not. Joint training is the first thing to
        # backpropagate through this, and it died on the first reverberant batch
        # containing an exactly-zero beam bin.
        cos_dphi = (B.real * Wx.real + B.imag * Wx.imag) / (mb * mw + EPS)
        feat = torch.stack([
            torch.log(mb + EPS),
            torch.log(mw + EPS),
            torch.log(mb + EPS) - torch.log(mw + EPS),
            cos_dphi,
        ], dim=2).reshape(b * k, 4, f, n)

        if not self.ar:
            m = self.net(feat, dirs).reshape(b, k, f, n)
            return B * m

        # Autoregressive feedback: the network sees what it already recovered one
        # frame ago. The point is that our conditioning is ESTIMATED, so guidance
        # is worst exactly where the previous output is most informative -- a
        # source that is briefly mis-steered has still been separated a frame ago.
        #
        # Two passes rather than a real recurrence over frames ("deep stacking"):
        # pass one runs with the feedback channel zeroed, pass two feeds pass
        # one's own magnitudes back, shifted by a frame so nothing sees its own
        # output. This keeps training parallel over frames, which a true
        # frame-by-frame recurrence would not.
        zero = torch.zeros(b * k, 1, f, n, device=B.device, dtype=feat.dtype)
        m1 = self.net(torch.cat([feat, zero], 1), dirs).reshape(b, k, f, n)
        prev = (B * m1).abs().reshape(b * k, 1, f, n)
        prev = torch.log(torch.cat([torch.zeros_like(prev[..., :1]),
                                    prev[..., :-1]], dim=-1) + EPS)
        m = self.net(torch.cat([feat, prev.detach() if self.ar_detach else prev], 1),
                     dirs).reshape(b, k, f, n)
        return B * m

    def separate(self, mixture, az, el, length, mask=True):
        S = self.forward(mixture, az, el, mask=mask)
        return self.to_time(S, length)

    @staticmethod
    def to_time(S, length):
        b, k, f, n = S.shape
        y = istft(S.reshape(b * k, f, n), length=length)
        return y.reshape(b, k, length)


def reencode_stft(S, az, el, order):
    """Re-render estimated stem STFTs at their estimated directions.

    S: (B, K, F, N) complex stem spectra -- exactly what `TrajectorySeparator.
    forward` returns. az/el: control-rate degrees (B, K, C). Returns the
    ambisonic mixture the estimates imply, (B, C_ch, F, N) complex.

    Encoding uses the same SN3D/ACN matrix as `spatial.conventions.encode`, NOT
    the unit-norm steering vector: steering answers "how do I look there", and
    the physical question here is "what would this stem, placed there, have
    written into the channels". The two differ by a per-direction scale, which is
    precisely the quantity a consistency term must not be free to absorb.

    A NaN direction contributes nothing rather than north, matching
    `steering_torch` and `render_moving`.
    """
    n_frames = S.shape[-1]
    az_f, el_f = resample_traj(az, el, n_frames)
    ok = (torch.isfinite(az_f) & torch.isfinite(el_f)).unsqueeze(-1)
    y = sh_matrix_torch(torch.deg2rad(torch.nan_to_num(az_f)),
                        torch.deg2rad(torch.nan_to_num(el_f)), order)  # (B,K,N,C)
    y = y * ok
    return torch.einsum("bkfn,bknc->bcfn", S, y.to(S.dtype))


def self_consistency_loss(S, az, el, mixture, order, eps=EPS):
    """|| re-encode(s_hat, tau_hat) - mix ||, scale-invariant, in dB.

    The only term in this system that constrains the stems and the trajectory
    JOINTLY without a label: a stem recovered correctly but placed wrong
    re-renders into the wrong channels, and the residual sees it. The stem loss
    cannot -- it compares dry signals, where direction has already been divided
    out (that is the whole content of `joint_training.md` §3b, the angle metric
    not moving while the stems improve).

    Scale-invariant over the whole scene, one gain for all channels, so the term
    cannot be paid off by making everything quieter, and so a corpus whose
    absolute HOA gain is a per-channel unknown (`B4_HOA_CALIBRATION.md`) is not
    being asked to match a level it never had. Reverberation and the corpus's
    per-channel gains still make perfect consistency unreachable; this is a
    regulariser on the direct path, not a reconstruction objective.
    """
    X = stft(mixture)                                    # (B, C, F, N)
    Xh = reencode_stft(S, az, el, order)
    b = X.shape[0]
    xr, xh = X.reshape(b, -1), Xh.reshape(b, -1)
    # least-squares real gain between the two complex fields, per scene
    num = (xh.conj() * xr).sum(-1).real
    den = (xh.abs() ** 2).sum(-1) + eps
    a = (num / den).clamp(-1e3, 1e3)
    res = xr - a.unsqueeze(-1) * xh
    ratio = (res.abs() ** 2).sum(-1) / ((xr.abs() ** 2).sum(-1) + eps)
    return (10 * torch.log10(ratio + eps)).mean()


def ci_sdr(est, ref, taps=512, eps=EPS):
    """Convolutive-transfer-function-invariant SDR (Boeddeker et al., arXiv:2011.15003).

    SI-SDR projects the estimate onto the single direction of the reference, so
    any filtering of the reference counts as error. Our estimate is a *beamformed*
    signal -- a filtered version of the dry stem by construction -- so SI-SDR
    charges us for the one thing the beamformer is supposed to do, and spends the
    model's capacity flattening a transfer function nobody asked about.

    CI-SDR projects onto the span of `taps` DELAYED copies of the reference
    instead, i.e. it allows a short FIR between the two before measuring. Setting
    taps=1 recovers SI-SDR exactly, and since the subspace only grows with taps,
    CI-SDR >= SI-SDR always -- an inequality worth asserting, because in this
    project every scoring bug so far announced itself as an impossible value.

    `est`, `ref`: (..., T).
    """
    est = est - est.mean(-1, keepdim=True)
    ref = ref - ref.mean(-1, keepdim=True)
    t = est.shape[-1]
    n = 1 << (2 * t - 1).bit_length()          # next power of two >= 2T
    R = torch.fft.rfft(ref, n=n)
    E = torch.fft.rfft(est, n=n)

    # autocorrelation of the reference -> Toeplitz Gram of the delayed copies
    ac = torch.fft.irfft(R * R.conj(), n=n)[..., :taps]
    # cross-correlation <shifted ref, est> at lags 0..taps-1
    xc = torch.fft.irfft(E * R.conj(), n=n)[..., :taps]

    idx = torch.arange(taps, device=est.device)
    gram = ac[..., (idx[None, :] - idx[:, None]).abs()]
    gram = gram + eps * torch.eye(taps, device=est.device, dtype=gram.dtype) * \
        gram[..., 0, 0].unsqueeze(-1).unsqueeze(-1).clamp_min(eps)
    h = torch.linalg.solve(gram, xc.unsqueeze(-1)).squeeze(-1)

    H = torch.fft.rfft(h, n=n)
    target = torch.fft.irfft(R * H, n=n)[..., :t]
    noise = est - target
    return 10 * torch.log10((target ** 2).sum(-1).clamp_min(eps)
                            / (noise ** 2).sum(-1).clamp_min(eps))


def ci_sdr_loss(est, ref, valid, taps=512, eps=EPS):
    """Negative CI-SDR, averaged over the real sources only.

    Same interface and same padded-slot handling as `si_sdr_loss`, so the two are
    interchangeable in the training loop and a run differs in one flag.
    """
    b, k, t = est.shape
    v = ci_sdr(est.reshape(b * k, t), ref.reshape(b * k, t), taps=taps, eps=eps)
    v = v.reshape(b, k)
    w = valid / valid.sum().clamp(min=1.0)
    return -(v * w).sum(), v


def sa_sdr(est, refs, eps=EPS):
    """Source-aggregated SDR: one global ratio over all outputs at once.

    von Neumann, Boeddeker et al., arXiv:2110.15581. Where SI-SDR is a mean of
    per-source ratios, this sums numerators and denominators first:

        SA-SDR = 10 log10( sum_k ||s_k||^2 / sum_k ||s_k - s_hat_k||^2 )

    We need it because our scoring lets over-counting be FREE -- extra outputs are
    discarded, so a system could emit k_max slots always and never pay. Here every
    output is in the sum, so a spurious source's whole energy lands in the error
    term. Under-counting is charged the same way, by a missing estimate leaving
    its reference's energy unexplained. Zero-pad whichever side is short and the
    metric stays defined at unequal cardinality, which SI-SDR is not.

    Deliberately NOT the paraphrased P-SI-SNR of arXiv:2011.12022: that paper's
    exact penalty term could not be read, and a metric implemented from someone's
    summary of a formula is a metric nobody can check.

    `est` (Ke, T), `refs` (K, T). Scale is NOT normalised per source -- that is
    the point; a per-source scale factor is what hides a spurious output.
    """
    est = est - est.mean(-1, keepdim=True)
    refs = refs - refs.mean(-1, keepdim=True)
    ke, k = est.shape[0], refs.shape[0]
    n = max(ke, k)
    if ke < n:
        est = torch.cat([est, est.new_zeros(n - ke, est.shape[-1])], 0)
    if k < n:
        refs = torch.cat([refs, refs.new_zeros(n - k, refs.shape[-1])], 0)
    # ONE global scale for the whole output set, fitted least-squares. The
    # separator is trained with a scale-invariant loss, so an overall gain
    # convention is not an error and should not be charged; a PER-SOURCE scale
    # would be, because that is exactly the freedom that lets a spurious output
    # be shrunk to nothing at scoring time.
    a = (est * refs).sum() / ((est * est).sum() + eps)
    est = a * est
    num = (refs ** 2).sum()
    den = ((refs - est) ** 2).sum()
    return 10 * torch.log10((num + eps) / (den + eps))


def si_metrics(est, refs, eps=EPS):
    """Scale-invariant SDR / SIR / SAR for one estimate against all references.

    SI-SDR alone cannot tell "leaky but undistorted" from "clean but artefacted",
    and for de-rendering LEAKAGE is the failure that matters: leaked energy is
    re-spatialised to the wrong place, which is the whole product. This is the
    decomposition of Le Roux et al. (arXiv:1811.02508): project the estimate onto
    the span of the references, split that projection into the target's own
    direction and the other sources', and call the rest artefact.

    `est` is (T,), `refs` is (K, T) with row `target` as the intended source.
    Returns (si_sdr, si_sir, si_sar) in dB for target index 0.
    """
    est = est - est.mean(-1, keepdim=True)
    refs = refs - refs.mean(-1, keepdim=True)
    s = refs[0]
    a = (est * s).sum() / ((s * s).sum() + eps)
    target = a * s

    # projection onto the span of every reference, solved as least squares so
    # correlated stems (which is exactly when SI-SDR misleads) stay handled
    G = refs @ refs.transpose(-1, -2)
    G = G + eps * torch.eye(G.shape[0], device=G.device, dtype=G.dtype)
    c = torch.linalg.solve(G, refs @ est)
    proj = c @ refs

    interf = proj - target
    artif = est - proj
    p_t = (target ** 2).sum() + eps
    return (10 * torch.log10(p_t / ((interf + artif) ** 2).sum().clamp_min(eps)),
            10 * torch.log10(p_t / (interf ** 2).sum().clamp_min(eps)),
            10 * torch.log10(p_t / (artif ** 2).sum().clamp_min(eps)))


def si_sdr_loss(est, ref, valid, eps=EPS):
    """Negative SI-SDR, averaged over the real sources only.

    Padded source slots carry `valid = 0` and must not contribute -- a zero
    reference would otherwise produce a meaningless term and a NaN gradient.
    """
    est = est - est.mean(-1, keepdim=True)
    ref = ref - ref.mean(-1, keepdim=True)
    dot = (est * ref).sum(-1, keepdim=True)
    energy = (ref * ref).sum(-1, keepdim=True) + eps
    proj = dot / energy * ref
    noise = est - proj
    ratio = (proj.pow(2).sum(-1) + eps) / (noise.pow(2).sum(-1) + eps)
    sisdr = 10 * torch.log10(ratio)
    w = valid / valid.sum().clamp(min=1.0)
    return -(sisdr * w).sum(), sisdr
