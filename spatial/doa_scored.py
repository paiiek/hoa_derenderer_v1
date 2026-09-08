"""N3's handle on a scored narrowband-MUSIC front end.

The association scorer needs one thing the shipped `narrowband_music_peaks`
does not return: the pseudo-spectrum height each peak was picked at. MUSIC
already knows how confident it is in a peak -- a tall, sharp lobe versus a
shallow one picked only because k peaks had to be returned -- and the fixed
Cauchy weight alpha(d) = 1/(1+(d/c)^2) is blind to it.

`spatial.doa.narrowband_music_peaks_scored` (added for the N1 leg) is exactly
that function, so this module is a one-line delegation to it rather than a
second copy. The local fallback below exists only so this leg does not break if
that additive twin moves; it is byte-for-byte the same loop, and
`tests/test_assoc_scorer.py::test_scored_front_end_matches_narrowband_music`
pins whichever one is in force against the original estimator.
"""
from __future__ import annotations

import numpy as np

from .conventions import unit_vector
from .doa import HOP, WIN, grid_642, n_channels_for, sh_matrix

try:                                    # the shared implementation, preferred
    from .doa import narrowband_music_peaks_scored as _shared
except ImportError:                     # pragma: no cover - fallback only
    _shared = None


def narrowband_music_peaks_scored_n3(*a, **kw):
    """`narrowband_music_peaks`, plus the combined pseudo-spectrum height.

    Returns (t, az, el, score); `score` has the shape of `az` and is the
    band-averaged, per-band median-normalised pseudo-spectrum value at each
    picked direction, so 1.0 is "as strong as the median direction in this
    frame" and a well-separated source sits far above it.
    """
    if _shared is not None:
        return _shared(*a, **kw)
    return _local(*a, **kw)


def _local(x, sr, order, k, n_dir: int = 642, cone_deg: float = 30.0,
           k_sub: int = 3, n_fft: int = 512,
           bands=((4, 36), (36, 84), (84, 164), (164, 256))):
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
    score = np.full((n_fr, k), np.nan)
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
            spec += p / max(float(np.median(p)), 1e-20)
            used += 1
        if not used:
            continue
        picked, heights = [], []
        p = spec.copy()
        for _ in range(k):
            g = int(np.argmax(p))
            picked.append(g)
            heights.append(float(spec[g]))       # height BEFORE the cone blanking
            p[dirs @ dirs[g] > np.cos(np.radians(cone_deg))] = -np.inf
        az[f] = gaz[picked]
        el[f] = gel[picked]
        score[f] = np.array(heights) / max(float(used), 1.0)
    return t, az, el, score
