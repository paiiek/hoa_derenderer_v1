#!/usr/bin/env python3
"""An EXTERNAL, published learned front end, used as a check on our own.

The learned arm this paper reports as losing is one we trained ourselves, and a
reviewer is entitled to answer "you built a weak learned baseline and beat it".
This module puts a published model in the same slot: PSELDNets (multi-ACCDOA
HTS-AT, DataSynthSELD-pretrained checkpoint `mACCDOA-HTSAT-0.567.ckpt`), loaded
through the wrapper already used in the vid2spatial C3 leg.

Fairness rules, stated because each one could otherwise be an unfair advantage:

  * It gets OUR best linker. The k per-frame picks are associated with exactly
    the soft cost the paper proposes, so this comparison isolates the front end
    and never rewards our linker twice.
  * It only sees FOA. The model is a first-order model, so it reads the first
    four ACN channels of a third-order mixture. That is LESS evidence than our
    classical arm gets, and it is a caveat printed with the number, not hidden.
  * The convention constant (azimuth sign and offset) is fitted on VAL only, and
    it is one global constant for the whole corpus, never per window.

Its per-frame output is multi-ACCDOA (T, 3 tracks, 3 xyz, C classes); we take
the k largest (track, class) magnitudes per frame. We deliberately do NOT run
the baseline's 15-degree unification step -- that is the very hard-threshold
decision this paper is about, and forcing it here would import our own thesis
into the baseline.
"""
import sys

import numpy as np

_WRAP = "/home/seung/mmhoa/icassp2027/spike_week12/C3_full"
_NET = None


def _net(device):
    global _NET
    if _NET is None:
        if _WRAP not in sys.path:
            sys.path.insert(0, _WRAP)
        from pseldnet_infer import PSELDnet  # noqa: E402
        _NET = PSELDnet(device=device)
    return _NET


def pseldnet_topk(mix, sr, k, n_ctrl, device="cuda:0", az_sign=1.0, az_offset=0.0):
    """k trajectories on the control grid from the external model.

    `mix` is (N, n_ch) ACN [W, Y, Z, X, ...] at `sr`; only the first four
    channels are read. Returns (az, el) of shape (k, n_ctrl) in degrees, or None
    if the model produced nothing usable.
    """
    import torch

    net = _net(device)
    foa = np.ascontiguousarray(mix[:, :4].T.astype(np.float32))
    dur = mix.shape[0] / sr
    with torch.no_grad():
        x = torch.as_tensor(foa)
        import torchaudio
        if sr != 24000:
            x = torchaudio.functional.resample(x, sr, 24000)
        # TILE to the model's native clip, never zero-pad. Measured on a
        # STARSS23 control: a 4 s clip zero-padded to 10 s leaves the model
        # confident on 39% of frames, tiled it stays at 100%. Zero-padding would
        # have handicapped the external baseline and made our own arm look good
        # for a reason that has nothing to do with front ends.
        n_tgt = int(round(10.0 * 24000))
        if x.shape[1] >= n_tgt:
            x = x[:, :n_tgt]
        else:
            x = x.repeat(1, int(np.ceil(n_tgt / x.shape[1])))[:, :n_tgt]
        feat = net.ext(x.unsqueeze(0).to(net.device))
        out = net.model(feat)["multi_accdoa"][0].cpu().numpy()
    tf, c = out.shape[0], net.nb_classes
    acc = out.reshape(tf, 3, 3, c)                 # (T, track, xyz, class)
    mag = np.sqrt((acc ** 2).sum(axis=2))          # (T, track, class)
    # only the frames covering the scored window; the rest is the pad
    keep = max(1, int(round(tf * dur / 10.0)))
    acc, mag = acc[:keep], mag[:keep]
    flat = mag.reshape(keep, -1)
    order = np.argsort(-flat, axis=1)[:, :k]       # k strongest (track, class)
    tr, cl = np.unravel_index(order, (3, c))
    fr = np.arange(keep)[:, None]
    vec = acc[fr, tr, :, cl]                       # (T, k, 3)
    vx, vy, vz = vec[..., 0], vec[..., 1], vec[..., 2]
    az = az_sign * np.degrees(np.arctan2(vy, vx)) + az_offset
    az = (az + 180.0) % 360.0 - 180.0
    el = np.degrees(np.arctan2(vz, np.hypot(vx, vy)))
    if not np.isfinite(az).any():
        return None
    # how confident the model is that anything is there at all. On STARSS23 --
    # its own domain -- the top multi-ACCDOA magnitude averages ~1.1 and 100% of
    # frames clear 0.5. Recording it here separates "detects but mislocalises"
    # from "detects nothing", which are very different reviewer answers.
    top = mag.reshape(keep, -1).max(axis=1)
    globals()["LAST_ACTIVITY"] = (float(top.mean()), float((top > 0.5).mean()))
    # the model runs at 10 Hz; put it on the control grid by nearest frame
    idx = np.clip(np.round(np.linspace(0, keep - 1, n_ctrl)).astype(int), 0, keep - 1)
    return az[idx].T.copy(), el[idx].T.copy()      # (k, n_ctrl)


def last_activity():
    """(mean top magnitude, fraction of frames above 0.5) for the last call."""
    return globals().get("LAST_ACTIVITY", (float("nan"), float("nan")))
