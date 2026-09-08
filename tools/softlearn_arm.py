#!/usr/bin/env python3
"""The `softlearn` classical arm: narrowband MUSIC + the LEARNED association step.

Kept in its own module so that `b4_real_eval.classic_tracks` needs only a single
added early-return and none of the frozen paper arms are touched. Everything
after the linker -- the NaN fill from the nearest valid frame, the interpolation
onto the separator's control grid, the `filled` fraction -- is the same
arithmetic `classic_tracks` performs for every other tracker, so the only thing
that differs between `soft` and `softlearn` in the reported numbers is where
alpha comes from.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.assoc_scorer import (AssocScorer, global_refine_from_seed,  # noqa: E402
                                link_frames_softlearn)
from spatial.doa_scored import narrowband_music_peaks_scored_n3  # noqa: E402

_CACHE = {}


def load_scorer(ckpt):
    if ckpt not in _CACHE:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        m = AssocScorer(hidden=ck["hidden"], out_scale=ck["out_scale"],
                        drop=tuple(ck.get("drop", ()))).double()
        m.load_state_dict(ck["state"])
        m.eval()
        _CACHE[ckpt] = m
        print(f"softlearn: {ck['n_params']} params from {ckpt} "
              f"(heldout {ck['best_heldout']:.3f} deg vs cauchy "
              f"{ck['cauchy_heldout']:.3f})", flush=True)
    return _CACHE[ckpt]


def softlearn_tracks(mix, k, order, n_ctrl, sr, dur, k_sub=3, cone_deg=30.0,
                     gate_deg=20.0, ckpt="runs/assoc_scorer/last.pt",
                     global_lam=None):
    """Same contract as `b4_real_eval.classic_tracks`: (az_c, el_c, filled).

    With `global_lam` set, the learned forward pass is followed by the N5
    offline global robust fit (`softlearnglobal`): the two legs are orthogonal
    in principle -- N3 learns the per-frame update weight of a CAUSAL pass, N5
    re-fits the whole window OFFLINE -- so the stack asks whether they repair
    different errors or the same ones.
    """
    model = load_scorer(ckpt)
    t, az, el, sc = narrowband_music_peaks_scored_n3(
        mix, sr, order, k, cone_deg=cone_deg, k_sub=k_sub)
    if len(t) == 0:
        return None
    az_raw, el_raw = az.copy(), el.copy()
    az, el = link_frames_softlearn(az, el, sc, model, gate_deg=gate_deg)
    if global_lam is not None:
        az, el = global_refine_from_seed(az_raw, el_raw, az, el,
                                         gate_deg=gate_deg, lam=global_lam)

    good = np.isfinite(az).all(axis=1)
    filled = 1.0 - float(good.mean())
    if good.sum() == 0:
        return None
    idx = np.where(good)[0]
    near = idx[np.argmin(np.abs(np.arange(len(t))[:, None] - idx[None, :]), axis=1)]
    az, el = az[near], el[near]

    tc = np.linspace(0.0, dur, n_ctrl)
    az_c = np.stack([np.interp(tc, t, az[:, j]) for j in range(k)])
    el_c = np.stack([np.interp(tc, t, el[:, j]) for j in range(k)])
    return az_c, el_c, filled
