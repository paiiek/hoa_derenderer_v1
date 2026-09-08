#!/usr/bin/env python
"""The separation floor: how much of the dry stem does the classical route give?

`adversarial_floor.md` closed the direction axis -- with order to spare, classical
beamforming holds up under correlation and reverberation. The paper's weight
therefore moves to recovering the *dry stem*, and this sweep asks the same
question of that axis before we build on it: **what does the classical route
already achieve, and what is left over for a model?**

A beamformer does not only estimate a direction; steering it and reading out its
output IS a separator. So the honest floor is beamform-and-extract, and the
decisive number is what remains when direction is handed over for free.

Arms (all scored as SI-SDR in dB against the anechoic dry stem, which is the
label the task actually asks for):

  mix(W)      -- no processing at all. The floor below which nothing counts.
  beamform    -- per-frame steer at the ESTIMATED direction. Track association
                 is done by Hungarian match to the true trajectories, i.e. the
                 baseline is handed oracle association and is never penalised
                 for ordering -- same generosity `baseline_sweep.score` grants.
  oracle dir  -- identical readout steered at the TRUE direction. The gap to
                 `beamform` is the cost of DoA error; what `oracle dir` still
                 loses is the part direction cannot buy (reverberant tail and
                 correlated leakage) -- the room the paper needs.
  oracle mask -- a per-bin oracle ratio mask on W. A generous upper bound for
                 single-channel-style readout, to bracket the arms above.

GATE, fixed before running (do not re-choose it after seeing numbers):
  * `oracle dir` stays well below `oracle mask`, and degrades with rho / DRR
      -> direction does NOT buy the stem; trajectory-conditioned separation is a
         real problem and the paper has an axis.
  * `beamform` (or `oracle dir`) already lands near `oracle mask`
      -> the classical route solves this too; the axis is gone and the project
         must be re-scoped immediately, not in week 5.

Scenes, trajectories, rho and DRR are shared with `adversarial_sweep.py`, so the
rho=0 / DRR=inf row is the same anechoic uncorrelated control used there.

Output: markdown on stdout; redirect into docs/30_results/.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import adversarial_sweep  # noqa: E402
from adversarial_sweep import make_scene  # noqa: E402
from baseline_sweep import HOP, SR, WIN, estimate_beamform  # noqa: E402
from data import synth  # noqa: E402
from spatial.conventions import angular_error_deg, sh_matrix  # noqa: E402


def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    """Scale-invariant SDR in dB. Beam readout has arbitrary gain, hence SI."""
    est = np.asarray(est, dtype=np.float64).reshape(-1)
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    n = min(len(est), len(ref))
    est, ref = est[:n], ref[:n]
    est = est - est.mean()
    ref = ref - ref.mean()
    denom = float(ref @ ref)
    if denom <= 0 or not np.isfinite(est).all() or float(est @ est) <= 0:
        return np.nan
    proj = (float(est @ ref) / denom) * ref
    noise = est - proj
    p_n = float(noise @ noise)
    if p_n <= 0:
        return np.inf
    return 10.0 * np.log10(float(proj @ proj) / p_n)


def _frames(n_samples: int, sr: int):
    n_win, n_hop = int(WIN * sr), int(HOP * sr)
    n_fr = max(0, 1 + (n_samples - n_win) // n_hop)
    return n_fr, n_win, n_hop


def beam_readout(x, order, az_fr, el_fr):
    """Overlap-add the beam output steered per frame at (az_fr, el_fr).

    `az_fr[f, j]` is the direction assigned to source slot `j` in frame `f`.
    Hann at 50% overlap sums to a constant, so the readout is unbiased.
    """
    n_fr, n_win, n_hop = _frames(len(x), SR)
    k = az_fr.shape[1]
    out = np.zeros((len(x), k))
    win = np.hanning(n_win + 1)[:n_win]
    for f in range(n_fr):
        s = f * n_hop
        seg = x[s:s + n_win]
        for j in range(k):
            a, e = az_fr[f, j], el_fr[f, j]
            if not (np.isfinite(a) and np.isfinite(e)):
                continue
            y = sh_matrix(np.radians(np.array([a])), np.radians(np.array([e])),
                          order)[0]
            w = y / np.linalg.norm(y)
            out[s:s + n_win, j] += (seg @ w) * win
    return out


def assign_frames(t, az_est, el_est, specs):
    """Hungarian-match estimated directions to sources, per frame.

    Returns arrays shaped (n_fr, n_src): the direction assigned to each SOURCE.
    Handing the baseline oracle association is deliberate -- we are measuring a
    floor, so every ambiguity is resolved in the baseline's favour.
    """
    n_src = len(specs)
    k = az_est.shape[1]
    ref_az = np.stack([np.interp(t, s.t_ctrl, s.az_deg) for s in specs], axis=1)
    ref_el = np.stack([np.interp(t, s.t_ctrl, s.el_deg) for s in specs], axis=1)
    az_s = np.full((len(t), n_src), np.nan)
    el_s = np.full((len(t), n_src), np.nan)
    for f in range(len(t)):
        if not np.isfinite(az_est[f]).any():
            continue
        cost = np.empty((n_src, k))
        for i in range(n_src):
            for j in range(k):
                cost[i, j] = angular_error_deg(ref_az[f, i], ref_el[f, i],
                                               az_est[f, j], el_est[f, j])
        cost = np.nan_to_num(cost, nan=180.0)
        r, c = linear_sum_assignment(cost)
        az_s[f, r] = az_est[f, c]
        el_s[f, r] = el_est[f, c]
    return az_s, el_s


def true_dirs(t, specs):
    az = np.stack([np.interp(t, s.t_ctrl, s.az_deg) for s in specs], axis=1)
    el = np.stack([np.interp(t, s.t_ctrl, s.el_deg) for s in specs], axis=1)
    return az, el


def oracle_mask_sisdr(scene, specs, n_fft=1024):
    """Per-bin oracle ratio mask on the omni channel. A generous upper bound."""
    from scipy.signal import istft, stft
    w = scene.mixture[:, 0]
    f, tt, W = stft(w, fs=SR, nperseg=n_fft, noverlap=n_fft // 2)
    mags = []
    for src in scene.sources:
        _, _, S = stft(src[:, 0], fs=SR, nperseg=n_fft, noverlap=n_fft // 2)
        mags.append(np.abs(S))
    tot = np.sum(mags, axis=0)
    tot[tot == 0] = 1e-12
    out = []
    for i, m in enumerate(mags):
        _, y = istft(W * (m / tot), fs=SR, nperseg=n_fft, noverlap=n_fft // 2)
        out.append(si_sdr(y, scene.dry[i]))
    return out


def run_cell(k, order, dur, trials, rho, drr, t60, arms):
    acc = {a: [] for a in arms}
    for tr in range(trials):
        specs, scene = make_scene(k, order, dur, tr + 1, rho, drr, t60)
        t, a_est, e_est = estimate_beamform(scene.mixture, SR, order, k)

        if "mix" in acc:
            for i in range(k):
                acc["mix"].append(si_sdr(scene.mixture[:, 0], scene.dry[i]))
        if "beamform" in acc:
            az_s, el_s = assign_frames(t, a_est, e_est, specs)
            y = beam_readout(scene.mixture, order, az_s, el_s)
            for i in range(k):
                acc["beamform"].append(si_sdr(y[:, i], scene.dry[i]))
        if "oracle_dir" in acc:
            az_t, el_t = true_dirs(t, specs)
            y = beam_readout(scene.mixture, order, az_t, el_t)
            for i in range(k):
                acc["oracle_dir"].append(si_sdr(y[:, i], scene.dry[i]))
        if "oracle_mask" in acc:
            acc["oracle_mask"].extend(oracle_mask_sisdr(scene, specs))
    return {a: float(np.nanmedian(v)) if v else np.nan for a, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--orders", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--rho", type=float, nargs="+", default=[0.0, 0.5, 0.9])
    ap.add_argument("--drr", type=str, nargs="+", default=["inf", "10", "0"])
    ap.add_argument("--t60", type=float, default=0.6)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--dur", type=float, default=4.0)
    ap.add_argument("--stems", choices=["harmonic", "white"], default="harmonic",
                    help="harmonic = pitched, note-segmented (the condition that "
                         "matters for separation); white = the noise stems the "
                         "DIRECTION tables used, kept as a comparable control")
    args = ap.parse_args()

    if args.stems == "harmonic":
        # make_scene builds its stems through this name; swap the content only,
        # so scenes, trajectories, rho and reverb stay bit-for-bit the same.
        adversarial_sweep.correlated_stems = (
            lambda k, n, rho, rng: synth.structured_stems(k, n, rho, rng, SR))

    drrs = [None if d.lower() in ("inf", "none") else float(d) for d in args.drr]

    print("# Separation floor: what the classical route gives of the dry stem\n")
    print(f"{args.trials} trials x {args.dur:.0f} s, sr={SR}, T60 = {args.t60:.2f} s, "
          f"frames {WIN*1000:.0f} ms / {HOP*1000:.0f} ms hop, stems = {args.stems}.")
    print("Median **SI-SDR in dB** against the anechoic dry stem, higher is better. "
          "Beamform arms are handed oracle track association.\n")

    for k in args.sources:
        print(f"\n## {k} sources\n")
        cols = ["mix(W)"]
        for o in args.orders:
            cols += [f"beamform o{o}", f"oracle dir o{o}"]
        cols += ["oracle mask"]
        print("| rho | DRR (dB) | " + " | ".join(cols) + " |")
        print("|---|---|" + "---|" * len(cols))
        for rho in args.rho:
            for drr in drrs:
                cells = []
                r0 = run_cell(k, 1, args.dur, args.trials, rho, drr, args.t60,
                              ["mix"])
                cells.append(f"{r0['mix']:.1f}")
                for o in args.orders:
                    r = run_cell(k, o, args.dur, args.trials, rho, drr, args.t60,
                                 ["beamform", "oracle_dir"])
                    cells += [f"{r['beamform']:.1f}", f"{r['oracle_dir']:.1f}"]
                    print(f"  ...k={k} rho={rho} drr={drr} o={o} done",
                          file=sys.stderr, flush=True)
                rm = run_cell(k, 1, args.dur, args.trials, rho, drr, args.t60,
                              ["oracle_mask"])
                cells.append(f"{rm['oracle_mask']:.1f}")
                label = "inf" if drr is None else f"{drr:.0f}"
                print(f"| {rho:.1f} | {label} | " + " | ".join(cells) + " |",
                      flush=True)


if __name__ == "__main__":
    main()
