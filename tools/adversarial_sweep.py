#!/usr/bin/env python
"""Does the classical floor survive correlated stems and reverberation?

`docs/30_results/baseline_floor.md` measured the DSP baseline under the conditions most
favourable to it: anechoic, mutually uncorrelated sources. Under those it turned
out that beamforming is very strong as soon as the ambisonic order keeps up with
the source count -- which, if it held generally, would leave this paper without
a direction axis. Real material is neither anechoic nor uncorrelated, so this
sweep re-measures the same estimators across:

  rho  -- pairwise stem correlation (0 = the old condition, 0.9 = a busy mix)
  DRR  -- direct-to-reverberant ratio in dB (inf = the old anechoic condition)

Everything else -- scenes, trajectories, assignment, scoring -- is shared with
`baseline_sweep.py`, so the rho=0 / DRR=inf column is directly comparable to the
published table and acts as the control.

Output: markdown on stdout; redirect into docs/.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baseline_sweep import CTRL, HOP, SR, WIN, estimate_beamform, score  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from data.synth import (  # noqa: E402
    ReverbSpec, SourceSpec, correlated_stems, random_walk_trajectory,
    synthesise_scene,
)
from spatial.conventions import angular_error_deg, doa_from_foa_framewise  # noqa: E402


def make_scene(k, order, dur, seed, rho, drr_db, t60):
    """Same scenes as the baseline sweep, but with shared stem content and a tail."""
    n_ctrl = int(round(dur * CTRL)) + 1
    n = int(round((n_ctrl - 1) / CTRL * SR)) + 1
    stems = correlated_stems(k, n, rho, np.random.default_rng(seed * 977))

    specs = []
    for i in range(k):
        rng = np.random.default_rng(seed * 100 + i)
        t, az, el, dist = random_walk_trajectory(dur, CTRL, rng)
        specs.append(SourceSpec(dry=stems[i], az_deg=az, el_deg=el, dist=dist,
                                t_ctrl=t, label=f"s{i}"))

    reverb = None if drr_db is None else ReverbSpec(t60=t60, drr_db=drr_db, seed=seed)
    return specs, synthesise_scene(specs, SR, order=order, reverb=reverb)


def score_active(t, az_est, el_est, specs, floor_db=20.0):
    """`score`, but a source is not charged in frames where it is silent.

    The shared `score` charges every source in every frame. That is right for
    always-on content and wrong for pitched, note-segmented stems: a source
    between notes emits nothing, so no estimator can see it, yet the assignment
    still pays for it. The effect is not small and it is not uniform across the
    sweep -- rho controls how much content the stems share, so at rho=0 the
    sources fall silent independently and the penalty is at its worst, which can
    read as "correlation helps the beamformer" when it is really "correlation
    keeps every source sounding".

    Active = the source's frame RMS is within `floor_db` of its own 90th
    percentile, so the threshold is per-source and scale-free. Frames where
    fewer than two sources are active are still scored, on the active ones only.

    The assignment stays over the FULL k x k, and only the live rows are charged.
    Dropping the silent rows before the Hungarian step -- the obvious way to
    write this, and how it was written first -- quietly hands the estimator an
    extra guess: with one source silent, the live one may take whichever of the
    k peaks fits best. Measured, that relaxation was worth 2.7 deg at k=3/o3 and
    1.8 deg at k=4/o5, i.e. the same order as the effects being reported.
    """
    k = az_est.shape[1]
    ref_az = np.stack([np.interp(t, s.t_ctrl, s.az_deg) for s in specs], axis=1)
    ref_el = np.stack([np.interp(t, s.t_ctrl, s.el_deg) for s in specs], axis=1)

    half = int(round(WIN * SR / 2))
    centres = np.round(t * SR).astype(int)
    act = np.zeros((len(t), len(specs)), dtype=bool)
    for i, s in enumerate(specs):
        rms = np.array([
            float(np.sqrt(np.mean(s.dry[max(0, c - half):c + half] ** 2)))
            if c + half > 0 else 0.0 for c in centres])
        thr = np.percentile(rms, 90) * 10 ** (-floor_db / 20.0)
        act[:, i] = rms >= max(thr, 1e-12)

    errs = []
    for f in range(len(t)):
        if not act[f].any() or not np.isfinite(az_est[f]).any():
            continue
        cost = np.empty((len(specs), k))
        for i in range(len(specs)):
            for j in range(k):
                cost[i, j] = angular_error_deg(ref_az[f, i], ref_el[f, i],
                                               az_est[f, j], el_est[f, j])
        cost = np.nan_to_num(cost, nan=180.0)
        r, c = linear_sum_assignment(cost)
        errs.append(cost[r, c][act[f][r]].mean())
    return (float(np.median(errs)), float(np.mean(errs)), len(errs)) if errs else (np.nan,) * 3


def measure(k, order, dur, trials, rho, drr_db, t60, estimator, active_only=False):
    scorer = score_active if active_only else score
    vals = []
    for tr in range(trials):
        specs, scene = make_scene(k, order, dur, tr + 1, rho, drr_db, t60)
        if estimator == "intensity":
            t, a, e = doa_from_foa_framewise(scene.mixture, SR, hop=HOP, win=WIN)
            a, e = a[:, None], e[:, None]
        else:
            t, a, e = estimate_beamform(scene.mixture, SR, order, k)
        vals.append(scorer(t, a, e, specs)[0])
    return float(np.nanmedian(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--orders", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--rho", type=float, nargs="+", default=[0.0, 0.5, 0.9])
    ap.add_argument("--drr", type=str, nargs="+", default=["inf", "10", "0"])
    ap.add_argument("--t60", type=float, default=0.6)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--dur", type=float, default=4.0)
    ap.add_argument("--active-only", action="store_true",
                    help="do not charge a source in frames where it is silent; "
                         "see score_active. Only meaningful for sparse stems.")
    ap.add_argument("--stems", choices=["white", "harmonic"], default="white",
                    help="white = flat noise (the original condition); harmonic "
                         "= pitched, note-segmented. The stimulus is not neutral: "
                         "flat always-on content flatters a beamformer, so the "
                         "harmonic run is the one that speaks about real material.")
    args = ap.parse_args()

    if args.stems == "harmonic":
        from data import synth
        global correlated_stems
        correlated_stems = (
            lambda k, n, rho, rng: synth.structured_stems(k, n, rho, rng, SR))

    drrs = [None if d.lower() in ("inf", "none") else float(d) for d in args.drr]

    print("# Classical floor under correlation and reverberation\n")
    print(f"{args.trials} trials x {args.dur:.0f} s, sr={SR}, control {CTRL:.0f} fps, "
          f"frames {WIN*1000:.0f} ms / {HOP*1000:.0f} ms hop, T60 = {args.t60:.2f} s, "
          f"stems = {args.stems}, "
          f"scoring = {'active frames only' if args.active_only else 'all frames'}.")
    print("Median angular error in degrees, Hungarian-matched. "
          "rho = 0 / DRR = inf reproduces `baseline_floor.md` and is the control.\n")

    for k in args.sources:
        print(f"\n## {k} sources\n")
        cols = ["intensity(FOA)"] + [f"beamform o{o}" for o in args.orders]
        print("| rho | DRR (dB) | " + " | ".join(cols) + " |")
        print("|---|---|" + "---|" * len(cols))
        for rho in args.rho:
            for drr in drrs:
                cells = [f"{measure(k, 1, args.dur, args.trials, rho, drr, args.t60, 'intensity', args.active_only):.1f}"]
                for order in args.orders:
                    cells.append(
                        f"{measure(k, order, args.dur, args.trials, rho, drr, args.t60, 'beamform', args.active_only):.1f}"
                    )
                    print(f"  ...k={k} rho={rho} drr={drr} o={order} done",
                          file=sys.stderr, flush=True)
                label = "inf" if drr is None else f"{drr:.0f}"
                print(f"| {rho:.1f} | {label} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
