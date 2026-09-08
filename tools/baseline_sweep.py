#!/usr/bin/env python
"""The DSP floor: how badly does a plain intensity-vector de-renderer do?

Sweeps source count x ambisonic order on synthetic scenes and reports how well
the classical estimator recovers each source's direction. Two estimators:

  intensity  -- one active-intensity vector per frame (FOA only by construction)
  beamform   -- steer a max-rE-ish SH beam over a direction grid per frame and
                take the K strongest peaks; this is the honest classical
                competitor at higher orders, and the number the learned model
                has to beat.

Assignment between estimates and true sources is done by minimum total angular
error (Hungarian), so the baseline is never penalised for ordering.

Output: a markdown table on stdout; redirect into docs/.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.synth import SourceSpec, random_walk_trajectory, synthesise_scene  # noqa: E402
from spatial.conventions import (  # noqa: E402
    angular_error_deg, doa_from_foa_framewise, sh_matrix, unit_vector,
)
from spatial.doa import HOP, WIN, grid_642, steered_power_peaks  # noqa: E402

SR = 16000
CTRL = 50.0


def make_scene(k, order, dur, seed):
    specs = []
    for i in range(k):
        rng = np.random.default_rng(seed * 100 + i)
        t, az, el, dist = random_walk_trajectory(dur, CTRL, rng)
        n = int(round((len(t) - 1) / CTRL * SR)) + 1
        specs.append(SourceSpec(dry=rng.standard_normal(n), az_deg=az, el_deg=el,
                                dist=dist, t_ctrl=t, label=f"s{i}"))
    return specs, synthesise_scene(specs, SR, order=order)


_grid = grid_642


def estimate_beamform(x, sr, order, k):
    """Per-frame SH beamforming; return (t, az[k], el[k]) picking k peaks.

    The implementation moved to `spatial.doa` so the training loop can condition
    on the same estimator this floor is measured with; this name is kept because
    the results docs cite it.
    """
    return steered_power_peaks(x, sr, order, k)


def score(t, az_est, el_est, specs):
    """Mean over frames of the Hungarian-matched angular error, in degrees."""
    k = az_est.shape[1]
    ref_az = np.stack([np.interp(t, s.t_ctrl, s.az_deg) for s in specs], axis=1)
    ref_el = np.stack([np.interp(t, s.t_ctrl, s.el_deg) for s in specs], axis=1)
    errs = []
    for f in range(len(t)):
        if not np.isfinite(az_est[f]).any():
            continue
        cost = np.empty((len(specs), k))
        for i in range(len(specs)):
            for j in range(k):
                cost[i, j] = angular_error_deg(ref_az[f, i], ref_el[f, i],
                                               az_est[f, j], el_est[f, j])
        cost = np.nan_to_num(cost, nan=180.0)
        r, c = linear_sum_assignment(cost)
        errs.append(cost[r, c].mean())
    return (float(np.median(errs)), float(np.mean(errs)), len(errs)) if errs else (np.nan,) * 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--orders", type=int, nargs="+", default=[1, 2, 3, 5])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--dur", type=float, default=6.0)
    args = ap.parse_args()

    print("# DSP baseline floor (synthetic scenes)\n")
    print(f"{args.trials} trials x {args.dur:.0f} s, sr={SR}, control {CTRL:.0f} fps, "
          f"frames {WIN*1000:.0f} ms / {HOP*1000:.0f} ms hop.")
    print("Median angular error in degrees, Hungarian-matched (ordering is free).\n")

    header = "| sources | " + " | ".join(f"intensity(FOA)" if o == 1 else "" for o in [1]) + \
             " | " + " | ".join(f"beamform o{o}" for o in args.orders) + " |"
    print(header)
    print("|---|" + "---|" * (1 + len(args.orders)))

    for k in args.sources:
        cells = []
        iv = []
        for tr in range(args.trials):
            specs, scene = make_scene(k, 1, args.dur, seed=tr + 1)
            t, a, e = doa_from_foa_framewise(scene.mixture, SR, hop=HOP, win=WIN)
            iv.append(score(t, a[:, None], e[:, None], specs)[0])
        cells.append(f"{np.nanmedian(iv):.1f}")

        for order in args.orders:
            vals = []
            for tr in range(args.trials):
                specs, scene = make_scene(k, order, args.dur, seed=tr + 1)
                t, a, e = estimate_beamform(scene.mixture, SR, order, k)
                vals.append(score(t, a, e, specs)[0])
            cells.append(f"{np.nanmedian(vals):.1f}")
            print(f"  ...k={k} order={order} done", file=sys.stderr, flush=True)
        print(f"| {k} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
