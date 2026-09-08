#!/usr/bin/env python3
"""B2: does the LINEARISED existence recursion differ from the exact Bernoulli one?

The shipped counter propagates existence with e <- (1-lam) e + lam alpha
(assigned) / e <- (1-lam) e (unassigned), which the paper calls the
deterministic clutter-free limit of a Bernoulli existence filter.  It is not
that limit: it is that limit LINEARISED about the current mass.  The exact
clutter-free, single-hypothesis update is

    predict   r <- p_S r                p_S = 1 - lam  (see below)
    detected  r <- 1
    missed    r <- (1 - p_D) r / (1 - p_D r),   p_D = alpha(d)

`p_S = 1 - lam` is forced, not fitted: an unassigned track has alpha = 0, hence
p_D = 0, hence its exact miss branch is r <- p_S r, term for term the shipped
unassigned branch.  The two recursions can therefore differ ONLY on the
assigned branch.  `bernoulli` takes an assignment as a certain detection
(r <- 1); `bernoulli_soft` treats it as a detection with probability alpha(d)
and mixes the two exact branches, whose first-order expansion in r is exactly
the shipped recursion.

Only k-hat is scored, on the CACHED front ends -- the real val cache from
`tools/nov_softbd_valcache.py` and the synthetic val seeds from
`tools/nov_softbd_calib.py`.  No separator, no head, no test split.

    python3 tools/nov_bernoulli_exact.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spatial.tracking import link_frames_soft_bd                # noqa: E402

MODES = ["linear", "bernoulli", "bernoulli_soft", "bernoulli_damped"]
SHIPPED = {"birth_score": 2.6, "birth_frames": 25, "e_floor": 0.25,
           "e_keep": 0.50, "birth_flat": 1.0}
GRID = list(itertools.product([1.3, 1.6, 2.0, 2.6, 3.4, 4.5],   # birth_score
                              [12, 18, 25, 35],                 # birth_frames
                              [0.50, 0.60],                     # e_keep
                              [1.0, 0.9, 0.8, 0.7, 0.6]))       # birth_flat


def predict(cache, mode, g):
    bs, bf, ek, fl = g
    return np.array([link_frames_soft_bd(a, e, s, birth_score=bs,
                                         birth_frames=bf, e_floor=0.25,
                                         e_keep=ek, coh=c, birth_flat=fl,
                                         existence=mode)[2]["k_hat"]
                     for a, e, s, c in cache])


def acc(p, ks):
    return float(np.mean(np.asarray(p) == np.asarray(ks)))


def block(name, cache, ks, out):
    print(f"\n===== {name}  (n={len(ks)}, k=3 share {np.mean(ks == 3):.2f}) =====")
    ship_g = (SHIPPED["birth_score"], SHIPPED["birth_frames"],
              SHIPPED["e_keep"], SHIPPED["birth_flat"])
    preds = {m: predict(cache, m, ship_g) for m in MODES}
    ref = preds["linear"]
    rows = {}
    print("-- at the SHIPPED thresholds "
          f"(bs={ship_g[0]}, bf={ship_g[1]}, e_keep={ship_g[2]}, flat={ship_g[3]})")
    for m in MODES:
        agree = float(np.mean(preds[m] == ref))
        print(f"   {m:15s} acc {acc(preds[m], ks):6.1%}   "
              f"agreement with linear {agree:6.1%}   "
              f"k-hat hist {np.bincount(preds[m], minlength=4)[1:4].tolist()}")
        rows[m] = {"shipped_acc": acc(preds[m], ks),
                   "agreement_with_linear": agree,
                   "khat": np.bincount(preds[m], minlength=4)[1:4].tolist()}
    print("-- each variant's OWN best point on the same 240-point grid")
    for m in MODES:
        best, best_a = None, -1.0
        for g in GRID:
            a = acc(predict(cache, m, g), ks)
            if a > best_a:
                best_a, best = a, g
        print(f"   {m:15s} best acc {best_a:6.1%} at bs={best[0]} bf={best[1]} "
              f"e_keep={best[2]} flat={best[3]}")
        rows[m]["best_acc"] = best_a
        rows[m]["best_point"] = list(best)
    out[name] = rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--valcache", default="runs/nov_softbd_valcache.npz")
    ap.add_argument("--synthcache", default="runs/nov_softbd_peaks2_10000000_96.npz")
    ap.add_argument("--out", default="runs/nov_bernoulli_exact.json")
    args = ap.parse_args()
    out = {}

    if os.path.exists(args.valcache):
        z = np.load(args.valcache)
        meta = json.load(open(args.valcache.replace(".npz", ".json")))["rows"]
        n = len(meta)
        cache = [(z[f"az{i}"], z[f"el{i}"], z[f"sc{i}"], z[f"co{i}"])
                 for i in range(n)]
        block("real val (cached front end)", cache,
              np.array([m["k"] for m in meta]), out)

    if os.path.exists(args.synthcache):
        z = np.load(args.synthcache)
        ks = np.asarray(z["k"])
        cache = [(z[f"az{i}"], z[f"el{i}"], z[f"sc{i}"], z[f"co{i}"])
                 for i in range(len(ks))]
        block("synthetic val seeds", cache, ks, out)

    json.dump(out, open(args.out, "w"), indent=1, default=float)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
