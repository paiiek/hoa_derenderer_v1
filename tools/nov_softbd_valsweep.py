#!/usr/bin/env python3
"""N1 iteration 3: sweep the soft-existence COUNTER on the real val split.

Reads the cached front end (`tools/nov_softbd_valcache.py`) and scores candidate
counters by **k-hat accuracy against the true k** -- a counting objective. No
SI-SDR is consulted anywhere in this file, so nothing here can select a
threshold by the metric the arm is later judged on. The tuning split is where
the paper protocol puts threshold fitting; the cost is that the chosen point is
in-sample, so a 2-fold cross-validated accuracy (by window index parity) is
reported next to every headline number.

Three families:
  softbd  -- the linker counts alone (birth score / frames / e_keep / band shape)
  d13     -- the shipped C4 counter, k=3 iff d13 >= thresh (32.3 transferred)
  fused   -- k=3 only if BOTH say 3 (softbd over-counts, d13 under-counts, so
             their AND may beat either; the OR is reported too, as the control)

    python3 tools/nov_softbd_valsweep.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spatial.tracking import link_frames_soft_bd            # noqa: E402


def acc_parts(pred, ks):
    pred, ks = np.asarray(pred), np.asarray(ks)
    return (float(np.mean(pred == ks)), float(np.mean(pred < ks)),
            float(np.mean(pred > ks)))


def two_fold(pred_fn, grid, ks, idx):
    """Fit the grid on one parity fold, score on the other, both ways."""
    tot, n = 0.0, 0
    for fit_par in (0, 1):
        fit = [i for i in idx if i % 2 == fit_par]
        test = [i for i in idx if i % 2 != fit_par]
        best, best_a = None, -1.0
        for g in grid:
            p = pred_fn(g)
            a = float(np.mean([p[i] == ks[i] for i in fit]))
            if a > best_a:
                best_a, best = a, g
        p = pred_fn(best)
        tot += float(np.sum([p[i] == ks[i] for i in test]))
        n += len(test)
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="runs/nov_softbd_valcache.npz")
    ap.add_argument("--out", default="runs/nov_softbd_valsweep.json")
    args = ap.parse_args()

    z = np.load(args.cache)
    meta = json.load(open(args.cache.replace(".npz", ".json")))["rows"]
    n = len(meta)
    ks = np.array([m["k"] for m in meta])
    d13 = np.array([m["d13"] for m in meta])
    idx = list(range(n))
    print(f"n={n}  k=3 share {np.mean(ks == 3):.2f}  majority "
          f"{max(np.mean(ks == 2), np.mean(ks == 3)):.1%}")

    # ---- the shipped d13 counter, and its own best threshold on this split
    def d13_pred(thr):
        return np.where(d13 >= thr, 3, 2)
    print("\n== d13 counter ==")
    shipped = d13_pred(32.3)
    print(f"  thr 32.3 (transferred): acc {np.mean(shipped == ks):.1%} "
          f"under {np.mean(shipped < ks):.1%} over {np.mean(shipped > ks):.1%}")
    d13_grid = list(np.round(np.linspace(np.percentile(d13, 2),
                                         np.percentile(d13, 98), 49), 3))
    d13_rows = [(float(t),) + acc_parts(d13_pred(t), ks) for t in d13_grid]
    b = max(d13_rows, key=lambda r: r[1])
    print(f"  best on val: thr {b[0]:.2f} acc {b[1]:.1%} under {b[2]:.1%} over {b[3]:.1%}")
    print(f"  2-fold CV of that fit: "
          f"{two_fold(lambda t: d13_pred(t), d13_grid, ks, idx):.1%}")

    # ---- the linker as a counter
    cache = [(z[f"az{i}"], z[f"el{i}"], z[f"sc{i}"], z[f"co{i}"]) for i in range(n)]
    memo = {}

    def sbd_pred(g):
        if g in memo:
            return memo[g]
        bs, bf, ek, fl = g
        p = np.array([link_frames_soft_bd(a, e, s, birth_score=bs, birth_frames=bf,
                                          e_floor=0.25, e_keep=ek, coh=c,
                                          birth_flat=fl)[2]["k_hat"]
                      for a, e, s, c in cache])
        memo[g] = p
        return p

    grid = list(itertools.product([1.3, 1.6, 2.0, 2.6, 3.4, 4.5],       # birth_score
                                  [12, 18, 25, 35],                     # birth_frames
                                  [0.50, 0.60],                         # e_keep
                                  [1.0, 0.9, 0.8, 0.7, 0.6]))           # birth_flat
    rows = []
    for g in grid:
        a, u, o = acc_parts(sbd_pred(g), ks)
        rows.append({"birth_score": g[0], "birth_frames": g[1], "e_keep": g[2],
                     "birth_flat": g[3], "acc": a, "under": u, "over": o})
    rows.sort(key=lambda r: -r["acc"])
    print("\n== softbd counter (top 15 of "
          f"{len(rows)}), objective = k-hat accuracy ==")
    for r in rows[:15]:
        print(f"  bs={r['birth_score']:.1f} bf={r['birth_frames']:2d} "
              f"ek={r['e_keep']:.2f} flat={r['birth_flat']:.1f} -> "
              f"acc {r['acc']:.1%} (under {r['under']:.1%}, over {r['over']:.1%})")
    best_sbd = tuple(rows[0][k] for k in ("birth_score", "birth_frames",
                                          "e_keep", "birth_flat"))
    print(f"  2-fold CV of this fit: {two_fold(sbd_pred, grid, ks, idx):.1%}")

    # ---- fusion
    print("\n== fused (softbd AND/OR d13) ==")
    fused_rows = []
    top = [tuple(r[k] for k in ("birth_score", "birth_frames", "e_keep",
                                "birth_flat")) for r in rows[:24]]
    for g in top:
        ps = sbd_pred(g)
        for thr in d13_grid:
            pd = d13_pred(thr)
            for mode in ("and", "or"):
                p = (np.where((ps == 3) & (pd == 3), 3, 2) if mode == "and"
                     else np.where((ps == 3) | (pd == 3), 3, 2))
                a, u, o = acc_parts(p, ks)
                fused_rows.append({"mode": mode, "sbd": g, "d13_thr": float(thr),
                                   "acc": a, "under": u, "over": o})
    fused_rows.sort(key=lambda r: -r["acc"])
    for r in fused_rows[:10]:
        print(f"  {r['mode']:3s} sbd={r['sbd']} d13>={r['d13_thr']:.2f} -> "
              f"acc {r['acc']:.1%} (under {r['under']:.1%}, over {r['over']:.1%})")

    def fused_pred(g):
        mode, sg, thr = g
        ps, pd = sbd_pred(sg), d13_pred(thr)
        return (np.where((ps == 3) & (pd == 3), 3, 2) if mode == "and"
                else np.where((ps == 3) | (pd == 3), 3, 2))
    fgrid = [(m, g, t) for m in ("and", "or") for g in top for t in d13_grid]
    print(f"  2-fold CV of the fused fit: {two_fold(fused_pred, fgrid, ks, idx):.1%}")

    json.dump({"n": n, "d13": d13_rows, "softbd": rows, "fused": fused_rows[:200],
               "best_softbd": best_sbd, "best_fused": fused_rows[0]},
              open(args.out, "w"), indent=1, default=str)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
