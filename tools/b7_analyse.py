#!/usr/bin/env python
"""Close the two open questions of the level-robustness leg.

(1) The mechanism prediction. If the augmentation damage comes from PIT SI-SDR
    being dominated by an unrecoverable quiet source, then narrowing the range
    (--level-range-db 12) and flooring the loss (--tau-db 20) should both recover
    ground on the hard condition. Paired on identical test mixtures, never
    median-minus-median.

(2) Is the level failure a metric artefact? A source 19 dB down starts at about
    -19 dB input SI-SDR. b7_level_floor.py measured that input. If SI-SDRi is
    flat across the spread, "level robustness" was the metric reporting the input.

    python3 tools/b7_analyse.py
"""
from __future__ import annotations

import json

import numpy as np
from scipy.stats import spearmanr

RNG = np.random.default_rng(0)


def boot(d, n=10000):
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    m = np.median(d)
    bs = np.median(RNG.choice(d, (n, len(d)), replace=True), axis=1)
    return m, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def rows(p):
    return json.load(open(f"runs/{p}.json"))["rows"]


def key(r):
    return (tuple(r["ids"]), round(r["offset_s"], 3))


def paired(a, b, arm):
    """median of (a - b) over mixtures present in both, and its bootstrap CI"""
    B = {key(r): r for r in rows(b)}
    d = [r[arm]["si_sdr"] - B[key(r)][arm]["si_sdr"] for r in rows(a) if key(r) in B]
    return len(d), boot(d)


def main():
    print("=== (1) mechanism test: paired vs the plain equal-RMS fine-tune ===")
    for cond, base in (("session", "b4_test_ft_session"), ("easy", "b4_test_ft")):
        for tag in ("lev12", "tau", "levaug", "match"):
            for arm in ("oracle_ref", "head_blind"):
                n, (m, lo, hi) = paired(f"b4_test_{tag}_{cond}", base, arm)
                flag = "" if lo * hi > 0 else "  (CI spans 0)"
                print(f"{cond:8s} {tag:7s} {arm:10s} n={n:3d} "
                      f"{m:+6.2f} dB [{lo:+.2f}, {hi:+.2f}]{flag}")
        print()

    print("=== (2) is level failure a metric artefact? SI-SDR vs SI-SDRi ===")
    for cond in ("easy", "hard"):
        d = json.load(open(f"runs/b7_level_floor_{cond}.json"))
        sir = np.array([r["sir_db"] for r in d])
        for arm in ("out_oracle", "out_head"):
            out = np.array([r[arm] for r in d])
            imp = out - np.array([r["in_si_sdr_mean"] for r in d])
            print(f"{cond:5s} {arm:11s} n={len(d):3d}  "
                  f"out {np.median(out):+6.2f}  in {np.median(out - imp):+7.2f}  "
                  f"SI-SDRi {np.median(imp):+6.2f}")
            if cond == "hard":
                for name, y in (("out", out), ("SI-SDRi", imp)):
                    rho, p = spearmanr(sir, y)
                    print(f"        spearman(spread, {name:7s}) = {rho:+.3f} (p={p:.2g})")
    # the honest cross-condition comparison: same arm, easy vs hard, both ways
    for arm in ("out_oracle", "out_head"):
        e = json.load(open("runs/b7_level_floor_easy.json"))
        h = json.load(open("runs/b7_level_floor_hard.json"))
        for name, f in (("out", lambda r: r[arm]),
                        ("SI-SDRi", lambda r: r[arm] - r["in_si_sdr_mean"])):
            me, _, _ = boot([f(r) for r in e])
            mh, _, _ = boot([f(r) for r in h])
            print(f"{arm:11s} {name:7s} easy {me:+6.2f} -> hard {mh:+6.2f} "
                  f"({mh - me:+.2f})")

    print("\n=== (3) does the head lose the QUIET source? per-source angle vs level ===")
    ps = [p for r in rows("b4_test_ft_session_ps") for p in r["per_source"]]
    lev = np.array([p["rel_db"] for p in ps])
    deg = np.array([p["deg"] for p in ps])
    m = np.isfinite(lev) & np.isfinite(deg)
    lev, deg = lev[m], deg[m]
    rho, p = spearmanr(lev, deg)
    print(f"n={len(lev)}  spearman(level below loudest, angle error) = {rho:+.3f} (p={p:.2g})")
    for lab, msk in (("loudest (>-3 dB)", lev > -3),
                     ("mid (-12..-3)", (lev <= -3) & (lev > -12)),
                     ("quiet (<=-12)", lev <= -12)):
        q = np.percentile(deg[msk], [25, 75])
        print(f"  {lab:18s} n={msk.sum():3d}  median {np.median(deg[msk]):5.1f} deg "
              f"[p25 {q[0]:.1f}, p75 {q[1]:.1f}]")


if __name__ == "__main__":
    main()
