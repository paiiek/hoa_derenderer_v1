#!/usr/bin/env python
"""Paired comparison of per-item values, within one dump or across two.

Two things this exists for:

  * SA-SDR is one value per SCENE while SI-SDR/SI-SIR are one per (scene, source),
    so the paired bootstrap in eval_joint could not report it. Here the sampling
    unit is the scene either way.
  * comparing two RUNS -- blind-k against oracle-k, say -- has to stay paired.
    Scenes are deterministic from the seed, so item i of one dump is the same
    scene as item i of the other; subtracting two medians instead would repeat the
    error this project already had to retract once.
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def boot(d, scenes, n_boot=10000, seed=0):
    d, scenes = np.asarray(d, float), np.asarray(scenes)
    ok = np.isfinite(d)
    d, scenes = d[ok], scenes[ok]
    if not d.size:
        return (np.nan,) * 4
    uniq = np.unique(scenes)
    idx = {s: np.flatnonzero(scenes == s) for s in uniq}
    rng = np.random.default_rng(seed)
    b = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        b[i] = np.median(np.concatenate([d[idx[s]] for s in pick]))
    return (float(np.median(d)), float(np.percentile(b, 2.5)),
            float(np.percentile(b, 97.5)), float(np.std(d, ddof=1)))


def row(label, d, scenes):
    m, lo, hi, sd = boot(d, scenes)
    star = "**" if (np.isfinite(lo) and np.isfinite(hi) and lo * hi > 0) else ""
    print(f"| {label} | {star}{m:+.2f}{star} | [{lo:+.2f}, {hi:+.2f}] | {sd:.1f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--vs", default=None, help="second dump, compared item-wise")
    ap.add_argument("--arms", nargs="+",
                    default=["head_blind", "classical_gate", "oracle"])
    args = ap.parse_args()

    a = json.load(open(args.dump))
    scenes = np.asarray(a["scene_of"])
    n_scene = len(np.unique(scenes))

    if args.vs is None:
        print(f"# Within-run paired deltas: {args.dump}\n")
        print("SA-SDR is per scene; it charges over-counting, so it is the one "
              "metric here that a system cannot game by always emitting k_max.\n")
        print("| comparison | delta dB | 95% CI | paired SD |")
        print("|---|---|---|---|")
        s = np.arange(n_scene)
        for x in args.arms[1:]:
            d = np.asarray(a["sasdr"][args.arms[0]]) - np.asarray(a["sasdr"][x])
            row(f"SA-SDR: {args.arms[0]} vs {x}", d, s)
        return 0

    b = json.load(open(args.vs))
    print(f"# Across-run paired deltas: {args.dump} minus {args.vs}\n")
    print("Same seeds, so item i is the same scene in both. Positive = the first "
          "run is better.\n")
    print("| arm / metric | delta dB | 95% CI | paired SD |")
    print("|---|---|---|---|")
    for arm in args.arms:
        key = f"{arm}+model"
        if key in a["arms"] and key in b["arms"]:
            n = min(len(a["arms"][key]), len(b["arms"][key]))
            d = np.asarray(a["arms"][key][:n]) - np.asarray(b["arms"][key][:n])
            row(f"{arm} SI-SDR", d, scenes[:n])
        if arm in a["sasdr"] and arm in b["sasdr"]:
            n = min(len(a["sasdr"][arm]), len(b["sasdr"][arm]))
            d = np.asarray(a["sasdr"][arm][:n]) - np.asarray(b["sasdr"][arm][:n])
            row(f"{arm} SA-SDR", d, np.arange(n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
