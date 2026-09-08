#!/usr/bin/env python3
"""Forest plot: paired soft - hard SI-SDR across synthetic productions.

One row per synthetic production from `runs/synth_forest.json`, plus the real
tuning-split production read from NUMBERS.md (X15/X10, val n=160, +0.55
[+0.21, +0.88]) as a reference row. Single-column width.

    python3 tools/fig_forest_synth.py --json runs/synth_forest.json \
        --out paper/fig_forest_synth.pdf
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

# X15 / X10, val n=160, Cauchy c=20 soft vs hard 20 gate. NOT recomputed here.
REAL = ("real tuning split (X15)", 0.55, 0.21, 0.88, 160)

LABEL = {
    "P1_harm_flat": "P1 harmonic, 0 dB spread",
    "P2_harm_spread10": "P2 harmonic, 10 dB spread",
    "P3_harm_spread20": "P3 harmonic, 20 dB spread",
    "P4_k2": "P4 k = 2 only",
    "P5_k3": "P5 k = 3 only",
    "P6_fast": "P6 fast motion (60 deg/s)",
    "P7_room": "P7 shoebox room",
    "P8_speech": "P8 real speech stems",
    "P9_noise": "P9 noise-like stems",
    "P10_slakh": "P10 Slakh2100 music stems",
}
ORDER = list(LABEL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="runs/synth_forest.json")
    ap.add_argument("--out", default="paper/fig_forest_synth.pdf")
    args = ap.parse_args()
    S = json.load(open(args.json))["summary"]

    rows = []
    for tag in ORDER:
        if tag not in S:
            continue
        m, lo, hi = S[tag]["si_sdr_paired_mean"]
        rows.append((LABEL[tag], m, lo, hi, S[tag]["n"]))
    rows.append(REAL)

    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.35, 0.30 * len(rows) + 0.75))
    ys = list(range(len(rows)))[::-1]
    for y, (lab, m, lo, hi, n) in zip(ys, rows):
        real = lab.startswith("real")
        c = "#b2182b" if real else "#2166ac"
        ax.plot([lo, hi], [y, y], color=c, lw=1.1,
                solid_capstyle="butt", zorder=2)
        ax.plot([m], [y], marker="D" if real else "o", ms=3.4, color=c, zorder=3)
    ax.axvline(0.0, color="0.35", lw=0.7, ls="--", zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{lab}  (n={n})" for lab, *_ , n in rows])
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("paired SI-SDR, soft $-$ hard 20$^\\circ$ gate  [dB]")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2, pad=1.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
