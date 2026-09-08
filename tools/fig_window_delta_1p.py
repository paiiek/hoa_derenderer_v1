#!/usr/bin/env python3
"""Single-panel variant of tools/fig_window_delta.py (SI-SDR only).

Same data, same sorting, same colour rule as the two-panel figure; the angular
panel is dropped because two reviewers independently found the stacked pair
illegible at the width the page budget allows, and the angular fact it carried
(84 % of windows improve) is stated in the caption and the text. Additive: the
original script and its output are untouched.

    python3 tools/fig_window_delta_1p.py runs/b4_test_system.json runs/b4_test_esc.json
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

new = json.load(open(sys.argv[1]))["rows"]
ship = json.load(open(sys.argv[2]))["rows"]
d = np.array([r.get("classic_esc", r["classic_cond"])["si_sdr"] for r in new]) \
    - np.array([r["classic_cond"]["si_sdr"] for r in ship])

fig, a = plt.subplots(1, 1, figsize=(3.35, 1.45))
s = np.sort(d)[::-1]
a.bar(np.arange(len(s)), s, width=1.0,
      color=np.where(s > 0, "#2b6cb0", "#c53030"))
a.axhline(0, lw=0.6, color="k")
a.axhline(np.median(d), lw=0.8, ls="--", color="k")
a.set_title(f"SI-SDR: mean {d.mean():+.2f}, median {np.median(d):+.2f} dB",
            fontsize=7.5, pad=3)
a.set_ylabel(r"$\Delta$ (dB)", fontsize=7)
a.set_xlabel("window, sorted (improvements first)", fontsize=7)
a.tick_params(labelsize=6, length=2, pad=1)
for sp in ("top", "right"):
    a.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig("paper/fig_window_delta_1p.pdf")
print("wrote paper/fig_window_delta_1p.pdf")
print(f"SI-SDR  >+1 dB {100*(d>1).mean():.0f}%  <-1 dB {100*(d<-1).mean():.0f}%")
