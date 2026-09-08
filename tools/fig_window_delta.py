#!/usr/bin/env python3
"""Figure: the per-window delta distribution, sorted.

The paired mean is +1.21 dB and the paired median is +0.05. Both are true and a
reviewer who sees only the first is entitled to feel misled, so the figure is
the honest form of the result: every window, sorted, gains and losses drawn at
the same scale, with the median line marked so the tail structure is visible
rather than argued.

    python3 tools/fig_window_delta.py runs/b4_test_system.json runs/b4_test_esc.json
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
da = np.array([r.get("classic_esc_deg", r["classic_deg"]) for r in new]) \
    - np.array([r["classic_deg"] for r in ship])

# One ICASSP column is 3.3 in wide. Side-by-side panels at that width are
# unreadable (measured: the first draft lost its tick labels), so the two
# panels stack instead.
fig, ax = plt.subplots(2, 1, figsize=(3.35, 2.75))
# `good` is the sign that means "better", which is OPPOSITE for the two panels:
# more dB is better, less angular error is better. Drawing both with one rule
# would paint every angular improvement in the loss colour.
for a, x, lab, unit, good in ((ax[0], d, "SI-SDR", "dB", +1),
                              (ax[1], da, "angular error", "deg", -1)):
    s = np.sort(x)[::-1] if good > 0 else np.sort(x)
    a.bar(np.arange(len(s)), s, width=1.0,
          color=np.where(s * good > 0, "#2b6cb0", "#c53030"))
    a.axhline(0, lw=0.6, color="k")
    a.axhline(np.median(x), lw=0.8, ls="--", color="k")
    a.set_title(f"{lab}: mean {x.mean():+.2f}, median {np.median(x):+.2f} {unit}",
                fontsize=7.5, pad=3)
    a.set_ylabel(f"$\\Delta$ ({unit})", fontsize=7)
    a.tick_params(labelsize=6, length=2, pad=1)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
ax[1].set_xlabel("window, sorted (improvements first)", fontsize=7)
ax[0].set_xticklabels([])
fig.tight_layout()
fig.savefig("paper/fig_window_delta.pdf")
fig.savefig("paper/fig_window_delta.png", dpi=160)
print("wrote paper/fig_window_delta.{pdf,png}")
print(f"SI-SDR  >+1 dB {100*(d>1).mean():.0f}%  <-1 dB {100*(d<-1).mean():.0f}%  "
      f"worst {d.min():+.1f}  best {d.max():+.1f}")
print(f"angular improved {100*(da<0).mean():.0f}%  worsened {100*(da>0).mean():.0f}%")
