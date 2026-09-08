# N4 (adaptive robust scale) and N5 (offline global robust fit)

Val only, n=160, seed 0, session mixing, authored levels, nbmusic front end,
`runs/joint_real_ft/last.pt`. Every number below is a paired window-by-window
comparison with a 10^4 percentile bootstrap CI at seed 0
(`tools/nov_assoc_report.py`). The test split was not read.

Baselines: hard20 `runs/b4_val_nbmusic_dis.json` (+7.15 mean),
shipped soft `runs/b4_val_soft_all.json` (+7.69), offline forward-backward
`runs/b4_val_softfb.json` (+7.84). Per the plan's decision rule, N4/N5 are
promotable only if the paired-mean CI lower bound **vs shipped soft** is > 0
AND sign wins > 50%.

## Design

Both are additive: `link_frames_gated`, `link_frames_soft`, `_link_soft` and
`link_frames_soft_fb` are byte-identical to the versions that produced the
paper numbers, and the new code sits below a marked divider in
`spatial/tracking.py`.

**N4 `link_frames_soft_adapt` (`--classic-tracker softadapt`).** The shipped
soft linker is one damped IRLS step of the Cauchy M-estimator with the scale
c fixed at 20 deg, inherited from the hard gate; the val sweep (X26) puts the
optimum near 40 deg, so 20 is a constant nobody estimated. Here each track
keeps the last `window=32` assigned-peak distances d and sets

    c_t = max(c_floor, kappa * 1.4826 * median(|d|))

with 1.4826 the usual MAD-to-sigma consistency factor and kappa = 2.3849 the
standard Cauchy/Lorentzian tuning constant (95% asymptotic Gaussian
efficiency) — quoted, not fitted. Before the window fills, c = 20 deg, so a
short window reduces exactly to the shipped linker (tested). Remaining
hand-set numbers: `c_floor = 5 deg` (a floor, so a momentarily still track
cannot shrink its own scale to zero and freeze) and `window = 32`.

**N5 `link_frames_soft_global` (`--classic-tracker softglobal`).** Offline.
The whole window is fitted at once,

    min_{u_f}  sum_f rho_c( angle(u_f, m_f) ) + lam * sum_f ||u_f - u_{f+1}||^2

over unit vectors, by IRLS: the data weights are the same alpha(d) =
1/(1+(d/c)^2), the smoothness term is quadratic, so each iteration is one
tridiagonal solve per Cartesian component (`scipy.linalg.solve_banded`)
followed by re-normalisation onto the sphere, 8 inner iterations. The
measurements m_f are assigned by Hungarian against the current track and
re-assigned for `outer = 3` rounds, seeded from the existing forward
`_link_soft` pass. `lam` is the one new number, swept on the pre-registered
grid. Variants: `softglobaladapt` uses the N4 online scale in place of the
fixed c; `softglobalquad` makes the data term quadratic (c -> inf) and is the
**control** that separates smoothness from robustness.

## Every run

| run | file | mean | vs hard20 | vs shipped soft | vs softfb | sign wins vs soft |
|---|---|---|---|---|---|---|
| softadapt | `b4_val_nov_softadapt.json` | +7.54 | +0.40 [+0.06,+0.74] | **-0.15 [-0.35,+0.04]** | -0.30 [-0.52,-0.09] | 45.6% |
| softglobal lam=0.5 | `b4_val_nov_softglobal_lam0.5.json` | +7.86 | +0.71 [+0.30,+1.14] | +0.17 [-0.10,+0.48] | +0.02 [-0.26,+0.33] | 72.5% |
| softglobal lam=1 | `b4_val_nov_softglobal.json` | +7.85 | +0.70 [+0.31,+1.09] | +0.15 [-0.03,+0.37] | +0.01 [-0.18,+0.23] | 72.5% |
| softglobal lam=2 | `b4_val_nov_softglobal_lam2.json` | +7.88 | +0.74 [+0.37,+1.10] | +0.19 [+0.06,+0.32] | +0.04 [-0.08,+0.17] | 76.2% |
| softglobal lam=4 | `b4_val_nov_softglobal_lam4.json` | +8.00 | +0.85 [+0.49,+1.21] | **+0.30 [+0.18,+0.44]** | +0.16 [+0.04,+0.28] | 81.9% |
| softglobal lam=8 (OUT OF GRID, diagnostic) | `b4_val_nov_softglobal_lam8.json` | +8.08 | +0.93 [+0.57,+1.30] | +0.39 [+0.25,+0.54] | +0.24 [+0.12,+0.38] | 83.1% |
| softglobaladapt (lam=1) | `b4_val_nov_softglobaladapt.json` | +7.80 | +0.66 [+0.29,+1.02] | +0.11 [-0.01,+0.23] | -0.04 [-0.18,+0.10] | 73.1% |
| softglobalquad lam=4 (control) | `b4_val_nov_softglobalquad_lam4.json` | +8.00 | +0.75 [+0.39,+1.11] | +0.20 [+0.02,+0.37] | +0.06 [-0.13,+0.21] | 76.9% |

Angular error (per-frame Hungarian, median): hard20 4.93 deg, soft 4.78,
softfb 4.76, softadapt 4.78, softglobal lam=4 **4.20**, lam=8 4.08.

The lam grid is a four-way selection, so the lam=4 headline also carries a
Bonferroni(m=4) interval vs shipped soft: **+0.30 [+0.14,+0.48]** — it
survives. (lam=2 [+0.03,+0.36] survives, lam=0.5 and lam=1 do not.)

## What the win is made of

The `softglobalquad` control answers the obvious reviewer question. Of the
+0.30 dB that softglobal lam=4 takes over the shipped soft linker:

* **+0.20 [+0.02,+0.37] dB is the smoothness prior alone** — the quadratic,
  non-robust data term gets it too;
* **+0.10 [+0.01,+0.25] dB is the robustness of the loss** (robust minus
  quadratic, both lam=4, median +0.00, 97/63).

So the honest description of N5 is "an offline smoothness prior on the
trajectory, plus a small robustness bonus", not "a robust global fit". The
robust term's CI clears zero but its median is essentially zero: it wins a
minority of windows by a lot rather than helping typically.

## Verdicts against the decision rule

**N4 softadapt: NEGATIVE — goes to "What does not work".** vs shipped soft the
paired mean is -0.15 [-0.35,+0.04] dB with 45.6% sign wins; it fails both
halves of the rule and is beaten by plain softfb by -0.30 [-0.52,-0.09]. It
does beat hard20 (+0.40 [+0.06,+0.74]), i.e. it is still a soft linker, just a
worse one than the fixed 20 deg. The interpretation is consistent with X26:
the residual median on these windows is small (angle median ~4.8 deg), so the
estimated scale is pinned near the 5 deg floor for most tracks — well below
both 20 and the swept optimum near 40 — and a too-small c under-weights good
peaks. The direction is not that adaptivity is wrong but that the *residual of
a well-tracked source* is the wrong statistic to set c from; a scale driven by
the peak-to-track distances of the REJECTED peaks would be the next thing to
try, and is not tried here.

**N5 softglobal: POSITIVE at lam=4, promotable, with two caveats.**
+0.30 [+0.18,+0.44] dB vs shipped soft, 81.9% sign wins, Bonferroni-safe over
the grid, and it also clears the strictly harder softfb baseline
(+0.16 [+0.04,+0.28]). The caveats belong in any pre-registration draft:

1. **lam=4 is the grid endpoint and the curve is still climbing** — the
   out-of-grid lam=8 diagnostic is better still (+0.39). The pre-registered
   grid did not bracket the optimum, so lam is a knob that a test-split claim
   would have to fix in advance rather than read off the best val point.
2. **Most of the gain is the smoothness prior, not the robust loss** (above).
   A paper claim phrased as "robust global association" would overstate what
   the control supports.

**softglobaladapt: NULL.** +0.11 [-0.01,+0.23] vs soft at lam=1, i.e. no
better than plain softglobal at the same lam (+0.15) — the N4 scale does not
help here either, consistent with the N4 verdict.

## Reproduce

    python3 -m pytest tests/test_tracking_adapt_global.py -q
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 -u \
      tools/b4_real_eval.py --joint runs/joint_real_ft/last.pt --mixing session \
      --levels authored --classic-spec nbmusic --n 160 --side val --device cuda:1 \
      --classic-tracker softglobal --global-lam 4 \
      --out runs/b4_val_nov_softglobal_lam4.json
    python3 tools/nov_assoc_report.py runs/b4_val_nov_softglobal_lam4.json

---

# Iteration 2 (N5 only)

## Rule, stated BEFORE any of the iteration-2 numbers were computed

1. **lam curve.** Run lam in {16, 32, 64} to bracket. The reported operating
   point is the **interior maximum** of the paired-mean-vs-soft curve over the
   whole grid actually tried, {0.5, 1, 2, 4, 8, 16, 32, 64}; if the curve does
   not turn inside that range, say so and treat lam as unbracketed rather than
   quoting the endpoint as an optimum. Every comparison at the chosen lam
   carries a Bonferroni interval at alpha = 0.05/8.
2. **Motion split.** The gain is split by the reference trajectory's mean
   angular speed into terciles (slow/medium/fast) at the chosen lam and at
   lam=4. **If the paired gain is concentrated in the slow tercile — i.e. the
   fast tercile's CI includes zero while the slow tercile's does not — the
   conclusion is written as "the prior exploits that these sources barely
   move", and that limitation goes in the verdict**, whatever the pooled
   number says. Also reported: the gain on the X24 burst set (hard-20 windows
   with a >20 deg run of at least 1 s, 19/160 in `runs/val_burstiness.json`)
   against the other 141.
3. **Robustness bonus.** The `softglobalquad` control is repeated at the chosen
   lam so the robust-minus-quadratic difference is quoted at the same lam as
   the headline.

## The lam curve (paired vs shipped soft, Bonferroni m=8 over the whole grid tried)

| lam | vs shipped soft | Bonferroni(m=8) | wins | vs softfb |
|---|---|---|---|---|
| 0.5 | +0.17 [-0.11,+0.48] | [-0.21,+0.62] | 72.5% | +0.02 [-0.26,+0.33] |
| 1 | +0.15 [-0.03,+0.37] | [-0.09,+0.47] | 72.5% | +0.01 [-0.18,+0.23] |
| 2 | +0.19 [+0.06,+0.32] | [+0.01,+0.38] | 76.2% | +0.04 [-0.08,+0.17] |
| 4 | +0.30 [+0.18,+0.44] | [+0.13,+0.50] | 81.9% | +0.16 [+0.05,+0.28] |
| 8 | +0.39 [+0.25,+0.54] | [+0.20,+0.60] | 83.1% | +0.24 [+0.12,+0.38] |
| **16** | **+0.39 [+0.23,+0.56]** | **[+0.17,+0.63]** | 76.9% | +0.25 [+0.11,+0.39] |
| 32 | +0.25 [+0.04,+0.45] | [-0.05,+0.53] | 66.2% | +0.10 [-0.10,+0.29] |
| 64 | +0.04 [-0.22,+0.30] | [-0.33,+0.38] | 58.1% | -0.10 [-0.35,+0.14] |

**The curve turns.** It rises to a flat plateau at lam = 8-16 (+0.39 at both,
statistically indistinguishable), decays at 32 and is gone at 64. By the
pre-stated rule the operating point is the interior maximum, **lam = 16**;
lam = 8 is the equally-defensible choice and the plateau, not the argmax, is
what should be quoted. Iteration 1's worry that lam was unbracketed is
resolved: the endpoint lam=4 was on the way up, not at the top.

At lam=16: arm mean +8.09 dB (soft +7.69, softfb +7.84, hard20 +7.15), median
angular error **4.10 deg** (soft 4.78, hard20 4.93).

## Does the prior just exploit sources that barely move? No.

Reference speed per window (`tools/nov_speed.py` -> `runs/val_refspeed.json`,
same draw loop as `burstiness.py`, re-derivation only, no arm re-run): median
**31.8 deg/s**, terciles at 27.0 and 37.0 deg/s, max 96.4 deg/s. These sources
are not static.

softglobal - soft by speed tercile:

| split | lam=4 | lam=16 |
|---|---|---|
| slow (n=54) | +0.32 [+0.18,+0.48] | +0.41 [+0.19,+0.63] |
| medium (n=53) | +0.29 [+0.04,+0.54] | +0.44 [+0.09,+0.79] |
| fast (n=53) | +0.30 [+0.06,+0.59] | +0.34 [+0.07,+0.65] |
| corr(speed, gain) | -0.05 | -0.08 |

**The gain is flat across speed and every tercile's CI clears zero**, including
the fast one. The pre-stated "if it concentrates in the slow tercile" branch
does NOT fire; the reviewer objection is answered by measurement. The
correlation between window speed and gain is ~0.

Burst split (X24 set: 19/160 windows where hard-20 carries a >20 deg run of at
least 1 s):

| split | lam=4 | lam=16 |
|---|---|---|
| burst (n=19) | +0.35 [+0.07,+0.63] | +0.27 [-0.33,+0.86] |
| non-burst (n=141) | +0.30 [+0.16,+0.45] | +0.41 [+0.24,+0.59] |

This gain is NOT the X24 burst mechanism: it is if anything slightly weaker on
the burst windows and is carried by the other 141. Soft-over-hard (X24) and
global-over-soft are two different effects, which is a point in the method's
favour -- they are not competing for the same windows -- but it also means the
burst story cannot be reused to explain N5.

## What the win is made of, restated at the chosen lam

| control | vs shipped soft | robust minus quadratic |
|---|---|---|
| lam=4 | quad +0.20 [+0.02,+0.37] | **+0.10 [+0.01,+0.25]** |
| lam=16 | quad **+0.40 [+0.23,+0.57]** | **-0.00 [-0.09,+0.08]**, median -0.00, 65/95 |

**At the operating point the robust loss buys nothing.** The quadratic control
reaches the same +0.39/+0.40 dB and the same 8.09 arm mean; robust minus
quadratic is -0.003 [-0.094,+0.079]. The small +0.10 dB robustness bonus seen
at lam=4 does not survive to the optimum -- with a strong enough smoothness
term the trajectory is already stiff enough to ignore an outlying peak, so the
robust weight has nothing left to reject.

## Updated verdict (supersedes iteration 1's N5 verdict)

**N5 is POSITIVE and promotable, but it is an OFFLINE TRAJECTORY SMOOTHER, not
a robust global fit.** +0.39 dB [+0.23,+0.56] vs shipped soft
(Bonferroni(m=8) [+0.17,+0.63]), +0.25 [+0.11,+0.39] over the harder softfb
baseline, 4.78 -> 4.10 deg median angular error, at an interior lam on a
plateau, with the gain flat across source speed. Any pre-registration or paper
text must:

* call it a **quadratic smoothness prior on the trajectory**, since the
  robust-vs-quadratic control is a null at the operating point (the Cauchy loss
  earns its place in the CAUSAL linker, where X26/Table 2 measured it -- not
  here);
* **fix lam in advance** (8 or 16; the plateau makes that defensible, but the
  value was still chosen on val over an 8-point grid, and the honest framing is
  "one knob, chosen on the tuning split, on a flat plateau", not "no knobs");
* not claim it as the burst mechanism -- the burst set is where it helps least.

The earlier caveat "lam=4 is the grid endpoint" is retired; the earlier caveat
"most of the gain is smoothness" is strengthened to "all of it is".

**N4 is unchanged: NEGATIVE.**
