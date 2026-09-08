# H — textbook PDA and JPDA: implementation and TUNING-SPLIT result

Tuning split only (val, n = 160, seed 0, session mixing, authored levels,
nbmusic front end, `runs/joint_real_ft/last.pt`, known k in {2,3}). **No
held-out run was issued.** The single held-out read is pre-registered in
`H_pda_jpda_prereg.md` and has not happened.

## Why these arms exist

Table 2's "PDA-shaped" and "JPDA-shaped" rows are alpha-weighted
multi-measurement updates inside `_link_soft`. §3 already says they carry "no
Kalman state, innovation covariance, clutter density, p_D or gate", and the
paper refuses to read anything about PDA or JPDA proper off them. The GPT review
of 2026-09-07 (R1) asked for the real filters. These are the real filters.

## What was implemented

`spatial/tracking.py::link_frames_pda(az, el, mode={"pda","jpda"}, q, r_deg,
p_gate, clutter, p_D)`:

* per-track state `[az, el, az_dot, el_dot]` in degrees, constant-velocity
  transition F with the standard continuous-white-noise-acceleration Q(q);
* measurement `H = [I 0]`, `R = r_deg^2 I`, azimuth residual wrapped to
  (-180, 180];
* innovation covariance `S = H P H' + R`, Kalman gain `K = P H' S^-1`;
* **chi-square validation gate** on the Mahalanobis distance, `g^2 =
  chi2_2(P_G) = -2 ln(1 - P_G)`;
* **parametric PDA likelihood ratio** `p_D N(nu; 0, S) / lambda` per validated
  measurement, with `lambda` a Poisson clutter density per deg²;
* PDA: `beta_0 = (1 - p_D P_G) / [(1 - p_D P_G) + sum_j L_j]`, per track
  independently. JPDA: every feasible joint event enumerated — each track takes
  at most one measurement and each measurement feeds at most one track, an
  unassigned track contributing `(1 - p_D)` — and the marginals read off;
* update from the beta-weighted combined innovation, covariance
  `P = beta_0 P_pred + (1 - beta_0) P_c + K [sum_j beta_j nu_j nu_j' - nu nu'] K'`,
  i.e. with the spread-of-innovations term.

The state is in az/el rather than on the sphere, so it inherits the usual polar
distortion; the corpus is near-horizontal and the alternative (a Cartesian state
that leaves the sphere between predict and update) is the one
`smooth_tracks_rts` already documents. Stated, not tuned.

**Scope.** These are association baselines: k is given, tracks are born once on
the first frame with finite peaks and never die — what every other Table 2 arm
does. Nothing about counting may be read off them.

Tests: `tests/test_tracking_pda_true.py`, 11 cases. The load-bearing ones are
the numerical reduction to a plain Kalman filter when `p_D = 1`, `P_G -> 1` and
one measurement per track (both modes, `atol = 1e-9`); the JPDA marginals being
probabilities that sum to 1 per track and to at most 1 per measurement; and the
textbook contrast on a deterministic crossing with clutter — **PDA coalesces
onto one track and JPDA does not**, which is exactly why JPDA was invented.
Full suite: 186 pass.

## How the parameters were chosen (angular error, never SI-SDR)

`tools/nov_pdajpda_tune.py`, the recipe of `tools/nov_rts_tune.py`: replay the
same 160 tuning windows, run the narrowband-MUSIC front end **once** per window,
then run every grid point on that one set of peaks and score it by the
per-window **median Hungarian angular error** against the reference
trajectories. No separator, no head, no SI-SDR anywhere in the selection.

The grid is staged, not factorial (1008 factorial points cost about 6 h of
replay; the stages cost about 40 min): stage A sweeps `q` x `r` at the centre of
the association parameters, stage B sweeps `P_G` x `lambda` x `p_D` at stage A's
winner. Both optima are **interior** in every parameter after one grid
extension per mode (`q` down to 0.001 for PDA, `lambda` down to 1e-6 for JPDA).

| | q (deg²/frame³) | r (deg) | P_G | lambda (per deg²) | p_D | mean of per-window median angle |
|---|---|---|---|---|---|---|
| **true PDA (selected)** | 0.03 | 5 | 0.99 | 1e-3 | 0.99 | **8.394** |
| **true JPDA (selected)** | 1 | 10 | 0.999 | 1e-4 | 0.9 | **5.169** |
| soft Cauchy (reference) | — | — | — | — | — | 5.391 |
| hard 20 deg gate | — | — | — | — | — | 8.439 |

Grid spread, for scale: PDA ran from 8.39 to 36.4 deg over stage B and to 34.2
deg over stage A; JPDA from 5.17 to 42.7. The filters are sensitive to `q`, `r`
and to `p_D` at high clutter density, and both selected points sit in a flat
region rather than on a spike.

Files: `runs/pda_jpda_tune/tuneA.json`, `tuneA2.json`, `tuneB_pda.json`,
`tuneB_jpda.json`, `tuneB_jpda_lam.json` with the matching `.out` logs.

## Tuning-split separator result (one full run per arm)

`runs/b4_val_truepda.json`, `runs/b4_val_truejpda.json`, both at the frozen
settings above; `tools/pda_true_report.py`, output in
`runs/pda_jpda_tune/report.out`. Paired by `(ids, offset)`, 10^4 percentile
bootstrap, seed 0; Bonferroni m = 9 is the seven comparisons of X25 plus these
two arms.

Unpaired means of the classical arm (dB) and median angle (deg):

| arm | mean | median | median angle |
|---|---|---|---|
| hard 20 deg | +7.15 | +8.28 | 4.93 |
| soft Cauchy | +7.69 | +8.29 | 4.78 |
| PDA-shaped | +2.97 | +2.65 | 9.84 |
| JPDA-shaped | +5.94 | +6.64 | 6.06 |
| **true PDA** | +7.13 | +7.59 | **4.51** |
| **true JPDA** | +7.71 | +8.62 | **4.58** |

Paired differences (SI-SDR, dB):

| comparison | paired mean [95 % CI] | Bonferroni m=9 | median | wins/losses | paired angle (deg) |
|---|---|---|---|---|---|
| soft − true PDA | **+0.56** [+0.13, +1.01] | [−0.06, +1.21] | −0.03 | 67/93 | −3.00 [−4.37, −1.76] |
| **soft − true JPDA** | **−0.02** [−0.20, +0.15] | [−0.28, +0.22] | −0.01 | 75/85 | **+0.22** [+0.16, +0.28] |
| true PDA − hard20 | −0.02 [−0.51, +0.45] | [−0.73, +0.64] | +0.09 | 103/57 | −0.04 [−1.12, +1.09] |
| true JPDA − hard20 | +0.56 [+0.23, +0.91] | [+0.10, +1.07] | +0.05 | 99/61 | −3.27 [−4.61, −2.06] |
| true PDA − PDA-shaped | +4.16 [+3.49, +4.86] | [+3.23, +5.16] | +3.27 | 140/20 | −8.49 |
| true JPDA − JPDA-shaped | +1.77 [+1.29, +2.28] | [+1.10, +2.49] | +0.99 | 126/34 | −4.74 |
| true JPDA − true PDA | +0.58 [+0.11, +1.06] | [−0.05, +1.28] | −0.01 | 70/90 | −3.23 |

## Reading, as measured

1. **The true JPDA arm ties the soft linker.** Paired mean −0.02 dB with a CI
   of ±0.2 dB, and the sign count goes the wrong way for the soft arm (75/85).
   On **angle** the tuned JPDA is better by 0.22 deg with a CI that excludes
   zero. This is the strongest counter-evidence in the leg and it is stated
   first: on the tuning split, textbook JPDA is not beaten by the soft weight.
2. **The shaped proxies understated both filters badly.** True PDA beats
   PDA-shaped by +4.16 dB and true JPDA beats JPDA-shaped by +1.77 dB. The
   paper's refusal to read PDA-proper claims off the shaped rows was correct,
   and the measured gap says how wrong those rows would have been.
3. **True PDA is roughly the hard gate.** −0.02 dB against hard20, better in
   angle by nothing measurable, and the soft linker's +0.56 dB over it does not
   survive Bonferroni. PDA's coalescence at crossings, visible in the unit test,
   is the mechanism.
4. The paper's own framing survives on **cost**, not on accuracy against JPDA:
   the soft weight is one Cauchy-weighted step with no filter state, while JPDA
   carries a Kalman state per track, a gate, a clutter model and an enumeration
   over joint events. Whether the accuracy tie holds on the held-out split is
   the pre-registered question, and `H_pda_jpda_prereg.md` names the tie as the
   expected outcome before the read.

## Commands

    scripts/h_pda_jpda.sh        # stages 1 and 2, tuning split only
    python3 tools/pda_true_report.py
