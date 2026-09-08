# G — k = 4 and 5: RESULT (val, one run each, 2026-08-30)

Executes `G_k45_prereg.md`. Rule: extends at a k iff paired soft − hard20 CI
lower bound > 0. Both runs complete (`scripts/g_k45.sh`), n = 160 windows per k.

| k | k_sub | hard20 mean | soft mean | soft − hard [95 % CI] | median | wins/losses | angle hard → soft (paired Δ) | oracle-trajectory arm | classic − head (hard arm) |
|---|---|---|---|---|---|---|---|---|---|
| 2/3 (paper val, X10) | 3 | +7.15 | +7.69 | +0.55 [+0.21, +0.88] | +0.05 | 122/38 | 4.8° → 3.9° (−3.05°) | +12.6 | +7.15 |
| **4** | 4 | +1.47 | +2.15 | **+0.69 [+0.34, +1.04]** | +0.06 | 111/49 | 9.3° → 6.5° (−2.76 [−3.82, −1.77]) | +3.66 | +6.17 [+5.56, +6.78] |
| **5** | 5 | −1.01 | −0.26 | **+0.76 [+0.49, +1.02]** | **+0.30** | 110/50 | 10.9° → 7.4° (−3.50 [−4.46, −2.59]) | +1.40 | +6.28 [+5.75, +6.81] |

## Verdict under the rule

**EXTENDS at k = 4 and at k = 5.** Both CI lower bounds are > 0. Two readings,
as measured:

1. The paired gain is stable-to-rising with k (+0.55 → +0.69 → +0.76) while the
   absolute level of every arm collapses (hard +7.15 → −1.01, oracle +12.6 →
   +1.40): at five sources the fifth-order pipeline is near its separation
   floor, and the association weight still recovers a consistent fraction of
   what remains. At k = 5 the *median* window moves for the first time
   (+0.30 against +0.05 at k ≤ 3): with more tracks the hard gate's burst
   failure stops being a minority event, which is the X24 mechanism.
2. The learned head keeps losing to MUSIC at every k (+6.2 dB at k = 4, 5).

Not claimed: monotonicity in k (not pre-registered; +0.69 vs +0.76 is not
separated), and anything about blind counting at k > 3 (k_max = 3 in the
counter; a k = 4/5 window cannot be counted right by construction — this is
now stated in §6).

## Runtime (weakness #7 of the experiments review)

From the same runs, one RTX 2080 Ti, 4 BLAS threads, 6 concurrent jobs sharing
two GPUs: 471 s (hard) vs 475 s (soft) for 160 four-second windows at k = 4,
636 vs 645 s at k = 5 — i.e. **≈2.9–4.0 s per window for the whole pipeline
(head, MUSIC front end, association, beamformer, mask network, oracle arm)**,
and the soft weight costs the same as the gate to within 1 %. The
pre-registered escalation path is the only expensive component (≈3.9 s per
escalated window, 46 % of windows, +1.8 s/window on average, SB24).

## Commands

    scripts/g_k45.sh      # 4 runs: --k {4,5} --classic-ksub {4,5} x {gate, soft}
