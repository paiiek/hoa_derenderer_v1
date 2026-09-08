# Novelty leg — synthesis (2026-08-28, all val; test untouched)

Five directions were built, run and reported (`N1_softbd.md`, `N2_closed_loop.md`,
`N3_softlearn.md`, `N4_N5_scale_global.md`). Baselines: hard20 `b4_val_nbmusic_dis`
(+7.15), shipped soft `b4_val_soft_all` (+7.69), d13-blind system `b4_val_bk2_system` (+5.09).

## Scoreboard (paired SI-SDR, 10^4 bootstrap, seed 0, n=160)

| dir | arm | vs baseline | sign wins | rule | what it is |
|---|---|---|---|---|---|
| **N1** | two-stage blind-k: existence counter (k̂ 95.6%, CV 94.4%) → shipped soft linker | **+2.62 [+1.98,+3.28]** vs d13-blind system; **+0.01 [−0.06,+0.11]** vs known-k soft; soft−hard under blind k **+0.52 [+0.19,+0.86]** | 94.8% (ties excl.) / 121:39 | **PASS** | blind-k penalty (2.26 dB) eliminated; headline survives without k |
| **N5** | offline quadratic smoothness prior on the trajectory (IRLS), λ=8–16 plateau | **+0.39 [+0.23,+0.56]** vs soft; +0.25 vs softfb | 77–83% | **PASS** (Bonf m=8) | angle 4.78→4.10°; robust term null at optimum; gain flat across source speed |
| **N3** | 161-param learned association weight (causal) | **+0.32 [+0.13,+0.52]** (3-seed avg) vs soft | 53–59% | **PASS** (3/3 seeds) | mechanism = contention + peak strength (ablation); subsumed by N5 offline (overlap, not additive) |
| N2 | closed-loop EM (stems → masked-cov MUSIC → re-associate) | +0.16 [−0.04,+0.37] vs soft; target set (n=10) +1.9 | 51% | FAIL | angle −0.47° real; no truth-free gate finds the paying windows; k=3 harmed |
| N4 | adaptive robust scale (per-track MAD) | −0.15 [−0.35,+0.04] vs soft | 46% | FAIL | scale pins at floor; wrong statistic |

## What this does to the paper

1. **The known-k caveat becomes a result.** §6 currently concedes the headline is null under
   blind k. With N1 the pipeline counts for itself at 95.6% and the soft-vs-hard gain
   survives (+0.52 val). The blind-k soft arm even beats the known-k hard arm (+0.56).
   This is the single biggest lift: it removes the "not deployable" reading.
2. **A methodological claim appears: existence as a second use of the same weight.**
   The gate→Cauchy-weight story extends to fixed-k→soft-existence (deterministic
   Bernoulli/PHD limit). It is only worth 2 dB *as a counter*; tracking with it loses 1.7 dB —
   an honest, mechanism-level finding (N1 iter 3).
3. **"Where learning belongs."** The paper's negative (14.6 M-param front end −5.16 dB) pairs
   with a positive: 161 params in the association step +0.3 dB, 3/3 seeds, ablation-backed.
   Narrowed by the N3/N5 overlap to the *causal* linker; offline, a quadratic smoother gets
   there without learning. Both halves are reportable and the pairing is the novelty.
4. **Offline smoothing (N5)** is a modest, honest addition (+0.39) — one knob on a plateau;
   must be called a smoothness prior, not a robust global fit.
5. N2/N4 go to "What does not work" with their mechanisms (association step already at the
   separator's insensitivity floor at ~4.8°; no truth-free capture detector exists).

## Proposed pre-registration for ONE more test read (draft; not executed)

Arms, all thresholds/checkpoints frozen at val values: (1) bk3_soft = `--blind-k-mode softbd
--classic-tracker soft`; (2) bk3_gated = same with `gate`; (3) softglobal λ=16; (4) softlearn
seed-0 ckpt; baselines soft_knownk, hard_knownk, bk2_system as already read. Statistics: paired
mean + 10^4 bootstrap CI, sign test, k̂ Wilson CI. Pre-declared successes: (1)−bk2_system > 0;
(1)−(2) > 0; (1)−soft_knownk ≥ −0.5 (one-sided); (3)−soft > 0; (4)−soft > 0. Bonferroni m=5.
This would be the paper's **third** test read; §2 Protocol must say "three, each pre-registered".

## Integrity

All edits additive (tracking.py 0 deleted lines; shipped arms reproduce to 0.00 dB in every
leg's iteration-0/zero-residual check); 138 tests pass; no `--side test` run anywhere.

## TEST READ (third, pre-registered; 2026-08-28) — RESULT

| H | claim | test | Bonf m=5 | verdict |
|---|---|---|---|---|
| H1 | two-stage blind-k non-inferior to known-k soft (≥ −0.5) | −0.32 [−0.68,+0.03] | [−0.81,+0.12] | **FAIL** (counter 95.6% val → 78.8% test; loss confined to 34 miscounted windows, 0.00 on the 126 counted right) |
| H2 | soft > hard under blind k | **+1.19 [+0.64,+1.75]** | [+0.47,+1.92] | **PASS** (124/36) |
| H3 | existence counter > d13 blind | **+2.20 [+1.53,+2.93]** | [+1.33,+3.16] | **PASS** |
| H4 | offline smoothness prior > soft | **+0.43 [+0.21,+0.67]** | [+0.15,+0.74] | **PASS** (120/40, median +0.19) |
| H5 | learned association weight > soft | +0.37 [+0.00,+0.77] | [−0.11,+0.89] | **FAIL** on the corrected CI (uncorrected lower bound = 0.00; 89/71) |

Consequences per the pre-registered table: H1 fails → blind-k stays a §6 limitation, but now
quantified with the pipeline's own counter (78.8%, k̂ error costs −1.52 dB on 21% of windows);
H2 passes → abstract may say the soft-vs-hard gain survives when the pipeline estimates k
(+1.19, about the known-k size +1.14); H3 passes → the existence counter is a method
contribution (second use of the Cauchy weight); H4 passes → offline row in §4;
H5 fails → §5, reported honestly as "+0.3 on val (3 seeds), +0.37 [+0.00,+0.77] on test,
not significant after correction". Test is now closed.
