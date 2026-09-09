# H — textbook PDA and JPDA on the held-out split: RESULT

Reports against `H_pda_jpda_prereg.md` (with its 2026-09-08 amendment) and
nothing else. The held-out split was read **once**, on 2026-09-08, for the two
runs the pre-registration names. No parameter was re-tuned, no third arm added.
Nothing in this document was chosen after the read.

## The read that happened

| | |
|---|---|
| when | 2026-09-08, 15:32–15:42 KST |
| what | `runs/b4_test_truepda.json`, `runs/b4_test_truejpda.json` |
| logs | `runs/b4_test_truepda.out`, `runs/b4_test_truejpda.out` |
| driver | `runs/h_read4.sh`, `runs/h_read4.log` |
| aggregation | `python3 tools/pda_true_report.py --side test` → `runs/pda_jpda_tune/report_test.out` |
| commands | exactly the two in the pre-registration, frozen parameters unchanged |

Both arms exited 0 and completed all 160 windows. Neither crashed, so the
repeat clause of the pre-registration's Discipline section was never invoked.
Incident: the main session's *wait loop* — a shell poller, outside the
evaluation — was killed twice by the harness while the runs were in flight. The
evaluation processes were untouched, both JSONs are complete at n = 160, and no
run was restarted. The report script may be re-run (re-aggregation only); the
held-out split is now closed for this leg.

Pairing is the pre-registered one: `classic_cond` of `runs/b4_test_system.json`
(soft, pre-escalation) and of `runs/b4_test_esc.json` (hard \ang{20}), both
already read, paired by `(ids, offset)`. Bootstrap 10^4, seed 0, 95 % CI;
Bonferroni m = 4 over the held-out family H6a–H6d.

## Measured, held out (n = 160)

Unpaired means of the classical arm (SI-SDR, dB) and median angle (deg):

| arm | mean | median | median angle |
|---|---|---|---|
| hard \ang{20} | +3.40 | +4.31 | 5.77 |
| soft Cauchy | +4.55 | +4.90 | 4.32 |
| true PDA | +2.85 | +3.25 | 5.51 |
| true JPDA | +4.67 | +5.46 | 4.23 |

Paired differences:

| comparison | paired mean [95 % CI] | Bonferroni m=4 | median | wins/losses | paired angle (deg) |
|---|---|---|---|---|---|
| **soft − true JPDA** | **−0.13** [−0.58, +0.32] | **[−0.74, +0.44]** | −0.00 | 79/81 | +0.12 [−0.69, +0.93] |
| soft − true PDA | +1.69 [+0.98, +2.41] | [+0.78, +2.59] | +0.04 | 88/72 | −7.26 [−9.48, −5.10] |
| true JPDA − hard \ang{20} | +1.27 [+0.70, +1.87] | [+0.57, +2.04] | +0.08 | 101/59 | −7.36 [−9.50, −5.28] |
| true PDA − hard \ang{20} | −0.55 [−1.23, +0.11] | [−1.41, +0.28] | +0.02 | 83/77 | +0.02 [−2.30, +2.37] |
| true JPDA − true PDA | +1.82 [+1.12, +2.53] | [+0.93, +2.74] | +0.02 | 87/73 | −7.38 [−9.50, −5.39] |

## Hypotheses, decided by the pre-registered rules

| | statement | rule | measured | verdict |
|---|---|---|---|---|
| **H6a** | soft non-inferior to true JPDA, δ = 0.5 dB | Bonf. lower bound > −0.5 | **−0.74** | **FAIL** |
| **H6b** | soft non-inferior to true PDA, δ = 0.5 dB | Bonf. lower bound > −0.5 | +0.78 | **PASS** |
| **H6c** | soft − true PDA > 0 | Bonf. lower bound > 0 | +0.78 | **PASS** |
| **H6d** | soft − true JPDA > 0 | Bonf. lower bound > 0 | −0.74 | **FAIL** (pre-stated as expected) |
| **H6e** | both true filters beat their shaped proxies | tuning split only | +4.16, +1.77 | **PASS** (already settled, `H_pda_jpda_tune.md`) |

Two of four held-out hypotheses fail. H6d's failure was pre-stated. H6a's was
not: the pre-registration named a tie as the expected outcome, and the point
estimate is a tie (−0.13 dB, CI spanning zero, sign 79/81), but the corrected
interval is 0.24 dB too wide on the low side to establish non-inferiority at
0.5 dB.

## The pre-committed outcome that applies

Quoted from the pre-registration, verbatim:

> **Non-inferiority fails at 0.5 dB**: the soft linker is reported as worse than
> the true filter by the measured amount, and the corresponding claim comes out
> of the paper.

So the paper may **not** say the soft weight "matches textbook JPDA within
0.5 dB". The measured amount is −0.13 dB with a corrected interval of
[−0.74, +0.44]: a point-estimate tie whose equality is not statistically
established at the registered margin.

## Reading, as measured

1. **Textbook JPDA gets the same association gain.** True JPDA beats the hard
   \ang{20} gate by **+1.27 dB** [+0.70, +1.87] held out, indistinguishable in
   size from the paper's headline association gain (+1.14 dB, X1), and by
   \ang{-7.36} in angle. The association gain the paper reports is real and a
   classical filter reaches it too.
2. **The soft weight is not shown to equal it.** −0.13 dB point estimate, 79/81
   by sign, angle +0.12 deg — a tie by every point statistic, but the corrected
   lower bound (−0.74) misses the 0.5 dB margin. What the soft weight adds over
   JPDA is **cost and simplicity**, not accuracy: no Kalman state, no
   innovation covariance, no validation gate, no clutter density, no p_D, no
   enumeration of joint events, and no parameter tuned beyond the inherited c.
3. **True PDA is worse than the hard gate** (−0.55 dB [−1.23, +0.11], angle
   flat), and the soft weight beats it by +1.69 dB [+0.98, +2.41] with the
   corrected interval clear of zero. The mechanism is the one the unit test
   isolates: PDA coalesces at crossings because it lacks joint exclusivity.
   True JPDA − true PDA is +1.82 dB, which is that repair, measured.
4. **The tuning split predicted the sign and understated the spread.** There the
   soft−JPDA gap was −0.02 dB with a ±0.2 dB CI; held out it is −0.13 with a
   ±0.45 CI, which is why non-inferiority survives on tuning and does not here.
   The direction never changed.
5. **H6e stands unchanged**: the shaped Table 2 proxies understate the real
   filters by +4.16 and +1.77 dB, so the paper's refusal to read PDA-proper
   claims off them was correct, and the shaped rows are now reported beside the
   real ones rather than in place of them.

## What changes in the paper

* Table 2 (tuning split) gains "PDA (Bar-Shalom & Tse 1975)" and "JPDA
  (Fortmann et al. 1983)" rows at the m = 9 intervals of `H_pda_jpda_tune.md`.
* §3's disclaimer ("read nothing off them about PDA or JPDA proper") is replaced
  by the measured statement: the true filters beat their shaped proxies by
  +4.16 and +1.77 dB.
* §4 reports the held-out comparison in the honest framing of items 1–3 above.
* The protocol table gains the fourth read; abstract, §1 and the conclusion drop
  any claim of beating every association lever.

Ledger: `docs/30_results/NUMBERS.md` X47 (X46 is the tuning-split row).

## Cost (2026-09-09)

The held-out read above settles accuracy: soft − true JPDA is a point-estimate
tie whose equality is not established (−0.13 dB, Bonferroni [−0.74, +0.44]), so
what the soft weight offers over JPDA is **cost and simplicity**. That claim was
asserted and never measured. This section measures it.

**Tuning split only, timing only.** No SI-SDR, no separator, no angular score,
no held-out file touched. The peaks are the same narrowband-MUSIC streams every
Table 2 arm consumes, drawn by the same loop as `tools/nov_pdajpda_tune.py`
(n = 160 windows, seed 0, session mixing, k ∈ {2, 3}, 99 control frames per
window), computed once and cached to `runs/time_peaks.npz`. Each linker is then
timed on that one set of peaks, 3 repeats, single thread
(`OMP/MKL/OPENBLAS_NUM_THREADS=1`), `time.perf_counter` around the linker call
alone. Per window we take the median over repeats, then report the median and
IQR over the 160 windows. Tool: `tools/time_association.py`; output:
`runs/time_association.json`. Parameters are the frozen ones of the
pre-registration.

### Association step alone (median over 160 windows [IQR])

| arm | ms / window | µs / frame | k = 2 | k = 3 |
|---|---|---|---|---|
| hard \ang{20} gate | 2.39 [2.30, 4.25] | 24.1 [23.3, 42.9] | 2.32 | 4.26 |
| soft Cauchy (c = 20) | **3.50** [3.42, 5.91] | 35.3 [34.6, 59.7] | 3.42 | 5.95 |
| true PDA | 6.66 [6.52, 10.26] | 67.3 [65.8, 103.6] | 6.52 | 10.29 |
| true JPDA | **7.35** [7.16, 11.58] | 74.3 [72.3, 117.0] | 7.18 | 11.66 |

Soft against true JPDA: **2.1×** cheaper at the median (2.10× at k = 2, 1.96× at
k = 3); against true PDA 1.9×. Soft costs 1.5× the hard gate, which is the price
of the weighted update the paper's headline buys its +1.14 dB with.

### Joint events enumerated by JPDA

Counted by replaying the same validation gate frame by frame
(`tools/time_association.py::jpda_event_counts`, the recursion of
`spatial/tracking.py::_pda_joint_marginals`); an event is a feasible assignment
of each track to at most one validated peak, the all-unassigned event included.

| | mean / frame | max / frame |
|---|---|---|
| all windows | 7.76 | 34 |
| k = 2 | 4.46 | 7 |
| k = 3 | 12.10 | 34 |

The count grows combinatorially in k, so the 2.1× measured here is a floor for
this corpus, not a general ratio: at k = 2 and k = 3 with a tight gate the
enumeration is still small. The honest statement is that the gap is real but
modest in absolute terms — every arm runs a 6.2 s window in under 12 ms — and
that it widens with the number of sources.

### Machinery, the part that does not depend on the timer

| arm | state carried between frames | tuned parameters | executable lines |
|---|---|---|---|
| hard \ang{20} | k track positions (2k floats) | 1 (gate) | 20 |
| soft Cauchy | k track positions (2k floats) | 1 (c, inherited) | 40 |
| true PDA | k Kalman means (4) + covariances (4×4) | 5 (q, r, P_G, λ, p_D) | 116 |
| true JPDA | the same + the joint-event table | 5 | 116 |

Lines are non-blank, non-comment statements of the function bodies in
`spatial/tracking.py` (`link_frames_gated`; the Cauchy path of `_link_soft`;
`link_frames_pda` plus `_pda_joint_marginals`, `_pda_matrices`, `_pda_gate_g2`,
`_wrap180`), counted by `ast`. Both true filters need five parameters tuned on
the tuning split (X46); the soft arm tunes none beyond the c it inherits from
the gate it replaces.

Ledger: `docs/30_results/NUMBERS.md` X48.

## Sensitivity (2026-09-09)

X48 measured what the soft weight costs. This section measures what it costs
**to get the parameters wrong**, which is the other half of the same claim: the
paper says the soft arm carries one scale c where JPDA carries five knobs
(q, r, P_G, λ, p_D), and until now nothing said whether those five knobs
matter. **Tuning split only** (n = 160, seed 0, the draws of
`tools/nov_pdajpda_tune.py`); the held-out files were not touched and no
parameter was re-selected. Everything is paired window by window against the
hard \ang{20} gate by `(ids, offset)`, 10^4 percentile bootstrap at seed 0.
Tool: `tools/sens_pda_vs_soft.py`; ledger row X49.

Two metrics, because only one of them is affordable over a whole grid.

### Angle — the full grid, re-aggregation

The tuning JSONs already store the per-window median Hungarian angular error at
every grid point, so the whole PDA/JPDA grid is free. The soft arm's c sweep was
scored on the same 160 windows by the same replay (`--sweep-soft`, one
narrowband-MUSIC pass, no separator, no head), which is why its c = 20 value
lands on the −3.05\deg of X26 measured from a full separator run.

Paired angular gain over the hard gate, deg, negative = better:

| arm | at the frozen setting | across the grid | within 0.25\deg of best |
|---|---|---|---|
| true JPDA | **−3.27** [−4.61, −2.06] | **−3.27 … +34.30** (range 37.6), 57 points | 26/57 |
| true PDA | −0.04 [−1.12, +1.09] | −0.04 … +27.92 (range 28.0), 57 points | 6/57 |
| soft, c ∈ {10 … 160} | **−3.05** [−4.37, −1.85] | **−3.05 … −1.70** (range **1.35**), 5 points | 4/5 |
| soft, c ∈ {5 … 160} | the same | −3.05 … +3.01 (range 6.06), 6 points | 4/6 |

The 57 points are stage A (q × r at the association centre, 28 points including
the low-q extension) and stage B (P_G × λ × p_D at the stage-A winner, 30
points including the low-λ extension). c = 5 is a new point added here to push
the soft sweep below X26's floor of 10; it is the only c at which the soft arm
is **worse** than the gate.

Two things are true at once and both are reported. The **range** is where the
arms differ: 37.6\deg for JPDA against 1.35\deg for the soft scale over its
deployed sweep, a factor of 28. The **fraction near the best** is where they do
not: 26 of 57 JPDA settings (46 %) are within 0.25\deg of the best, against 4 of
5 for c. JPDA has a broad good region *and* a cliff; the soft weight has no
cliff on this grid. The cliff is the clutter density: every JPDA point at
λ = 10^-2 with p_D ≤ 0.95 falls to +21 … +34\deg, while every point at
λ ≤ 10^-3 sits between −3.27 and −3.04.

### SI-SDR — the association sub-grid, one full separator run per point

SI-SDR costs a full separator run per grid point, so it cannot be swept over 57
points. What was run instead is one **complete** sub-grid, declared before the
runs and not chosen after looking: true JPDA over P_G × λ × p_D at the frozen
dynamics (q = 1, r = \ang{10}), 18 points, all of them run, of which the frozen
setting is the already-existing `runs/b4_val_truejpda.json`. Driver
`runs/sens/run_jpda_grid.sh`, outputs `runs/sens/val_jpda_*.json`, tuning split
throughout. The (q, r) axes are reported in angle only.

Paired SI-SDR gain over the hard \ang{20} gate, dB:

| arm | at the frozen setting | across the grid | within 0.25 dB of best |
|---|---|---|---|
| true JPDA, P_G × λ × p_D | **+0.56** [+0.23, +0.91] | **−11.41 … +0.58** (range **12.0**), 18 points | 14/18 |
| soft, c ∈ {10 … 160} | +0.55 [+0.21, +0.88] | **+0.31 … +0.62** (range **0.31**), 5 points | 4/5 |

The soft row reproduces X26 from the stored rows. The four points that fall off
the cliff are the λ = 10^-2 settings with p_D ≤ 0.95: **−11.41, −11.38, −9.56,
−9.11 dB**, i.e. the classical arm ends up **worse than the gate it replaces by
more than 9 dB**, and they are exactly the points the angular grid already
flagged at +21 … +34\deg. Every other point of the sub-grid, λ ≤ 10^-3 or
p_D = 0.99, sits between +0.37 and +0.58 dB. So the
knob that matters is the clutter density, and it matters by an order of
magnitude more than anything the soft scale can do to itself.

### Honest reading

* The **spans are not comparable in size**: 12.0 dB against 0.31 dB, 37.6\deg
  against 1.35\deg. On this corpus a mis-set JPDA can destroy the association
  gain and a mis-set c cannot. That is a real, measured version of the "one
  scale against five parameters" sentence, which until now was only an
  argument about counting knobs.
* It is **not** the case that JPDA is generically fragile. Fourteen of eighteen
  settings are within 0.25 dB of the best, and 26 of 57 angular grid points are
  within 0.25\deg. The failure is concentrated in one parameter, λ, at one
  value, and a practitioner who sets λ sensibly never sees it.
* Both statements go in the paper together, or neither does. The cliff is worth
  one sentence; "JPDA is hard to tune" would be an overclaim.
* ⚠ Tuning split only. Nothing here was read on the held-out split, no
  parameter was re-selected, and this section changes no held-out number.

Ledger: `docs/30_results/NUMBERS.md` X49.
