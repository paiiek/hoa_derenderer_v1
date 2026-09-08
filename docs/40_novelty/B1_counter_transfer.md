# B1 — why the existence counter fell from 95.6% (val) to 78.8% (test)

Re-aggregation of the already-read test JSONs plus val-only replay. **No `--side test`
run was made.** Sources: `runs/b4_test_nov_bk3_soft.json` (A1, the two-stage arm),
`runs/b4_test_nov_bk2_soft.json` (A3, the d13 counter), `runs/b4_val_nov_bk3_soft.json`,
`runs/b4_test_system.json` (soft, known k), the cached val front end
(`runs/nov_softbd_valcache.npz`) and the counter sweep `runs/nov_softbd_valsweep.json`.

The level statistic used throughout is the row's `sir_db` = 20 log10(RMS of the loudest
true source / RMS of the quietest true source). It is computed from the **true** sources,
so it is defined identically on correctly and incorrectly counted windows. (`per_source[*].rel_db`
is per *output*: on an under-counted window it has only k_use entries, so it cannot be
compared across error modes. An earlier reading of it here was wrong and is not used.)

## 1. What the errors are

| split / counter | k̂ accuracy [Wilson 95%] | confusion (true k → k̂) |
|---|---|---|
| val, existence counter | **95.6%** [91.2, 97.9] | k=2: 91/0 correct/over; k=3: 62 right, **7 under** |
| test, existence counter | **78.8%** [71.8, 84.4] | k=2: 68 right, **9 over**; k=3: 58 right, **25 under** |
| test, d13 counter | 46.9% [39.3, 54.6] | k=2: 67 right, 10 over; k=3: 8 right, **75 under** |

The dominant test error is the same one the whole leg is about — an under-count of a
3-source window — but it is 25/83 (30%) instead of val's 7/69 (10%). The 9 over-counts
are a minority mode absent from val entirely.

## 2. The errors are level-driven, and the two splits differ in level

Median `sir_db` of the k=3 windows:

| group | val | test |
|---|---|---|
| all k=3 windows | 18.8 dB | **22.2 dB** |
| counted right | 17.7 dB | 21.0 dB |
| **under-counted** | **21.4 dB** | **26.1 dB** |
| test k=2 over-counted | — | 20.1 dB (vs 14.1 dB for k=2 counted right) |

So in both splits the missed source is the *quiet* one: the under-counted k=3 windows sit
about 4–5 dB higher in dynamic range than the correctly counted ones, on both splits and
for both counters (d13's 75 under-counts: 22.8 dB vs 19.8 dB for its 8 correct ones).
Within test alone the separation is real but weak — AUC(sir_db, under-count | k=3) = 0.574,
the best single threshold (sir_db > 33 dB → predict under-count) reaching 69% — so
`sir_db` is a *risk factor*, not a decision rule: a one-line logistic gives
p(under) = σ(−1.53 + 0.030 · sir_db), i.e. +3 percentage points of under-count risk per
10 dB, crossing 50% only far outside the data. The level explains *which windows* fail,
not each individual failure.

The two splits differ substantially in that risk factor: **49% of test windows have
sir_db ≥ 20 dB against 27% of val windows**, and the k=3 share is 51.9% (test) vs 43.1% (val).

## 3. How much of the 16.8-point drop is the shift, and how much is generalisation

Stratifying on (k, sir_db ≥ 20 dB) — four cells, none smaller than n=15:

| cell | val n / acc | test n / acc |
|---|---|---|
| k=2, sir < 20 | 76 / 100.0% | 49 / 91.8% |
| k=2, sir ≥ 20 | 15 / 100.0% | 28 / 82.1% |
| k=3, sir < 20 | 41 / 97.6% | 32 / 75.0% |
| k=3, sir ≥ 20 | **28 / 78.6%** | **51 / 66.7%** [53.0, 78.0] |

Direct standardisation:

* val's cell rates applied to test's cell sizes → **92.7%** (so the composition shift alone
  costs 2.9 of the 16.8 points);
* test's cell rates applied to val's cell sizes → 82.2% (the residual, 13.4 points, is a
  genuine drop *within* every cell).

A finer 6-bin SIR stratification puts the composition share as high as 11 points, but its
cells contain 1–2 windows in places and it should be read as a loose upper bound.

**Conclusion: the shift is real and in the expected direction, but it is the minority of
the drop.** The honest statement is that the counter is worse on test in every level
stratum, and that test additionally contains nearly twice the share of the windows it is
worst at.

## 4. The threshold is on a ridge, not a peak — and the sharp axis is the one that matters

Replay of the cached val front end over the 240-point grid of
`tools/nov_softbd_valsweep.py` (objective = k̂ accuracy; no SI-SDR is consulted). Max
95.6% at (birth_score 2.6, birth_frames 25, e_keep 0.5, birth_flat 1.0).

k̂ accuracy (%), e_keep 0.5, birth_flat 1.0:

| birth_score \ birth_frames | 12 | 18 | **25** | 35 |
|---|---|---|---|---|
| 1.3 | 68.1 | 80.0 | 93.8 | 91.9 |
| 1.6 | 70.0 | 84.4 | 95.0 | 91.9 |
| 2.0 | 82.5 | 88.1 | 93.8 | 91.2 |
| **2.6** | 88.1 | 93.8 | **95.6** | 90.6 |
| 3.4 | 89.4 | 94.4 | 95.0 | 88.8 |
| 4.5 | 90.6 | 95.0 | 94.4 | 87.5 |

18 of the 240 grid points are within 2 accuracy points of the maximum. They span the
**whole** birth_score axis (1.3–4.5) and both e_keep values (0.50, 0.60), but only
birth_frames ∈ {18, 25} and only birth_flat = 1.0 (the band-shape veto off — consistent
with N1 iteration 2's recorded negative). So: a wide plateau in the score and keep
thresholds, a **narrow ridge one grid step wide in the persistence length**, which is the
knob the calibration is actually betting on.

And the ridge trades exactly the population that test is full of. Same replay, split by
val SIR:

| point | overall | sir < 20 | sir ≥ 20 | k=3 & sir ≥ 20 |
|---|---|---|---|---|
| bs 2.6, bf 12 | 88.1% | 86.3% | 93.0% | **96.4%** |
| bs 2.6, bf 18 | 93.8% | 94.0% | 93.0% | 89.3% |
| **bs 2.6, bf 25 (chosen)** | **95.6%** | **99.1%** | 86.0% | **78.6%** |
| bs 2.6, bf 35 | 90.6% | 94.0% | 81.4% | 71.4% |
| bs 4.5, bf 18 | 95.0% | 96.6% | 90.7% | 85.7% |

The chosen point is the val argmax **because 73% of val windows are low-SIR, where it is
99.1% correct**; on the high-SIR k=3 windows it is already the worst of the plateau
(78.6%, against 96.4% for a shorter persistence requirement). Test is 49% high-SIR. The
val optimum was therefore selected on the wrong marginal — an honest, mechanical account
of the transfer loss that needs no test-set tuning to state, and that a val-only reader
could have written before the test read.

A synthetic-scene replication was not run: the synthetic split's level distribution is
itself unmatched to either real split (its over/under-count rates already differ by an
order of magnitude, N1 iter 2), so it cannot arbitrate this question.

## 5. What the miscount costs (test, paired against soft with known k)

| subset | n | paired mean SI-SDR [95%] | median | median sir_db | Δangle |
|---|---|---|---|---|---|
| all | 160 | −0.32 [−0.68, +0.03] | +0.00 | 19.9 dB | −1.35° |
| counted right | 126 | **+0.00 [+0.00, +0.00]** | +0.00 | 18.9 dB | +0.00° |
| under-counted (k=3→2) | 25 | **−1.85 [−3.75, +0.06]** | −1.73 | 26.1 dB | −8.70° |
| over-counted (k=2→3) | 9 | −0.63 [−3.32, +2.15] | +0.00 | 20.1 dB | +0.11° |

Two-stage blind k is **exactly free** on the windows it counts right (0.00 dB by
construction: stage 2 is the shipped pipeline given the same k). The whole −0.32 dB lives
in the 34 miscounted windows, and 25 of those are the under-counts of a source that is on
average 26 dB below the loudest one in the window.

## 6. Table the paper can cite

| counter | val k̂ acc | 2-fold CV (val) | test k̂ acc | dominant error | median level of the missed source | cost where wrong |
|---|---|---|---|---|---|---|
| existence (soft birth/death) | 95.6% [91.2, 97.9] | 94.4% | **78.8%** [71.8, 84.4] | under-count k=3→2 (25/160); over-count 9/160 | −26.1 dB re. loudest | −1.85 dB on 25 windows; 0.00 on the 126 counted right |
| d13 feature counter | (59.4% at the transferred threshold) | — | 46.9% [39.3, 54.6] | under-count k=3→2 (75/160) | −22.8 dB re. loudest | — |

## 7. Three sentences for a reviewer

The counter's errors are almost all missed *quiet* sources: on both splits the
under-counted 3-source windows have a 4–5 dB larger loudest-to-quietest level range than
the correctly counted ones (test: 26.1 dB vs 21.0 dB median), and the cost of the whole
blind-k arm is confined to those windows (−1.85 dB on the 25 under-counts, exactly 0.00 dB
on the 126 counted right). The test split contains nearly twice the share of such
high-dynamic-range windows as the tuning split (49% vs 27% above a 20 dB range), which
accounts for about 3 of the 16.8 accuracy points directly; the remaining drop is a genuine
within-stratum loss, driven by the one threshold the val objective is sharply peaked in —
the birth persistence length, whose val optimum (25 frames) is the best choice on the
low-dynamic-range majority of val (99.1%) and the worst choice of the plateau on the
high-dynamic-range windows (78.6% vs 96.4% at 12 frames). We report the counter as a
method contribution with its accuracy stated on the test split, not the tuning split, and
we do not re-tune it.
