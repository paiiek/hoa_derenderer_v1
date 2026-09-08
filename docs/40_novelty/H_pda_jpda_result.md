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
