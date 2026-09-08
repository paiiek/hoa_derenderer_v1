# NOTES_B — counter transfer + the val stack (analyst-B, 2026-08-28)

Val-only new measurement; test numbers below are re-aggregations of the already-read
third-read JSONs. Full working: `docs/40_novelty/B1_counter_transfer.md`.
Additive only, nothing committed, no `--side test` run.

## 1. The counter's val→test drop, in one paragraph the paper can use

The existence counter's errors are missed **quiet** sources. On both splits the
under-counted 3-source windows have a 4–5 dB larger loudest-to-quietest level range than
the correctly counted ones (test: median 26.1 dB vs 21.0 dB; val: 21.4 vs 17.7), and the
blind-k arm's whole −0.32 dB test deficit lives there: **exactly 0.00 dB on the 126
windows counted right, −1.85 dB [−3.75, +0.06] on the 25 under-counts** (−0.63 dB on the 9
over-counts). The test split contains nearly twice the share of high-dynamic-range windows
as the tuning split (49% vs 27% above a 20 dB range); direct standardisation on
(k, SIR≥20 dB) attributes ~3 of the 16.8 accuracy points to that composition shift, the
rest being a within-stratum loss. The mechanism behind that loss is one threshold: val
accuracy is a wide plateau in birth score and existence-keep (18 of 240 grid points within
2 points of the max, spanning the whole birth-score axis) but a **ridge one grid step wide
in the birth persistence length**, and the val optimum (25 frames) is the best choice on
val's low-dynamic-range majority (99.1% correct) and the worst choice on the plateau for
high-dynamic-range 3-source windows (78.6%, vs 96.4% at 12 frames) — precisely the
population test is full of.

Citable row: existence counter — val 95.6% [91.2, 97.9], 2-fold CV 94.4%, **test 78.8%
[71.8, 84.4]**; error mode under-count k=3→2 (25/160) plus 9 over-counts; missed source
26.1 dB below the loudest; cost −1.85 dB where wrong, 0.00 dB where right. d13 counter for
contrast: test 46.9% [39.3, 54.6], 75/160 under-counts.

## 2. The two positives compose (val only)

Two-stage blind k (existence counter → shipped soft linker) **stacked with** the offline
quadratic smoothness prior λ=16: `runs/b4_val_nov_bk3_softglobal16.json`
(`--blind-k-mode softbd --classic-tracker softglobal --global-lam 16`; the two flags
already compose in `tools/b4_real_eval.py` — the blind-k branch only sets `k_use`, the
tracker is applied downstream — so **no wiring change was needed**). k̂ is identical
window-for-window to the blind-k soft arm (95.6%, 153/160), as expected.

| arm | mean | median | median angle |
|---|---|---|---|
| bk3 + softglobal16 (blind k + smoother) | **+8.10** | +9.14 | 3.99° |
| softglobal16, known k | +8.09 | +9.14 | 4.10° |
| bk3_soft (blind k) | +7.71 | +8.29 | 4.71° |
| soft, known k | +7.69 | +8.29 | 4.78° |
| hard, known k | +7.15 | +8.28 | 4.93° |

Paired (10^4 bootstrap, seed 0, n=160):

| comparison | mean [95%] | median | sign wins | Δangle |
|---|---|---|---|---|
| stack − bk3_soft | **+0.39 [+0.23, +0.55]** | +0.18 | 124/36 (77.5%) | −0.65° |
| stack − soft (known k) | **+0.40 [+0.22, +0.59]** | +0.19 | 124/36 (77.5%) | −0.75° |
| stack − softglobal16 (known k) | +0.01 [−0.06, +0.08] | +0.00 | 5/2, 153 ties | −0.14° |
| stack − hard (known k) | +0.95 [+0.59, +1.31] | +0.24 | 127/33 (79.4%) | −3.80° |
| softglobal16 (known k) − soft | +0.39 [+0.23, +0.56] | +0.17 | 123/37 | −0.62° |

**Answer: yes, the two method moves compose.** On val the smoother's +0.39 is recovered in
full under blind k (+0.39 vs the blind-k soft arm; +0.40 vs known-k soft), the blind-k
penalty against the known-k smoother stays null (+0.01, 153/160 ties), and the gain is not
an artefact of the correctly counted windows — on the 7 miscounted ones the smoother is
still worth +0.35 [+0.17, +0.53]. **Val only; this stack has not been read on test and no
test read is proposed here.**
