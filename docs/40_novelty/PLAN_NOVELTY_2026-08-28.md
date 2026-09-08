# Novelty leg — 2026-08-28 (val ONLY; no test read without a new pre-registration)

Goal: raise methodological novelty of the ICASSP2027 de-rendering paper
(reviewer: novelty 3/5, "measurement only"). Five directions, all measured on the
tuning split (val, n=160, seed 0, session mixing, authored levels, nbmusic front end),
paired against hard20 (`runs/b4_val_nbmusic_dis.json`) and shipped soft
(`runs/b4_val_soft_all.json`). Blind-k comparisons pair against
`runs/b4_val_bk2_gated.json` / `b4_val_bk2_system.json` (X28 setting).

Common run template (pin threads, 2x 2080Ti):
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 -u tools/b4_real_eval.py \
    --joint runs/joint_real_ft/last.pt --mixing session --levels authored \
    --classic-spec nbmusic --n 160 --side val --device cuda:N \
    --classic-tracker <NEW> --out runs/b4_val_nov_<name>.json > runs/nov_<name>.out 2>&1
Report: paired mean + 10^4 percentile bootstrap CI (seed 0), median, sign wins,
paired angular error — same as tools/assoc_jpda_report.py.

| id | direction | tracker name | owner | status | result |
|---|---|---|---|---|---|
| N1 | soft existence counter -> shipped linker on k̂ (two-stage blind-k) | `--blind-k-mode softbd` (+`softbd` tracker for k̂) | agent-N1 | **DONE (positive, promotable)** | iter4: k̂ 95.6% (CV 94.4%; d13 59%). bk3_soft vs d13-blind system **+2.62 [+1.98,+3.28]**, vs d13-blind hard +2.81; vs known-k soft **+0.01 [−0.06,+0.11]** (blind-k penalty 2.26 dB eliminated; identical on 153 correctly-counted windows); **soft−hard under blind k +0.52 [+0.19,+0.86]**, 121/39. Pre-reg draft in N1_softbd.md. Tracking WITH birth/death (iter1-3) loses 1.7 dB → counter only |
| N2 | closed-loop EM: separator stems re-weight association, iterate | `--closed-loop ITERS` | agent-N4 | DONE (negative) | it1 vs soft +0.16 [−0.04,+0.37] FAIL; angle −0.47° real; target set (n=10) +1.9 dB but no truth-free gate finds it (recall ≤ chance, jitter anti-correlated); ctx-pooling run +0.225 [+0.018,+0.449] but dies under Bonferroni m=2 and is k=2-only. → 'what does not work' with mechanism |
| N3 | tiny learned association scorer (train split, trajectory-supervised) | `softlearn` | agent-N3 | **DONE (positive)** | 161 params; 3/3 seeds positive (+0.271/+0.329/+0.349 vs soft, all CIs>0; seed-avg +0.316 [+0.129,+0.518]); ablation: removing contention → 15% of gain, removing peak score → 27% (mechanism = contention + peak strength, not distance); null control 1e-6 dB. Stack with softglobal OVERLAPS (not additive: +0.14 [−0.03,+0.35] over softglobal, 26/160 windows differ) → claim narrowed to *causal/online* linker |
| N4 | adaptive robust scale c (per-track MAD) | `softadapt` | agent-N2 | done | **NEGATIVE** -0.15 [-0.35,+0.04] dB vs soft, 45.6% wins -> "what does not work" ([N4_N5_scale_global.md](N4_N5_scale_global.md)) |
| N5 | offline global trajectory fit (smoothness prior, IRLS) | `softglobal` | agent-N2 | DONE (positive) | lam curve bracketed: plateau lam=8–16 **+0.39 [+0.23,+0.56]** vs soft (Bonf m=8 [+0.17,+0.63]), +0.25 over softfb, angle 4.78→4.10°; gain flat across speed terciles; robust-vs-quadratic null at optimum → must be called an OFFLINE QUADRATIC SMOOTHNESS PRIOR (one knob chosen on val, plateau) |

Decision rule (written before results): a direction is promotable to a
pre-registration draft only if its paired-mean CI lower bound vs the relevant
baseline is > 0 on val AND sign wins > 50%. N1 baseline = hard blind
(`bk2_gated`) and system blind (`bk2_system`); N2-N5 baseline = shipped soft.
Anything else goes to "What does not work".

## Synthesis: see SYNTHESIS_2026-08-28.md

Forbidden: reading the test split; editing NUMBERS.md X-rows; changing the
shipped `soft`/`gate` linkers' behaviour (additive code only).
