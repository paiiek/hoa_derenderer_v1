# D — array non-ideality stress test (val ONLY; test split closed)

Answers the venue review's B1 attack (`paper/REVIEW_2026-08-28c_venue.md`):

> a rendered fifth-order field has no array imperfection, sensor noise, diffuse
> component or encoding error — conditions that flatter MUSIC, so the
> learned-vs-classical negative and the soft-vs-hard gain may be artefacts of a
> clean field.

## Reading rule — PRE-STATED, before any run finished

> **The soft-vs-hard claim survives if the paired `soft − hard` bootstrap CI
> lower bound is > 0 under condition (d), the combined "realistic EM32-like"
> condition.** The per-degradation rows are reported whatever they say; a
> failure is reported as a failure and located, not dropped.

Secondary, not gating: `classic − head` per condition tells us whether the
learned-vs-classical negative is a clean-field artefact. No threshold is
pre-declared for it — it is a margin, reported as measured.

## Design

`spatial/degrade.py` degrades the **observed HOA mixture** in
`tools/b4_real_eval.py`, immediately after the mixture is summed and before the
torch tensor is built — i.e. before any front end, learned or classical, and
identically for every arm in the run. The `dry` stem references and the
ground-truth trajectories are built from the clean parts and are never touched:
the model is of the measurement chain, not of the source. Seeding is
`[degrade_seed, window_index]`, so the realisation is reproducible and is the
same for the hard and soft runs of a condition (both draw the same windows —
the degradation uses its own generator and does not perturb the mixture draw;
verified: an n=6 run with no `--degrade` reproduces `runs/esc_val.out`
bit-exactly on all six windows).

Chain, in the order applied (physical order):

1. **diffuse** — spatially isotropic component at a stated diffuse-to-direct
   ratio (DDR, dB re. the omni channel). Under SN3D an isotropic field has
   per-channel power `P_l = P_W/(2l+1)`; the analytic generator uses exactly
   that, checked in `tests/test_degrade.py` against an explicit 512-plane-wave
   Fibonacci-lattice rendering.
2. **order truncation** — a cheaper array: channels above the stated order are
   zeroed (shape preserved). Re-applied after the noise stage, because a
   3rd-order array emits no sensor noise above 3rd order either.
3. **gain/phase mismatch** — per channel, drawn once per window: gain
   `N(0, σ_g dB)`, constant broadband phase rotation `N(0, σ_φ°)` applied in the
   frequency domain (DC and Nyquist bins kept real).
4. **sensor noise** — independent per channel, spatially white, at the stated
   SNR relative to the omni channel of the field *as it stands at the sensor*
   (after 1–3).

Arms: **hard20** = `--classic-tracker gate` (20° gate), **soft** =
`--classic-tracker soft`. Everything else at the shipped val setting: n=160,
seed 0, session mixing, authored levels, `--classic-spec nbmusic`, known k,
`runs/joint_real_ft/last.pt`. Clean references: `runs/b4_val_nbmusic_dis.json`
(hard, +7.15) and `runs/b4_val_soft_all.json` (soft, +7.69).

Conditions (10 × 2 arms = 20 runs), driver `scripts/d_array_stress.sh`,
report `tools/nov_degrade_report.py`:

| tag | `--degrade` | what it models |
|---|---|---|
| combined | `snr=20,gain=1,phase=10,order=3,ddr=-10` | (d) realistic EM32-like |
| snr20 / snr30 / snr10 | `snr=20` / `30` / `10` | (a) sensor noise |
| mm1 / mm05 / mm2 | `gain=1,phase=10` / `0.5,5` / `2,20` | (b) encoding/array error |
| ord3 | `order=3` | (b) cheaper 16-channel array |
| ddr0 / ddrm10 | `ddr=0` / `-10` | (c) diffuse component |

<!-- RESULTS APPENDED BELOW AFTER THE RUNS -->

## RESULTS (val, n = 160 per arm, 20 runs, all 2026-08-30; `scripts/d_array_stress_all.sh`, 6 concurrent)

Provenance: a first launch on 2026-08-29 ~01:00 was killed by a session
disconnect at ~10/160 windows on two conditions, before any JSON was written;
every number below is from the complete 2026-08-30 re-run. Nothing was tuned;
the pre-stated rule was fixed before any run.

### Summary table (`python3 tools/nov_degrade_report.py --md`)

| condition | hard20 | soft | soft − hard [95% CI] | sign | angle Δ (deg) | classic − head (soft arm) |
|---|---|---|---|---|---|---|
| clean (rendered field, as in the paper) | +7.15 | +7.69 | **+0.55 [+0.21, +0.88]** | 122/38 | -3.05 | +7.70 [+6.83, +8.57] |
| (a) sensor noise, SNR 30 dB | +7.65 | +8.19 | **+0.54 [+0.23, +0.86]** | 123/37 | -2.68 | +7.72 [+6.89, +8.56] |
| (a) sensor noise, SNR 20 dB | +6.32 | +7.36 | **+1.04 [+0.61, +1.49]** | 120/40 | -4.86 | +7.10 [+6.30, +7.91] |
| (a) sensor noise, SNR 10 dB | +2.17 | +3.64 | **+1.47 [+0.94, +2.01]** | 106/54 | -8.79 | +5.70 [+4.95, +6.44] |
| (b) mismatch 0.5 dB / 5 deg | +6.97 | +7.64 | **+0.67 [+0.37, +1.00]** | 120/40 | -3.00 | +7.72 [+6.87, +8.56] |
| (b) mismatch 1 dB / 10 deg | +6.56 | +7.24 | **+0.69 [+0.34, +1.05]** | 122/38 | -2.94 | +7.53 [+6.72, +8.35] |
| (b) mismatch 2 dB / 20 deg | +5.00 | +5.98 | **+0.98 [+0.61, +1.37]** | 118/42 | -4.34 | +7.36 [+6.55, +8.17] |
| (b) order truncation to 3rd (16 ch) | +4.38 | +5.09 | **+0.72 [+0.38, +1.09]** | 109/51 | -4.49 | +5.17 [+4.48, +5.85] |
| (c) diffuse, DDR -10 dB | +5.00 | +6.34 | **+1.34 [+0.86, +1.85]** | 108/52 | -6.29 | +6.90 [+6.14, +7.68] |
| (c) diffuse, DDR 0 dB | -1.88 | +0.39 | **+2.27 [+1.68, +2.90]** | 109/51 | -13.73 | +4.91 [+4.23, +5.58] |
| (d) EM32-like: SNR 20, 1 dB/10 deg, order 3, DDR -10 | +0.15 | +1.41 | **+1.27 [+0.84, +1.72]** | 104/56 | -10.03 | +3.12 [+2.56, +3.71] |

### Verdict under the pre-stated rule

**SURVIVES.** Combined EM32-like condition (d): soft − hard = **+1.27 dB
[+0.84, +1.72]**, CI lower bound > 0. Every one of the ten degradations also has
a CI lower bound > 0; the smallest is SNR 30 (+0.54 [+0.23, +0.86]), which is
the clean-field number (+0.55).

Two readings, both as measured and neither pre-registered as a hypothesis:

1. **The soft-over-hard gain grows with the degradation, monotonically within
   each family**: sensor noise +0.54 → +1.04 → +1.47 (SNR 30/20/10), mismatch
   +0.67 → +0.69 → +0.98 (0.5/1/2 dB), diffuse +1.34 → +2.27 (DDR −10/0). A
   noisier front end produces more peaks that are wrong-but-informative beyond
   the 20° gate, which is exactly the case the weight handles and the gate
   throws away. The clean rendered field is therefore the condition *least*
   favourable to our claim, not the most: the reviewer's attack runs the other
   way.
2. **The learned-vs-classical negative shrinks but does not flip.** `classic −
   head` (hard arm) goes from +7.15 dB clean to +1.85 dB [+1.14, +2.59] under
   (d); on the soft arm +7.70 → +3.12 [+2.56, +3.71]. So the 5.16 dB
   held-out negative *is* partly a clean-field artefact in magnitude — the
   margin narrows by ~5 dB under EM32-like conditions — but the sign is intact
   with a CI clear of zero on every condition. The paper says "MUSIC still leads
   the head, by less (+1.85 dB)" and nothing stronger.

Both arms lose absolute SI-SDR as expected (hard +7.15 → +0.15, soft +7.69 →
+1.41 under (d)); the paired difference is what the rule is about.

### Full per-condition output (`python3 tools/nov_degrade_report.py`)

```

=== clean  (clean (rendered field, as in the paper))  n=160
  hard20 mean  +7.15  angle med  4.93   head  -0.00
  soft   mean  +7.69  angle med  4.78   head  -0.00
  soft - hard: +0.55 [+0.21, +0.88] dB  median +0.03  wins/losses 122/38 (76.2%)  angle -3.05 [-4.37, -1.85] deg
  classic - head (hard arm): +7.15 [+6.21, +8.10] dB
  classic - head (soft arm): +7.70 [+6.83, +8.57] dB

=== snr30  ((a) sensor noise, SNR 30 dB)  n=160
  hard20 mean  +7.65  angle med  4.78   head  +0.47
  soft   mean  +8.19  angle med  4.68   head  +0.47
  soft - hard: +0.54 [+0.23, +0.86] dB  median +0.03  wins/losses 123/37 (76.9%)  angle -2.68 [-3.88, -1.60] deg
  classic - head (hard arm): +7.18 [+6.30, +8.09] dB
  classic - head (soft arm): +7.72 [+6.89, +8.56] dB

=== snr20  ((a) sensor noise, SNR 20 dB)  n=160
  hard20 mean  +6.32  angle med  4.96   head  +0.26
  soft   mean  +7.36  angle med  4.78   head  +0.26
  soft - hard: +1.04 [+0.61, +1.49] dB  median +0.02  wins/losses 120/40 (75.0%)  angle -4.86 [-6.53, -3.34] deg
  classic - head (hard arm): +6.07 [+5.18, +6.95] dB
  classic - head (soft arm): +7.10 [+6.30, +7.91] dB

=== snr10  ((a) sensor noise, SNR 10 dB)  n=160
  hard20 mean  +2.17  angle med  6.60   head  -2.06
  soft   mean  +3.64  angle med  5.37   head  -2.06
  soft - hard: +1.47 [+0.94, +2.01] dB  median +0.02  wins/losses 106/54 (66.2%)  angle -8.79 [-10.98, -6.68] deg
  classic - head (hard arm): +4.23 [+3.34, +5.15] dB
  classic - head (soft arm): +5.70 [+4.95, +6.44] dB

=== mm05  ((b) mismatch 0.5 dB / 5 deg)  n=160
  hard20 mean  +6.97  angle med  4.97   head  -0.08
  soft   mean  +7.64  angle med  4.76   head  -0.08
  soft - hard: +0.67 [+0.37, +1.00] dB  median +0.02  wins/losses 120/40 (75.0%)  angle -3.00 [-4.27, -1.84] deg
  classic - head (hard arm): +7.05 [+6.13, +7.98] dB
  classic - head (soft arm): +7.72 [+6.87, +8.56] dB

=== mm1  ((b) mismatch 1 dB / 10 deg)  n=160
  hard20 mean  +6.56  angle med  4.96   head  -0.29
  soft   mean  +7.24  angle med  4.76   head  -0.29
  soft - hard: +0.69 [+0.34, +1.05] dB  median +0.03  wins/losses 122/38 (76.2%)  angle -2.94 [-4.18, -1.79] deg
  classic - head (hard arm): +6.85 [+5.93, +7.75] dB
  classic - head (soft arm): +7.53 [+6.72, +8.35] dB

=== mm2  ((b) mismatch 2 dB / 20 deg)  n=160
  hard20 mean  +5.00  angle med  5.19   head  -1.37
  soft   mean  +5.98  angle med  4.95   head  -1.37
  soft - hard: +0.98 [+0.61, +1.37] dB  median +0.03  wins/losses 118/42 (73.8%)  angle -4.34 [-5.85, -2.96] deg
  classic - head (hard arm): +6.38 [+5.48, +7.26] dB
  classic - head (soft arm): +7.36 [+6.55, +8.17] dB

=== ord3  ((b) order truncation to 3rd (16 ch))  n=160
  hard20 mean  +4.38  angle med  4.28   head  -0.07
  soft   mean  +5.09  angle med  4.02   head  -0.07
  soft - hard: +0.72 [+0.38, +1.09] dB  median +0.01  wins/losses 109/51 (68.1%)  angle -4.49 [-6.02, -3.08] deg
  classic - head (hard arm): +4.45 [+3.72, +5.19] dB
  classic - head (soft arm): +5.17 [+4.48, +5.85] dB

=== ddrm10  ((c) diffuse, DDR -10 dB)  n=160
  hard20 mean  +5.00  angle med  4.99   head  -0.56
  soft   mean  +6.34  angle med  4.85   head  -0.56
  soft - hard: +1.34 [+0.86, +1.85] dB  median +0.01  wins/losses 108/52 (67.5%)  angle -6.29 [-8.35, -4.31] deg
  classic - head (hard arm): +5.56 [+4.66, +6.48] dB
  classic - head (soft arm): +6.90 [+6.14, +7.68] dB

=== ddr0  ((c) diffuse, DDR 0 dB)  n=160
  hard20 mean  -1.88  angle med 16.42   head  -4.52
  soft   mean  +0.39  angle med  6.12   head  -4.52
  soft - hard: +2.27 [+1.68, +2.90] dB  median +0.04  wins/losses 109/51 (68.1%)  angle -13.73 [-16.70, -10.92] deg
  classic - head (hard arm): +2.64 [+1.73, +3.52] dB
  classic - head (soft arm): +4.91 [+4.23, +5.58] dB

=== combined  ((d) EM32-like: SNR 20, 1 dB/10 deg, order 3, DDR -10)  n=160
  hard20 mean  +0.15  angle med 12.00   head  -1.71
  soft   mean  +1.41  angle med  5.60   head  -1.71
  soft - hard: +1.27 [+0.84, +1.72] dB  median +0.08  wins/losses 104/56 (65.0%)  angle -10.03 [-12.36, -7.83] deg
  classic - head (hard arm): +1.85 [+1.14, +2.59] dB
  classic - head (soft arm): +3.12 [+2.56, +3.71] dB

PRE-STATED RULE (combined condition): soft - hard CI lower bound +0.842 -> CLAIM SURVIVES
```
