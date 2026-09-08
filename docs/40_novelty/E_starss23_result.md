# E — STARSS23 real-recording sign check: RESULT

Executes `E_starss23_prereg.md`. Read that first; nothing here departs from it.
**Angular axis only** — STARSS23 ships no dry stems, so no SI-SDR and no
separation claim is made or implied.

## Setup actually run

* Data: STARSS23 dev, FOA (4 ch, order 1), local at `/home/seung/mmhoa/data/starss23`.
  Nothing downloaded.
* 4 s non-overlapping windows, k in {1,2} from metadata for >= 80 % of frames,
  modal k stable — **1468** usable dev-train windows, **1363** usable dev-test.
* 24 kHz -> 16 kHz resample; `narrowband_music_peaks(order=1, k=k_meta, k_sub=k)`
  at shipped defaults.
* Arms: `link_frames_gated(gate_deg=20)` vs `link_frames_soft(gate_deg=20)` on
  **identical peaks**. No threshold tuned.

## Convention check (pre-registered, performed before the dev-test read)

On 60 dev-train k=1 windows (5448 labelled frames), raw MUSIC against the
metadata DOA under each candidate frame mapping:

| mapping | median angular error |
|---|---|
| **as-is (labels unmodified)** | **13.2 deg** |
| azimuth negated | 56.8 |
| elevation negated | 58.0 |
| az and el negated | 82.2 |
| az + 90 | 83.1 |
| az - 90 | 74.7 |
| az + 180 | 122.0 |

The shipped `spatial/conventions.py` frame is correct for STARSS23 as-is;
**no correction was applied**. The margin (13.2 vs >= 56.8 deg) leaves no
ambiguity. This is a check, not a tuning: no parameter was changed by it, and
both arms consume the same peaks regardless.

## Results

Per-window median Hungarian angular error, degrees; paired difference
soft - hard with a 10^4 percentile bootstrap CI (seed 0) and a two-sided sign
test. `loc@20` is the mean per-window share of frames matched within 20 deg.

### dev-train (calibration split, n = 1468)

| subset | n | hard mean (med) | soft mean (med) | soft - hard [95 % CI] | median | wins/losses | sign p | loc@20 hard -> soft |
|---|---|---|---|---|---|---|---|---|
| all | 1468 | 40.81 (24.48) | 26.95 (16.35) | **-13.86 [-15.22, -12.56]** | -2.27 | 1065/373 | 3e-77 | 0.417 -> 0.569 (+0.152) |
| k=1 | 1096 | 38.36 (19.18) | 22.11 (14.17) | -16.25 [-17.95, -14.64] | -2.08 | 814/253 | 3e-69 | 0.490 -> 0.654 (+0.164) |
| k=2 | 372 | 48.03 (47.28) | 41.21 (34.02) | -6.82 [-8.49, -5.20] | -3.36 | 251/120 | 9e-12 | 0.201 -> 0.318 (+0.117) |

### dev-test (the single read, n = 1363)

| subset | n | hard mean (med) | soft mean (med) | soft - hard [95 % CI] | median | wins/losses | sign p | loc@20 hard -> soft |
|---|---|---|---|---|---|---|---|---|
| all | 1363 | 47.01 (33.73) | 33.70 (20.16) | **-13.31 [-14.71, -12.00]** | -3.21 | 1025/320 | 3e-86 | 0.307 -> 0.452 (+0.145) |
| k=1 | 1051 | 44.92 (28.20) | 30.40 (16.66) | -14.53 [-16.17, -12.94] | -2.57 | 795/238 | 1e-70 | 0.372 -> 0.535 (+0.162) |
| k=2 | 312 | 54.03 (52.41) | 44.80 (40.90) | -9.23 [-11.17, -7.38] | -5.24 | 230/82 | 2e-17 | 0.088 -> 0.174 (+0.086) |

**Provenance of the single read.** A first dev-test invocation (2026-08-29
~01:00) was killed by a session disconnect at window ~1000/1363 before writing
any output file; no number from it was read or recorded. The read above
(2026-08-30 11:33, `runs/e_starss23_test.json`) is the one and only completed
dev-test evaluation. The pipeline is deterministic (fixed windows from metadata,
no random draw in MUSIC or in either linker; bootstrap seed 0), so a partial
earlier run could not have informed anything.

## Verdict under H_E

**PASS.** Mean soft - hard < 0 and the bootstrap CI upper bound (-12.00 deg)
is < 0, on the single dev-test read. The sign transfers from the rendered
fifth-order corpus (val -3.05, test -7.23 deg) to real first-order Eigenmike
recordings with measured DOA labels; the magnitude is larger here, as expected
for a noisier, lower-order front end where more peaks fall outside a 20-degree
gate while still carrying information. The k=2 subset passes on its own
(-9.23 [-11.17, -7.38]). Nothing was tuned: c = 20 deg inherited, frame
convention verified as-is on dev-train, identical peaks to both arms.

What this does and does not say: it corroborates the *association* result's
sign under real array imperfection, sensor noise, reverberation and a diffuse
component. It says nothing about separation dB (no stems), nothing about the
existence counter (k is known from metadata), and nothing about order 5.

## Paper-ready statement

> On real Eigenmike recordings (STARSS23 dev-test, first order, 1363 four-second
> windows with measured DOA labels, k in {1,2} known), the same soft weight at
> the same c = 20 deg lowers the frame-wise Hungarian angular error of the
> hard gate from 47.0 to 33.7 deg, paired -13.3 deg [-14.7, -12.0], 1025 wins
> to 320 (sign test p ~ 1e-86); no stems ship with that corpus, so this is a
> sign check on the angle, not a separation number.

## Exact commands

```
python3 tools/starss23_select.py                                   # metadata-only counts
python3 tools/starss23_assoc.py --split train --limit 5 --out runs/e_smoke.json
python3 tools/starss23_assoc.py --split train --out runs/e_starss23_train.json
python3 tools/starss23_assoc.py --split test  --out runs/e_starss23_test.json   # ONE read
python3 tools/starss23_report.py runs/e_starss23_train.json runs/e_starss23_test.json
```
