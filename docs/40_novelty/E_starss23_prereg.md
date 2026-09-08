# E — STARSS23 real-recording sign check of the association result (PRE-REGISTRATION)

Written **before** any evaluation run. Committed intent; the result document
`E_starss23_result.md` reports against this and nothing else.

## Why

The paper's association headline (soft Cauchy weight vs hard 20-degree gate) is
measured on a *rendered* corpus. The standing reviewer attack is "rendered
corpus only". This is a second, independent sign check on **real Eigenmike
recordings** — STARSS23 — where the DOA labels are physically measured rather
than imposed by a renderer. STARSS23 ships no dry stems, so **only the angular
axis is testable here**; no SI-SDR, no separation claim. This experiment can
therefore *corroborate* the association result's sign, never its magnitude in dB.

The project's own test split is CLOSED and plays no part here. STARSS23 is a new
external condition, so it gets its own one-read discipline: dev-**train** is the
smoke/calibration split, dev-**test** is read exactly ONCE.

## Data

* STARSS23 dev set, FOA format (4 channel, first order, ACN/SN3D, 24 kHz),
  already present locally at `/home/seung/mmhoa/data/starss23`
  (`foa_dev/`, `metadata_dev/`). Not downloaded for this experiment.
* Splits as shipped: `dev-train-{sony,tau}` (calibration),
  `dev-test-{sony,tau}` (the single read).
* Metadata: per 100 ms frame, `frame,class,source,azimuth,elevation,distance`,
  azimuth in [-180,180), elevation in [-90,90].

### Window selection — from METADATA ONLY

4 s non-overlapping windows on the 100 ms frame grid (40 frames each). A window
is usable iff

1. the number of simultaneously active sources k is in {1,2} for >= 80 % of its
   40 frames (frames with k = 0 count against the share), and
2. the modal k among those frames itself holds for >= 80 % of the 40 frames —
   otherwise the window is a k-transition and "known k" is undefined for it.

k <= 2 because first order gives a 3-D noise subspace at most. The window's k is
that modal value.

Counts, computed from metadata alone by `tools/starss23_select.py` before any
audio was read:

| split | usable windows | k=1 | k=2 | clips |
|---|---|---|---|---|
| dev-train | 1468 | 1096 | 372 | 88 |
| dev-test  | **1363** | 1051 | 312 | 74 |

## Front end

* `spatial/doa.py::narrowband_music_peaks` with `order=1`, `k` from metadata
  (**known-k**, mirroring the paper's known-k headline), `k_sub = k`.
* **Resample 24 kHz -> 16 kHz** (the paper's `SR`). Chosen over rescaling the
  band edges: the bands are `n_fft=512` bin indices, so resampling reproduces
  the paper's band edges *in Hz* exactly, and keeps `WIN`/`HOP` = 80/40 ms
  identical. Everything else at the shipped defaults (`n_dir=642`,
  `cone_deg=30`).
* Identical peaks feed both arms. The two arms differ in the linker and in
  nothing else.

### Convention check (a check, NOT a tuning)

STARSS23/DCASE declares x front, y left, z up, azimuth counter-clockwise from
front — nominally identical to `spatial/conventions.py`. Before the dev-test
read this will be *verified* on dev-**train** single-source (k=1) windows: MUSIC
at order 1 must land within ~10 degrees of the label. If a sign flip or offset
is needed it is a coordinate-frame correction, applied to the labels, logged
verbatim in the result document, and applied identically to both arms — it
cannot favour either, since both consume the same peaks. Nothing else may be
adjusted on the basis of dev-train numbers; in particular **c stays 20 deg**.

## Arms

| arm | call |
|---|---|
| hard | `spatial/tracking.py::link_frames_gated(az, el, gate_deg=20.0)` |
| soft | `spatial/tracking.py::link_frames_soft(az, el, gate_deg=20.0)` |

No threshold is tuned. 20 deg is inherited from the paper.

## Metric

* Primary: **frame-wise Hungarian angular error** against the metadata DOA,
  `tools/b4_real_eval.py::frame_hungarian_deg` — the paper's `classic_deg`,
  same function. Labels are held at the 100 ms grid and sampled at the MUSIC
  frame centres (nearest frame, no interpolation).
* Secondary, for readers from the SELD community: share of frames localized
  within 20 degrees.

## Statistic

Paired per-window difference (soft − hard), 10^4 percentile bootstrap over
windows, seed 0, 95 % CI — the paper's `boot`. Plus a two-sided sign test on the
per-window win/loss counts.

## Hypothesis

**H_E:** soft − hard mean angular error < 0, with the bootstrap CI **upper bound
< 0**.

Expectation transferred from the paper: val −3.05 deg, test −7.23 deg. Neither
magnitude is predicted here — different corpus, different order (1 vs 5),
different SNR regime. Only the **sign** is under test.

## Outcomes, pre-committed

* **Pass** (mean < 0, CI upper < 0): one sentence in §6 — "on real Eigenmike
  recordings (STARSS23) the association gain reproduces in angle", with the
  number and CI. No change to any existing table or claim.
* **Fail** (CI straddles 0, or sign reverses): reported as a **failed sign
  check** in the result document and disclosed as such; the rendered-corpus
  result stands as measured but the external-validity sentence is not written.

## Run order (pre-committed)

1. smoke, 5 dev-train windows;
2. dev-train full (calibration / convention check only);
3. dev-test, **ONE** read.

## Deliverables

`tools/starss23_select.py` (written first, metadata only),
`tools/starss23_assoc.py`, `tools/starss23_report.py`,
`docs/40_novelty/E_starss23_result.md`. Additive only; `paper/main.tex` is not
touched, nothing is committed.
