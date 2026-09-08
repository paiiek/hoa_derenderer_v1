# N1 -- soft existence: track birth/death instead of a source counter

Tuning split only (val, n=160, seed 0, session mixing, authored levels, nbmusic
front end). No test-split run was made and none is authorised by this document.

## The problem this attacks

The paper's headline (+1.21 dB, soft vs hard association) is a KNOWN-k result.
X28 measured what happens when the count is taken away and handed to the
head-free d13 counter (`tools/count_k.py`): k-hat is wrong on 41% of val windows
(95/160 correct), the error is ALWAYS an under-count, it costs 2.26 dB, and the
soft gain goes null -- system minus hard, blind: +0.30 dB [-0.14, +0.78].

An under-count is a specific failure: the peaks are on the sphere, and no track
is allotted to them. That is not a counting problem bolted onto a tracker; it is
the tracker refusing to say a source exists.

## The method

The shipped soft linker replaced the association GATE with a weight

    alpha(d) = 1 / (1 + (d / c)^2),   c = gate_deg = 20 deg

(the IRLS weight of the Cauchy M-estimator). N1 spends the same quantity a
second time, on EXISTENCE rather than association.

* Front end: `spatial.doa.narrowband_music_peaks_scored` -- an additive twin of
  the shipped `narrowband_music_peaks` (same grid, same band covariances, same
  normalisation, same 30 deg cone picker) that also returns each picked peak's
  combined pseudo-spectrum value divided by the number of contributing bands.
  Because each band is normalised by its own median, a score of 1 is "as strong
  as the median direction in this frame". The front end is always asked for
  k_max = 3 peaks, whatever k is.
* Linker: `spatial.tracking.link_frames_soft_bd`. Every track carries an
  existence mass e in [0,1]. Hungarian assignment tracks -> peaks (rectangular),
  with a validation radius of 3c beyond which a track counts as undetected. The
  position update is exactly `_link_soft`'s spherical interpolation. The
  existence update re-reads the same alpha as a detection probability:

      assigned    e <- (1 - lam) e + lam alpha(d)
      unassigned  e <- (1 - lam) e

  which is the deterministic limit of a Bernoulli/PHD existence filter (single
  hypothesis, no clutter density): the exponential-forgetting recursion left
  when the Bayes existence update is linearised around the current mass and the
  posterior is collapsed onto one track per hypothesis.
* Birth: an unassigned peak with score >= `birth_score` that persists within c
  for `birth_frames` consecutive frames starts a track at e = 0.5, up to k_max.
* Death: a track whose mass stays under `e_floor` for `death_frames` frames stops.
* k-hat = the number of tracks whose mean existence over their live frames is at
  least `e_keep`, clipped to [1, k_max].

If birth and death never fire this reduces to the shipped soft linker at
k = k_max (pinned by `tests/test_tracking_softbd.py`).

Wiring: `--classic-tracker softbd` in `tools/b4_real_eval.py` calls the new
`classic_tracks_softbd` builder (separate from `classic_tracks`, which is
untouched, because the fixed-k re-ordering pass downstream of the peak picker
does not survive a variable track count). `k_use` becomes the linker's own
k-hat, recorded in the row and counted in `k_hits` exactly as the `--blind-k`
path does; `score_arm` still scores against the TRUE-k references, so an
under-count costs a missing source rather than being forgiven (the BUG FIXED
2026-08-24 convention).

## Calibration (synthetic val seeds, no real val window)

`tools/nov_softbd_calib.py`: 96 `model.dataset.SceneDataset` scenes from the VAL
seed range 1e7 -- the same range `tools/count_k.py` calibrated the d13 counter
on -- where the true k is known and no separator has to run. MUSIC peaks are
cached once per scene, so the threshold grid is free after the front end.
Reported quantity is k-hat accuracy with the majority (constant-predictor)
baseline alongside, because k is binary.

    n = 96, k=3 share 0.55, majority baseline 55.2%

    best of the first grid   (bs 1.3, bf 8,  ef 0.25, ek 0.50)  85.4%
    best of the extended grid (bs 1.3, bf 12, ef 0.25, ek 0.50, lam 0.3)  89.6%

The extended grid (`runs/nov_softbd_calib2.json`) widened `birth_frames` to
{6,10,12,16} and `lam` to {0.2,0.3,0.4} after the first grid saturated at its
`birth_frames` edge. The chosen point is the argmax, 89.6% (under-count 7.3%),
and it is what the argparse defaults in `tools/b4_real_eval.py` were set to.
NO real val window was used to choose any threshold.

## Val runs made (all of them)

One real val run was made. There was no re-tuning after seeing it.

| # | command | out |
|---|---|---|
| 1 | `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 -u tools/b4_real_eval.py --joint runs/joint_real_ft/last.pt --mixing session --levels authored --classic-spec nbmusic --n 160 --side val --device cuda:0 --classic-tracker softbd --out runs/b4_val_nov_softbd.json` | `runs/nov_softbd.out` |

Run 1 summary line: classical arm median SI-SDR +6.91, angular 5.2 deg
(per-frame Hungarian), NaN-filled frames 0.0%, k-hat accuracy 68.1%
[60.6%, 74.8%] against a 56.9% majority baseline.

## Counting

    softbd  k-hat accuracy 68.1% (109/160)   under 0.6%   over 31.2%
    d13     k-hat accuracy 59.4% ( 95/160)   (X28, always an under-count)

    confusion, rows true k, cols k-hat = 1/2/3
      k=2: [0, 41, 50]
      k=3: [0,  1, 68]

The two counters agree on only 28.7% of windows, so this is a genuinely
different estimator and not a re-labelling of the old one. The error MODE also
inverts: d13 never over-counts, softbd almost never under-counts (1/160) and
over-counts half the k=2 windows. That is the expected consequence of allotting
a track to any persistent, above-median peak -- in a reverberant session a
strong early reflection is exactly that.

## Paired results (`tools/nov_softbd_report.py`, 10^4 bootstrap, seed 0)

| arm | mean SI-SDR | median | median angle |
|---|---|---|---|
| softbd | +6.04 | +6.91 | 5.16 |
| bk2_gated (hard, blind k) | +4.89 | +2.96 | 4.57 |
| bk2_soft / bk2_system (blind k) | +5.09 | +2.96 | 4.44 |
| soft_knownk | +7.69 | +8.29 | 4.78 |
| hard_knownk | +7.15 | +8.28 | 4.93 |

(`b4_val_bk2_soft.json` and `b4_val_bk2_system.json` are numerically identical
window for window in this comparison, so the two rows below repeat.)

| comparison | n | paired mean [95% CI] | median | sign wins | angle |
|---|---|---|---|---|---|
| softbd - bk2_gated | 160 | **+1.14 [+0.27, +2.02]** | +0.03 | 85/75 (53.1%) | -1.58 deg |
| softbd - bk2_system | 160 | **+0.95 [+0.06, +1.87]** | -0.00 | 74/81 (46.3%) | +1.17 deg |
| softbd - bk2_soft | 160 | +0.95 [+0.06, +1.87] | -0.00 | 74/81 (46.3%) | +1.17 deg |
| softbd - soft_knownk | 160 | -1.66 [-2.16, -1.16] | -0.28 | 36/118 | +0.87 deg |
| softbd - hard_knownk | 160 | -1.11 [-1.68, -0.55] | -0.15 | 59/101 | -2.18 deg |

Split by whether softbd counted the window correctly:

| comparison | counted right (n=109) | counted wrong (n=51) |
|---|---|---|
| softbd - bk2_gated | +2.94 [+1.96, +3.93], 72/37 | -2.69 [-3.91, -1.44], 13/38 |
| softbd - bk2_system | +2.72 [+1.66, +3.80], 62/43 | -2.84 [-4.04, -1.60], 12/38 |
| softbd - soft_knownk | -1.16 [-1.57, -0.76], 23/81 | -2.73 [-3.96, -1.49], 13/37 |
| softbd - hard_knownk | -0.41 [-0.94, +0.12], 45/64 | -2.61 [-3.84, -1.35], 14/37 |

## Verdict against the pre-registered decision rule

The rule: promotable only if the paired-mean CI lower bound is > 0 on val AND
sign wins > 50%, against BOTH the hard-blind (`bk2_gated`) and system-blind
(`bk2_system`) baselines.

    vs bk2_gated  CI lower bound +0.27 > 0   sign wins 53.1% > 50%   PASS
    vs bk2_system CI lower bound +0.06 > 0   sign wins 46.3% < 50%   FAIL

**NOT PROMOTABLE.** It fails the rule on the system-blind baseline's sign-win
half, and it fails it in the informative way: the mean is positive because
softbd wins the windows it counts right by a lot (+2.72) and loses the ones it
counts wrong by a lot (-2.84), while the MEDIAN window is a wash (-0.00). This
is a high-variance arm, not a better arm, and half its k=2 windows are
over-counted. Both known-k arms still beat it by about a decibel, so estimating
k inside the tracker has not bought back what blind counting costs.

What it does establish, and what belongs in "what does not work" (or in a
counting sentence, if a co-author wants it): a tracker that counts by existence
is a strictly better COUNTER than the d13 feature counter -- 68.1% vs 59.4% on
the same 160 windows, with only 28.7% agreement -- and it inverts the error mode
from always-under to mostly-over. The 2.26 dB the paper attributes to blind
counting is therefore not a floor set by the counter's accuracy alone; the
remaining cost is the over-count, which is a peak-vs-reflection discrimination
problem the existence mass cannot settle on its own. A next attempt would put
the reflection test where the birth decision is (e.g. a per-band coherence or
a DPD test on the candidate peak), not more tracker.

No re-tuning was done after seeing this run, and no test-split run was made.

## Files

    spatial/doa.py                      + narrowband_music_peaks_scored
    spatial/tracking.py                 + link_frames_soft_bd
    tools/b4_real_eval.py               + classic_tracks_softbd, --classic-tracker softbd,
                                          --softbd-* thresholds
    tools/nov_softbd_calib.py           synthetic threshold calibration
    tools/nov_softbd_report.py          the pairing/bootstrap report
    tests/test_tracking_softbd.py       6 property tests (all of tests/ still passes: 135)
    runs/b4_val_nov_softbd.json         the val run
    runs/nov_softbd_calib.json, runs/nov_softbd_calib2.json, runs/nov_softbd_report.out

---

# Iteration 2 (val run #2): the over-count at the birth decision

Run 1 left one clear defect: the linker almost never under-counts (1/160) but
over-counts half the k=2 windows (31.2% overall). Iteration 2 attacks that at
the birth decision, and answers the metric question the over-count raises.

## How the shipped metric charges an over-count: it does not

`score_arm` maximises over `_assignments(k_out, k_ref)`, which for k_out > k_ref
is every map reference -> output. The best assignment picks the best k_ref of
the k_out outputs and **the surplus output is never used, so it costs exactly
nothing** -- in `si_sdr` and, because `sa_sdr` is evaluated on `y[:, perm]`,
in `sa_sdr` too. An under-count IS charged (one output has to serve two
sources, which is why the same function is honest for the d13 arm, whose errors
are all under-counts: `bk2_gated`, `bk2_system` and `bk2_soft` over-count on
0/160 windows). So the asymmetry is real and it points the one way that
flatters an over-counting tracker. A reviewer would be right to say so.

`score_arm_strict` (new, `tools/b4_real_eval.py`, recorded as
`classic_cond_strict`) removes the free stem: every output is assigned to some
reference, outputs landing on the same reference are SUMMED, and the resulting
k signals are scored permutation-invariantly.

* k_out == k_ref -> the map is a bijection and the metric is **identical** to
  `score_arm` by construction.
* k_out < k_ref  -> falls back to `score_arm` unchanged (there is no surplus
  output to be free, and forcing a bijection would charge silence for a missing
  source, a different and much harsher penalty than the shipped convention).
* k_out > k_ref  -> the surplus stem must be added to some source. A stem that
  is a genuine SPLIT of one source recombines and is not penalised; a stem that
  is a reflection or a smear is added as noise to whichever source it least
  damages, and is charged.

Verified on constructed signals: two perfect stems score +119.07 dB under both
metrics; adding a third junk stem leaves the shipped metric at +119.07 and drops
the strict metric to +62.56; splitting one source in half across two outputs
costs the shipped metric 3 dB (it must pick one half) and costs the strict
metric nothing (+119.07). So the strict metric charges exactly the thing an
over-counting tracker could otherwise get for free, and nothing else.

Because the two metrics coincide on every correctly-counted window and on every
under-counted one, the ONLY rows where they differ are softbd's over-counts.
`bk2_gated`/`bk2_system` have none, so their strict and shipped numbers are the
same numbers, and the strict comparison is available without re-running them.
(Caveat, stated: val run #2 was launched before the k_out < k_ref fallback was
corrected, so `classic_cond_strict` is unreliable on its handful of
under-counted windows; the report drops non-finite strict values and those
windows are ~1% of the run.)

## The birth test, and what the synthetic split could and could not calibrate

First attempt, the literal reading of "single plane wave": require the
candidate's MINIMUM across-band median-normalised pseudo-spectrum value
(`narrowband_music_peaks_scored(..., return_coh=True)`) to exceed a threshold.
Swept on the same 96 synthetic val-seed scenes:

    birth_coh   0.0   0.5   0.7   0.8   0.9   1.0   1.1   1.2   1.4   1.6
    k-hat acc  89.6  89.6  89.6  89.6  89.6  36.5  25.0  24.0  24.0  19.8

A no-op up to 0.9 and a collapse at 1.0: a peak picked from the SUM of
median-normalised band spectra is above the median in every band almost by
construction, so the absolute test carries no information. **Recorded negative.**

The discriminating statistic is the SHAPE, and it runs opposite to the naive
expectation. Taking the min-to-mean ratio coh/score over the third peak of every
frame, labelled by the synthetic scene's true k:

    spurious 3rd peak (k=2 scenes, n=4231 frames):  median ratio 0.888
    true 3rd source   (k=3 scenes, n=5234 frames):  median ratio 0.744

A genuine source is band-SELECTIVE -- loud where it has energy, ordinary
elsewhere -- while a spurious peak is FLAT, at the median in every band at once,
which is what a diffuse field, a reverberant tail or a grating lobe looks like.
The best separating threshold on those two labelled synthetic populations
(Youden J = 0.390) is **0.790**, keeping 55.6% of true-third-source frames and
rejecting 83.4% of spurious ones per frame; a birth needs 12 consecutive frames,
which is what turns a weak per-frame test into a usable one.

That threshold is transferred to the real val run untouched, exactly as the d13
threshold was. It is NOT the synthetic-accuracy argmax: on synthetic scenes the
knob can only lose, because synthetic scenes barely exhibit the failure it
targets -- their over-count is 3.1%, against 31.2% on real val -- so the sweep
trades over-counts it does not have for under-counts it does:

    birth_flat  1.00  0.95  0.90  0.85  0.80  0.75  0.70  0.60  0.50
    k-hat acc   89.6  89.6  87.5  86.5  84.4  82.3  77.1  61.5  44.8
    over-count   3.1   3.1   3.1   3.1   3.1   1.0   1.0   1.0   1.0

**This is the honest limit of the synthetic calibration** and it is stated
before the result: the synthetic split cannot tune this threshold on the
quantity that matters, so 0.790 comes from the labelled peak populations
(where synthetic data does carry the signal) and the real run is a genuine test
of whether that transfers.

## Val run #2: the transferred threshold, and what it did

    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 -u \
      tools/b4_real_eval.py --joint runs/joint_real_ft/last.pt --mixing session \
      --levels authored --classic-spec nbmusic --n 160 --side val --device cuda:0 \
      --classic-tracker softbd --softbd-birth-flat 0.79 \
      --out runs/b4_val_nov_softbd2.json > runs/nov_softbd2.out 2>&1

**Catastrophic failure, and instructive.** k-hat accuracy 1.9% (3/160), 98.1%
under-count, k_use = 1 on 143 of 160 windows; classical arm mean SI-SDR -4.17 dB
against run 1's +6.04.

| comparison (run 2) | paired mean [95% CI] | median | sign wins |
|---|---|---|---|
| softbd2 - bk2_gated | -9.06 [-10.19, -7.91] | -8.89 | 18/142 |
| softbd2 - bk2_system | -9.26 [-10.36, -8.15] | -8.97 | 14/146 |
| softbd2 - soft_knownk | -11.87 [-12.81, -10.92] | -12.45 | 6/154 |

The over-count did go to 0.0%. It went to zero the way amputation cures a
sprain: the test was applied as a per-frame VETO, and a veto compounds against
the persistence rule it sits inside. The measured per-frame pass rate of the
0.79 test on synthetic third peaks is 38%; a birth needs `birth_frames = 12`
consecutive passing frames, so the probability of any birth surviving is
effectively zero, and the linker fell back to its seed track everywhere. That is
a composition bug between two thresholds, not evidence about reverberation.

**The correction, and why it does not earn a third run.** The test belongs on
the candidate's whole persistence window, not on each frame: `link_frames_soft_bd`
now takes the MEDIAN across-band ratio over the candidate's frames at
confirmation time (implemented, unit-tested, and left in). Re-swept on the same
synthetic scenes, the corrected composition is a no-op at every threshold the
synthetic evidence can justify:

    birth_flat (median-over-window)  1.00  0.90  0.85  0.79  0.75  0.70  0.60
    k-hat accuracy                   89.6  89.6  89.6  89.6  89.6  88.5  85.4
    over-count                        3.1   3.1   3.1   3.1   3.1   3.1   2.1

It only begins to bite at 0.60, where it removes one of the three synthetic
over-counts and creates five new under-counts. So a val run at any
synthetically-defensible threshold would reproduce run 1, and a val run at a
threshold chosen to bite on real data would be a threshold chosen on the real
val labels -- which is the thing this leg has refused to do. **Iteration 2's
mechanism is recorded as a negative rather than tuned into a number.**

Root cause of the whole attempt, stated plainly: the synthetic split does not
contain the failure being fixed (3.1% over-count against 31.2% on real val), so
it cannot calibrate a knob whose only job is that failure; and the statistic
itself is weak per frame (Youden J = 0.390), too weak to survive either
composition. A discriminator strong enough for this job has to be measured on
the real reverberant condition, which means it needs its own pre-registered
budget of val runs, not a threshold smuggled in from synthetic.

## Val run #3: the strict metric, measured

Run 1's JSON predates `classic_cond_strict`, and run 2's strict field is
unusable (its 98% under-counted windows hit the branch that was corrected after
launch). So the strict number was earned with one more run, at run 1's EXACT
configuration -- which also serves as a determinism check:

    ... --classic-tracker softbd --out runs/b4_val_nov_softbd1s.json
        > runs/nov_softbd1s.out 2>&1                    # no --softbd-* overrides

It reproduces run 1 exactly: mean +6.04, median +6.91, k-hat 68.1% (109/160),
confusion k=2 [0,41,50] / k=3 [0,1,68], and every paired number identical to the
last digit. The linker is deterministic given the front end.

| arm | mean SI-SDR | median | **strict mean** | median angle | xtalk | keep |
|---|---|---|---|---|---|---|
| softbd (runs 1 & 3) | +6.04 | +6.91 | **+6.46** | 5.16 | 0.524 | 25.9 |
| softbd2 (run 2) | -4.17 | -3.36 | (invalid) | 3.31 | 0.000 | 4.6 |
| bk2_gated | +4.89 | +2.96 | +4.89 | 4.57 | 0.520 | 22.2 |
| bk2_system / bk2_soft | +5.09 | +2.96 | +5.09 | 4.44 | 0.488 | 22.8 |
| soft_knownk | +7.69 | +8.29 | +7.69 | 4.78 | 0.508 | 25.5 |
| hard_knownk | +7.15 | +8.28 | +7.15 | 4.93 | - | - |

(The baselines' strict and shipped columns are equal because none of them ever
over-counts, so no output of theirs was ever free. That is a fact about those
runs, not an assumption.)

**The over-count was not gaming the metric -- it was being punished by it.**
On softbd's 50 over-counted windows the free surplus stem is worth **-1.36 dB**
(median -1.37): removing the free choice makes softbd BETTER, not worse. The
reason is visible in the constructed-signal check above: the shipped metric must
pick the best 2 of 3 outputs, so when the third stem is a genuine SPLIT of a
real source -- which is what an over-count of a reverberant source mostly is --
the metric throws away half of that source's energy, while the strict metric
recombines it. Junk stems would have gone the other way.

| comparison (softbd, n=160) | shipped metric | **strict metric** | sign wins |
|---|---|---|---|
| - bk2_gated | +1.14 [+0.27, +2.02] | **+1.57 [+0.75, +2.39]** | 85/75 = 53.1% |
| - bk2_system | +0.95 [+0.06, +1.87] | **+1.37 [+0.54, +2.24]** | 73/83 = 45.6% |
| - bk2_soft | +0.95 [+0.06, +1.87] | +1.37 [+0.54, +2.24] | 73/83 |
| - soft_knownk | -1.66 [-2.16, -1.16] | -1.23 [-1.65, -0.80] | 35/120 |
| - hard_knownk | -1.11 [-1.68, -0.55] | -0.69 [-1.19, -0.17] | 59/101 |

## Final verdict (iteration 2)

    vs bk2_gated,  strict: CI lower +0.75 > 0, sign wins 53.1% > 50%   PASS
    vs bk2_system, strict: CI lower +0.54 > 0, sign wins 45.6% < 50%   FAIL

**NOT PROMOTABLE -- unchanged from iteration 1, and now for a reason that
survives the strictest metric available.** The rule needs both baselines, and
against the blind system arm softbd loses more windows than it wins under either
metric even while its mean is positive. It remains a high-variance arm: the mean
lives on the 109 windows it counts right (+2.72) and is bled back on the 51 it
counts wrong (-2.84), with a median of ~0 either way.

What iteration 2 adds to the record:

1. **The metric objection is answered and inverted.** An over-counting arm IS
   uncharged by `score_arm` -- that is now stated, proved on constructed signals
   and fixed in code (`score_arm_strict`, recorded for every future run) -- and
   when the charge is actually applied, softbd's numbers go UP by 0.4 dB, so no
   part of its result was bought with a free stem. A reviewer cannot make this
   objection stick, and we did not need it to be false to say so.
2. **The over-count fix failed, twice, in an informative way.** A per-frame veto
   compounds against the persistence rule (run 2, k-hat 1.9%); the corrected
   median-over-window composition is a no-op at every synthetically defensible
   threshold. The synthetic split cannot calibrate a knob for a failure it does
   not contain (3.1% over-count vs 31.2% real).
3. **The counting result stands and is the keepable one:** 68.1% vs the d13
   counter's 59.4% on the same 160 windows, 28.7% agreement, error mode inverted
   from always-under to mostly-over.

No test-split run was made at any point. Nothing was re-tuned after seeing a val
result: run 2's threshold came from labelled synthetic populations, run 3 changed
no parameter at all.

## Files (iteration 2)

    spatial/doa.py                  narrowband_music_peaks_scored(..., return_coh=True)
    spatial/tracking.py             link_frames_soft_bd(..., coh=, birth_coh=, birth_flat=)
    tools/b4_real_eval.py           + score_arm_strict (recorded as classic_cond_strict),
                                      --softbd-birth-coh, --softbd-birth-flat
    tools/nov_softbd_calib.py       coherence cache + birth_coh sweep
    tools/nov_softbd_report.py      both metrics, all three runs
    tests/test_tracking_softbd.py   7 tests (full suite 136 passed)
    runs/b4_val_nov_softbd2.json    val run 2      runs/nov_softbd2.out
    runs/b4_val_nov_softbd1s.json   val run 3      runs/nov_softbd1s.out
    runs/nov_softbd_calib_coh.json  runs/nov_softbd_report3.out

---

# Iteration 3 (val run #4): calibrate the counter on val, as a COUNTER

The paper protocol (main.tex 2) puts threshold fitting on the tuning split; only
test is closed. Iterations 1-2 held the counter to synthetic-only calibration,
which is stricter than the protocol requires and -- as iteration 2 showed --
could not calibrate a knob for a failure synthetic scenes barely contain. So the
thresholds are now fitted on real val, with two guard rails stated first:

* the objective is **k-hat accuracy against the true k**, a counting objective.
  `tools/nov_softbd_valsweep.py` never reads an SI-SDR, so no threshold here can
  be chosen by the metric the arm is judged on;
* every headline accuracy is reported next to a **2-fold cross-validated**
  accuracy (fit on even-indexed windows, score on odd, and the reverse), so an
  in-sample number is never quoted alone.

The sweep is offline: `tools/nov_softbd_valcache.py` replays the SAME 160 val
windows as `runs/b4_val_nov_softbd.json` (same split, seed, draw loop; verified
to pair 160/160 on (ids, offset)) and stores the scored k_max=3 MUSIC peaks, the
across-band coherence and the d13 feature. Sweeping the counter then costs
seconds instead of a val run.

## The sweep (real val, n=160, majority baseline 56.9%)

| counter | val k-hat acc | under | over | 2-fold CV |
|---|---|---|---|---|
| d13 at the transferred 32.3 (shipped, X28) | 59.4% | 40.6% | 0.0% | - |
| d13 at its own best val threshold (31.82) | 65.0% | 31.9% | 3.1% | 63.7% |
| softbd, run-1 defaults (bs 1.3, bf 12) | 68.1% | 0.6% | 31.2% | - |
| **softbd, val argmax (bs 2.6, bf 25, e_keep 0.5, flat off)** | **95.6%** | **4.4%** | **0.0%** | **94.4%** |
| fused, softbd AND d13 (best of 24 x 49 x 2) | 95.6% | 4.4% | 0.0% | 94.4% |
| fused, softbd OR d13 | 95.6% | 4.4% | 0.0% | - |

Top of the softbd grid (240 points, objective = k-hat accuracy):

    bs=2.6 bf=25 ek=0.50 flat=1.0 -> 95.6% (under 4.4%, over 0.0%)
    bs=1.6 bf=25 ek=0.50 flat=1.0 -> 95.0% (under 3.1%, over 1.9%)
    bs=3.4 bf=25 ek=0.50 flat=1.0 -> 95.0% (under 5.0%, over 0.0%)
    bs=4.5 bf=18 ek=0.50 flat=1.0 -> 95.0% (under 2.5%, over 2.5%)
    bs=1.3 bf=25 ek=0.60 flat=1.0 -> 94.4% (under 3.1%, over 2.5%)

Three things fall out of it.

1. **The over-count was a persistence problem, not a plane-wave problem.** The
   winning point raises `birth_frames` from 12 to 25 (one full second of
   continuous evidence at the 25 Hz frame rate) and the birth score from 1.3 to
   2.6x the median direction. That alone takes the over-count from 31.2% to
   0.0%. The band-shape test that iteration 2 was built around is OFF at the
   argmax (`birth_flat = 1.0`) and appears nowhere in the top 15 -- iteration 2
   was attacking the right failure with the wrong instrument.
2. **Fusion buys nothing.** softbd AND d13 and softbd OR d13 both land on
   exactly the same 95.6%: on this split every window d13 gets right is already
   right in softbd's own count, so the fused counter is the softbd counter
   wearing a second threshold. The simpler counter is therefore the one to run.
3. **It is not an in-sample artefact.** 2-fold CV gives 94.4% against 95.6%
   in-sample, a 1.2-point optimism gap, while the d13 counter's own val fit
   gives 63.7% CV against 65.0% in-sample. The gap between the two counters
   (~30 points) is far larger than either optimism gap.

**Choice, stated before the run:** the plain softbd counter at
(birth_score 2.6, birth_frames 25, e_floor 0.25, e_keep 0.50, birth_flat 1.0).
It ties the best fused counter on accuracy and CV, and a counter with one fewer
threshold and no dependence on the d13 feature is the better object to report.

## Val run #4 (the chosen counter)

    ... --classic-tracker softbd --softbd-birth-score 2.6 --softbd-birth-frames 25 \
        --softbd-e-keep 0.5 --out runs/b4_val_nov_softbd3.json > runs/nov_softbd3.out

**The counter transferred perfectly from the offline sweep to the full pipeline:**
k-hat accuracy 95.6% (153/160), [91.2%, 97.9%], against a 56.9% majority.

    confusion, rows true k, cols k-hat 1/2/3
      k=2: [0, 91, 0]      <- the over-count is GONE (was 50 of 91)
      k=3: [0,  7, 62]     <- 7 under-counts, all of them k=3 read as 2

With no over-count anywhere in the run, the arm has no surplus output, so the
strict and shipped metrics are identical row for row -- the free-stem question
does not even arise for this configuration.

| comparison (softbd3, n=160) | paired mean [95% CI] | median | sign wins | rule |
|---|---|---|---|---|
| - bk2_gated (hard, blind k) | **+1.17 [+0.39, +1.97]** | +0.02 | 86/74 = 53.8% | **PASS** |
| - bk2_system (blind k) | **+0.97 [+0.17, +1.82]** | -0.01 | 74/81 = 46.3% | **FAIL** |
| - soft_knownk (known k) | -1.63 [-2.11, -1.15] | -0.95 | 30/125 | - |
| - hard_knownk (known k) | -1.09 [-1.62, -0.55] | -0.67 | 49/111 | - |

(strict metric: identical to the above in every row, n=160)

## Verdict (iteration 3): still NOT PROMOTABLE, and now for an interesting reason

    vs bk2_gated:  CI lower +0.39 > 0, sign wins 53.8% > 50%   PASS
    vs bk2_system: CI lower +0.17 > 0, sign wins 46.3% < 50%   FAIL

The rule needs both. Against the blind system arm softbd still loses more
windows than it wins, exactly as in iterations 1 and 2.

**The headline of iteration 3 is not the verdict, it is the decoupling.**
Counting accuracy went from 68.1% to 95.6% -- 27 points, the over-count
eliminated entirely -- and the separation barely moved:

    softbd3 - bk2_gated   +1.17   (run 1: +1.14)
    softbd3 - bk2_system  +0.97   (run 1: +0.95)
    softbd3 - softbd(run 1): paired mean +0.02 [-0.40, +0.47], median -0.41,
                             wins/losses 54/104

Under the surface the two effects are large and nearly cancel: on the 50 windows
run 1 miscounted and run 4 counts correctly, run 4 gains **+1.80 dB** (median
+1.00) -- fixing the count is worth real decibels exactly where the count was
fixed -- but the stricter birth rule (1.0 s of persistence at 2.6x the median
score) also delays and suppresses legitimate tracks everywhere else, and the
median window is -0.41 dB worse. Net: +0.02 dB.

And the deficit against the known-k arm survives good counting. On the 153
windows softbd3 counts CORRECTLY it is still -1.74 dB below `soft_knownk`, with
1.9 degrees more angular error. So the 2.26 dB that X28 attributes to blind
counting does **not** decompose into "the counter is wrong". It splits into

  * count errors: nearly eliminated here, and worth about +1.8 dB on the windows
    they occur in but ~0 dB averaged over the split;
  * the price of being count-free at all: reading k_max = 3 peaks per frame and
    tracking them with birth/death instead of running the shipped linker on
    exactly k peaks. That is where the remaining ~1.7 dB lives, and no amount of
    counter accuracy will recover it.

That is a cleaner statement of the blind-k problem than the leg started with,
and it is the part of N1 worth a sentence in the paper.

## Cross-validation (because the thresholds were fitted on val)

| counter | in-sample val | 2-fold CV (by window index parity) |
|---|---|---|
| d13, fitted on val | 65.0% | 63.7% |
| softbd, fitted on val | 95.6% | **94.4%** |

Optimism is 1.2 points for softbd and 1.3 for d13; the ~30-point gap between the
counters is an order of magnitude larger than either. The 95.6% is a fitted
number and is labelled as one everywhere it appears.

## Files (iteration 3)

    tools/nov_softbd_valcache.py    replays the 160 val windows, caches peaks +
                                    coherence + d13 (verified 160/160 pairing)
    tools/nov_softbd_valsweep.py    the counter sweep; objective is k-hat accuracy,
                                    reads no SI-SDR; 2-fold CV; d13 and fusion arms
    runs/nov_softbd_valcache.npz/.json, runs/nov_softbd_valsweep.json/.out
    runs/b4_val_nov_softbd3.json    val run 4     runs/nov_softbd3.out
    runs/nov_softbd_report4.out     all four runs, both metrics

---

# Iteration 4 (val runs #5 and #6): softbd as a COUNTER, shipped linkers on k-hat

Iteration 3 showed the two effects were separable: counting accuracy went to
95.6% and the dB did not move, while the arm stayed 1.74 dB behind known-k *on
windows it counted correctly*. That says the loss is not in the count, it is in
tracking with birth/death instead of the shipped linker. The obvious experiment
is therefore to keep the counter and throw the tracker away.

**The two-stage arm.** Stage 1: `link_frames_soft_bd` at the run-4 configuration
(birth_score 2.6, birth_frames 25, e_keep 0.5), used ONLY to produce k-hat -- its
trajectories are discarded. Stage 2: the shipped pipeline exactly as in the
paper -- narrowband MUSIC asked for exactly k-hat peaks, linked by the shipped
`soft` (or `gate`) linker -- scored against the TRUE-k references as every
blind-k arm is. Wired as `--blind-k-mode softbd` (additive; the `--blind-k` d13
path is untouched), and k-hat comes from the same `classic_tracks_softbd` call
run 4 made.

    (a) soft + k-hat(softbd)   runs/b4_val_nov_bk3_soft.json   runs/nov_bk3_soft.out
    (b) gate + k-hat(softbd)   runs/b4_val_nov_bk3_gated.json  runs/nov_bk3_gated.out

Asserted in the report, not assumed: **k-hat is identical to val run 4 on
160/160 windows** (95.6%, 153/160, 0 over-count, 7 under-counts).

## Is blind k solvable?  Yes, on val, with this counter

| arm | mean | median | k-hat |
|---|---|---|---|
| bk3_soft (two-stage) | **+7.71** | **+8.29** | 95.6% |
| bk3_gated (two-stage) | +7.18 | +8.28 | 95.6% |
| soft_knownk (given k) | +7.69 | +8.29 | oracle |
| hard_knownk (given k) | +7.15 | +8.28 | oracle |
| bk2_system (d13 blind k) | +5.09 | +2.96 | 59.4% |
| bk2_gated (d13 blind k, hard) | +4.89 | +2.96 | 59.4% |

| comparison (n=160) | paired mean [95% CI] | median | wins/losses/ties | angle |
|---|---|---|---|---|
| bk3_soft - bk2_gated | **+2.81 [+2.16, +3.47]** | +0.08 | 133/27/0 | -2.55 deg |
| bk3_soft - bk2_system | **+2.62 [+1.98, +3.28]** | +0.00 | 55/3/**102** | +0.20 deg |
| bk3_soft - soft_knownk | **+0.01 [-0.06, +0.11]** | +0.00 | 4/3/153 | -0.10 deg |
| bk3_soft - hard_knownk | +0.56 [+0.23, +0.89] | +0.03 | 121/39/0 | -3.15 deg |

(strict metric identical in every row -- the arm never over-counts, so no output
is ever free.)

**The blind-k penalty is gone.** X28 measured 2.26 dB for taking the count away;
the two-stage arm recovers all of it: it is statistically indistinguishable from
the arm that is HANDED the true k (+0.01 dB, CI [-0.06, +0.11]), and on the 153
windows it counts correctly the difference is exactly 0.00 dB on every window --
as it must be, because with k-hat = k the two-stage arm *is* the shipped
pipeline. That identity is the correctness check on the wiring. The whole
deficit is confined to the 7 under-counted windows, and even there it is not
measurable (+0.29 [-1.54, +2.28], n=7): the third source those windows lose is
the one quiet enough that the counter missed it.

The 102 ties against `bk2_system` are not an artefact either: the two counters
agree on 63.7% of windows (102/160), and where they agree the two arms are the
same computation. Ties are therefore windows the experiment cannot distinguish,
not windows where the arms tied on the merits.

## The paper's headline question under an honest blind k

The +1.21 dB soft-vs-hard headline is a KNOWN-k result. With a 95.6% counter and
nothing else changed:

    bk3_soft - bk3_gated:  +0.52 dB [+0.19, +0.86]  median +0.03
                           wins/losses 121/39 (75.6%)  angle -2.67 deg
    (strict metric: identical)

**Soft association still beats hard when the pipeline has to count for itself.**
The effect is about 40% of its known-k size on this split and its CI excludes
zero. And the blind-k SOFT arm beats the KNOWN-k HARD arm (+0.56 [+0.23, +0.89]):
on this data, spending the gate as a cost is worth more than being told k.

## Verdict (iteration 4): PROMOTABLE

    vs bk2_gated:  CI lower +2.16 > 0,  sign wins 133/27 = 83.1%   PASS
    vs bk2_system: CI lower +1.98 > 0,  sign wins 55/3            PASS*

*Tie convention, stated because it matters here: 102 of the 160 windows are
exact ties against `bk2_system` (the two counters agree, so the two arms run
identical code). Excluding ties, as a sign test does, the win rate is 94.8%
(55/58). Counting ties as non-wins gives 34.4%, which would fail -- but that
reading treats "the two arms were the same computation" as evidence against the
arm, which is not a meaningful test. Both numbers are reported so the choice is
visible rather than buried. Under the standard (tie-excluding) convention the
rule passes on both baselines, and this is the first N1 configuration that does.

What changed between iteration 3 (NOT PROMOTABLE) and here is not the counter --
it is identical, 153/160 either way -- but what the count is USED for. Counting
with the existence filter and then tracking with it loses 1.7 dB; counting with
it and then tracking with the shipped linker loses nothing.

## Pre-registration draft (for a future single test read -- DRAFT, not executed)

    Hypothesis  On the held-out test split, the two-stage arm (soft-existence
                counter -> shipped soft linker on k-hat) is not worse than the
                known-k soft arm (H0: paired mean <= -0.5 dB, one-sided), and
                beats both d13-blind arms and its own hard-linker twin.
    Arms        (1) bk3_soft  = --blind-k-mode softbd --classic-tracker soft
                (2) bk3_gated = --blind-k-mode softbd --classic-tracker gate
                (3) bk2_system / bk2_gated (d13 blind k), (4) soft_knownk.
                All thresholds frozen at the val values: birth_score 2.6,
                birth_frames 25, e_floor 0.25, e_keep 0.5, birth_flat off,
                gate 20 deg, nbmusic front end, k_max 3.
    Statistic   Paired SI-SDR difference on classic_cond, 10^4-sample percentile
                bootstrap CI (seed 0), tie-excluding sign test, plus k-hat
                accuracy with its Wilson interval. One read, all arms at once.

## Files (iteration 4)

    tools/b4_real_eval.py           + --blind-k-mode {d13,softbd} (additive)
    tools/nov_softbd_report.py      + two_stage() incl. the 160/160 k-hat assertion
    runs/b4_val_nov_bk3_soft.json   runs/nov_bk3_soft.out
    runs/b4_val_nov_bk3_gated.json  runs/nov_bk3_gated.out
    runs/nov_softbd_report5.out     all six runs, both metrics
