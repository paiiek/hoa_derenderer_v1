# N2 -- closed-loop EM de-rendering (val only)

Owner: agent-N4. Plan: `docs/40_novelty/PLAN_NOVELTY_2026-08-28.md`, row N2.
Split: **val only**. The test split was not read at any point in this leg.

## The question

The shipped pipeline is open loop. Narrowband MUSIC emits `k` unlabelled peaks
per frame; the soft (Cauchy, c = 20 deg) linker gives them identity by angular
proximity alone; the trajectory-conditioned separator consumes the result and is
never consulted again. The windows where soft LOSES to the hard gate are 65%
three-source with a ~24 dB level spread, and the mechanism is structural: a
dominant interferer's peak sits inside the quiet source's kernel and drags its
track. Angular distance cannot tell those two peaks apart -- they differ in what
they carry, not in where they are. The separated stems do know what each track
carries. N2 asks whether feeding that back closes the gap.

`wu2025trajectories` refines trajectories against separated signals in
simulation; the loop has not been closed at the ASSOCIATION step on a real
corpus, which is what this measures.

## Method

`spatial/closed_loop.py`, new file. Nothing in it runs unless `--closed-loop N`
is passed with N > 0, so the shipped arm is untouched by construction (proved
numerically below, not just asserted).

**E-step** (`stem_directions`). On the front end's own frame grid (80 ms window,
40 ms hop) and its own sub-frame STFT (n_fft 512, hop 256), the stems give a
per-source TF mask `M_i = |Y_i| / (sum_j |Y_j| + eps)`. That mask weights a
per-band spatial covariance, `R_i = sum_tf M_i^2 X X^H / sum_tf M_i^2`
(`masked_band_covs`; the mask enters squared because it is an amplitude gain and
the covariance is quadratic, and the normalisation keeps traces comparable
across a 24 dB spread). Rank-1 MUSIC on `R_i` over the same 642-point grid gives
a **source-specific** direction `v_i(f)` plus a truth-free confidence, the
eigenvalue gap `(lam_1 - lam_2)/lam_1` averaged over contributing bands. With
`M == 1` the construction reduces exactly to the shipped band covariance.

**M-step** (`link_identified`). The same Cauchy update as the shipped linker,
`a = 1/(1 + (d/c)^2)` with c = 20 deg, but track `i` is updated towards
`v_i(f)`: identity comes from the stem, so there is no assignment problem left
to get wrong and no Hungarian call. The step is scaled by the eigen-gap
confidence (`--closed-loop-no-conf` ablates this).

**Divergence guard**, stated before the runs: a track may not end an iteration
more than `--closed-loop-move` (default 30 deg) from the direction the previous
iterate had at that frame; beyond the bound the update is **slerped** back to
exactly the bound. A normalised lerp was tried first and leaks past its own cap
(measured 30.13 deg for a 30 deg bound, because a chord blend at fraction lam
subtends more than lam of the angle) -- `tests/test_closed_loop_masked_doa.py`
pins the exact bound. N iterations can still travel N times as far, which is
what lets the loop fix an actually swapped track.

Then re-separate, and repeat. `classic_cond` is the LAST iteration;
`classic_cond_iter[i]` records SI-SDR and angular error at every iteration,
`classic_cond_iter[0]` being the open-loop arm.

## Mask sharpening -- a design fix the smoke run forced

The first version used the raw ratio mask and it made things WORSE on the
target windows (one k=3 smoke window: 4.3 -> 12.9 deg after one iteration).
Diagnosis: on a 24 dB spread the quiet track's ratio mask is a broad ~0.3 over
the bins the loud source owns, and since `R_i` is quadratic in the mask the loud
source still dominates the quiet track's covariance -- so the quiet track's
"own" direction snaps to the interferer. This is the same failure the loop was
built to fix, re-entering through the mask.

Fix: `sharpen()` and `--closed-loop-mask`, defaulting to `binary` -- winner-take-all
per TF bin, i.e. the W-disjoint-orthogonality assumption stated outright, which
is the assumption under which a mask can isolate at all. Smoke, n = 8, val,
mean over windows, per iteration:

| mask | SI-SDR it0 / it1 / it2 | angular error it0 / it1 / it2 |
|---|---|---|
| `ratio`  | +8.60 / (diverging) | 4.62 / rising |
| `power` (p=2) | +8.60 / +7.34 / +6.71 | 4.62 / 5.57 / 7.04 |
| `binary` | +8.60 / +8.58 / +8.64 | 4.62 / 4.24 / 4.23 |

`binary` is the default for the full run. This is a val-side choice made on 8
windows and is reported as such.

## Runs

Smoke (additivity proof), n = 8, val:

    python3 -u tools/b4_real_eval.py --joint runs/joint_real_ft/last.pt \
      --mixing session --levels authored --classic-spec nbmusic --n 8 --side val \
      --device cuda:1 --classic-tracker soft --closed-loop 1 \
      --out runs/b4_val_nov_cl_smoke.json

Iteration 0 matched `runs/b4_val_soft_all.json` on all 8 windows to
**0.00e+00 dB** -- the loop is additive, not a rewrite of the shipped arm.
Same check with `--closed-loop-mask power` / `binary`:
`runs/b4_val_nov_cl_smoke_{power,binary}.json`.

Full, n = 160, val, 3 EM iterations:

    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 -u \
      tools/b4_real_eval.py --joint runs/joint_real_ft/last.pt --mixing session \
      --levels authored --classic-spec nbmusic --n 160 --side val --device cuda:1 \
      --classic-tracker soft --closed-loop 3 --out runs/b4_val_nov_closedloop.json

Report: `python3 tools/nov_closedloop_report.py`.

## Result

### Verdict: NOT promotable under the plan's decision rule (val)

The rule, written before the run: promotable only if the paired-mean CI lower
bound vs shipped soft is > 0 AND sign wins > 50%. Over all 160 val windows the
best iteration (it1) gives **+0.16 dB [-0.04, +0.37]**, 81 wins / 79 losses --
the CI includes zero and the sign test is a coin flip. **N2 goes to "what does
not work" as a headline claim.**

Full report: `runs/nov_closedloop_report.txt`
(`python3 tools/nov_closedloop_report.py`).

    additivity check: max |iter0 - shipped soft| = 0.00e+00 dB  (IDENTICAL)

| arm | mean SI-SDR | median | median angular error |
|---|---|---|---|
| hard20 | +7.15 | +8.28 | 4.93 deg |
| soft (shipped) | +7.69 | +8.29 | 4.78 deg |
| closed loop it1 | +7.85 | +8.22 | 4.42 deg |
| closed loop it2 | +7.78 | +8.30 | 4.37 deg |
| closed loop it3 | +7.67 | +8.22 | 4.35 deg |

Paired vs shipped soft (10^4 percentile bootstrap, seed 0):

| iter | paired mean SI-SDR | wins/losses | paired angular error |
|---|---|---|---|
| it1 | +0.16 [-0.04, +0.37] | 81/79 | **-0.47 [-0.60, -0.36] deg** |
| it2 | +0.09 [-0.15, +0.33] | 82/78 | **-0.49 [-0.63, -0.35] deg** |
| it3 | -0.02 [-0.27, +0.24] | 79/81 | -0.40 [-0.59, -0.20] deg |

N = 1 is the best iteration; the loop does not keep paying, and by it3 it is
slightly behind the arm it started from.

### What DID move, and what it costs

Three findings that are real and worth reporting even though the headline fails.

**1. The trajectory genuinely gets better; the separator does not care.** The
paired angular error improves by about half a degree with a CI nowhere near
zero, at every iteration. So the E-step is doing what it was designed to do --
stem-identified directions ARE better associations than proximity-identified
ones -- and it still buys almost no SI-SDR. That is a measurement about the
separator, not about the loop: at ~4.8 deg the arm is already inside the
region where the separator's output is insensitive to the conditioning
direction. It is a quantitative echo of the paper's existing finding that
angular accuracy and separation quality come apart on this corpus.

**2. It works exactly where it was aimed, and only there.** The target set --
the windows where soft LOSES more than 1 dB to the hard gate, named in the task
brief before the run, n = 10, 6% of val -- gets **+1.92 dB [+0.74, +3.29]**,
8 wins / 2 losses at it1 (Bonferroni m = 3 over the iterations: [+0.52, +3.61]).
The complement (n = 150) is flat: +0.04 [-0.14, +0.23]. So the mechanism claim
survives: when proximity-based association actually fails, stem identity fixes
it, by a lot. What kills the headline is that this failure mode is 6% of val,
so the corpus-level mean cannot see it. n = 10 is too small to pre-register a
headline on.

**3. The k split runs the wrong way, and this is the honest surprise.**

| split | it1 vs soft | it3 vs soft |
|---|---|---|
| k=2 (n=91) | +0.41 [+0.13, +0.70], 56/35 | +0.30 [-0.04, +0.66] |
| k=3 (n=69) | -0.17 [-0.42, +0.08], 25/44 | -0.45 [-0.79, -0.12], 24/45 |

The loop was motivated by three-source windows and it HURTS them, monotonically
in the number of iterations, while helping two-source windows. The reading:
with k=3 the binary mask is split three ways, each source's masked covariance
is built from a third as many TF bins, and the rank-1 MUSIC read on it becomes
noisy -- so the E-step's own evidence degrades exactly where the M-step needs it
most. (k=2 it1 passes the decision rule on its own, +0.41 [+0.13, +0.70],
61.5% wins, Bonferroni [+0.08, +0.78] -- but that is a post-hoc split of a
failed pre-registered test and is reported as an observation, not a claim.)

### What a next pre-registration would have to fix

Not more iterations: N=1 is best and it3 is worse than it1 everywhere. The
binding constraint is the mask's TF budget at k=3. Candidates, in order of how
directly they attack that: a soft-but-sharpened mask with the sharpening tied to
the local SIR rather than fixed at winner-take-all; pooling the masked
covariance over a longer context for the quiet source only; or accepting the
loop only on windows a truth-free gate flags -- which is the escalation shape
this project has already built once, and would let the +1.92 dB on the target
set be spent without paying the k=3 loss elsewhere. That last one is the
promising direction and it is a new pre-registration, not this one.


## Tests

`tests/test_closed_loop_masked_doa.py` (4 tests): a unit mask recovers a single
source (the property that makes iteration 0 the shipped arm); oracle masks on a
20 dB-spread two-source scene recover BOTH directions, including the buried one;
shapes and the exact divergence bound; and a no-measurement input returns the
trajectory untouched. Full suite green.

Note on the oracle-mask test: the two sources are TF-sparse on bins 8 apart,
offset by 4. Two independent full-band white noises are the one case where a
ratio mask provably cannot isolate (the quiet source's mask is a near-constant
0.09), and adjacent-bin Hann leakage is only ~6 dB down, so interleaving by one
bin would put the loud source's skirt exactly where the quiet one lives. The
test asserts what masking can do, under the condition masking needs.

---

# Iteration 2 -- two follow-ups (val only)

Written BEFORE either result was computed. Both runs stay in this document
whatever they say; the first iteration's failure is not being re-tested with a
better-looking cut.

## Pre-registration, Run A -- gated closed loop

The iteration-1 finding was that the loop pays +1.92 dB on 6% of val and costs
k=3 elsewhere. The escalation shape this project already uses elsewhere should
let the gain be spent without paying the loss -- IF a truth-free gate can find
those windows. Two gates the pipeline already computes, neither of which sees a
reference:

  * `classic_jitter_deg` -- the soft linker's own frame-to-frame jitter (the
    X28 system-blind statistic),
  * `disagree_bart_deg` -- Bartlett-vs-MUSIC front-end disagreement, model-free.

Budgets are fixed by FRACTION, not by outcome: flag the top 25% and the top 40%
of each gate statistic over the 160 val windows (threshold = that empirical
quantile). 2 gates x 2 budgets = 4 configurations, all four reported, with
Bonferroni m = 4.

No new separator call is needed and none will be made. Iterations are per
window, so the gated arm is EXACTLY `classic_cond_iter[1]` on flagged windows
and `classic_cond_iter[0]` (= the shipped soft arm, bit-identical) elsewhere.
Run A is re-aggregation of `runs/b4_val_nov_closedloop.json`.

**Decision rule A** (pre-stated): a gated configuration is promotable only if,
over all 160 windows, its Bonferroni m=4 paired-mean CI lower bound vs shipped
soft is > 0 AND sign wins > 50% **among the flagged windows** (the unflagged
ones are exact ties by construction and carry no sign information; the
all-window sign count is reported too). Secondary, reported but not part of the
rule: what fraction of the 10 target-set windows each gate catches.

## Pre-registration, Run B -- the k=3 mask budget

One fix, chosen before running, for the diagnosed cause of the k=3 loss (each
source's masked covariance is built from ~1/k of the TF bins, so the rank-1
read on it gets noisy exactly where the loop is needed).

**Choice: +/-1 frame context pooling of the masked covariance**, not SIR-tied
sharpening. Reason: pooling attacks the diagnosed quantity directly -- it
triples the snapshots entering each source's covariance without touching the
mask -- whereas SIR-tied sharpening softens the mask back towards the ratio
mask, which is the configuration already MEASURED to diverge in iteration 1.
Pooling is also the lever this project already uses for the same problem
elsewhere (`ctx_mult` in `apml_peaks`, `--escalate-ctx`), so it is a transfer
rather than a new knob. Trajectories are smooth at 40 ms hop, so a source's
direction is near-constant across +/-1 frame; the cost is a slight smearing at
fast crossings, which is stated rather than hidden.

One full val run, N = 1, binary mask, `--closed-loop-ctx 1`:
`runs/b4_val_nov_closedloop2.json`, log `runs/nov_closedloop2.out`, cuda:1.

**Decision rule B** (pre-stated): the fix WORKS on its own terms if the k=3
paired mean vs shipped soft is no longer negative -- CI lower bound above the
iteration-1 value of -0.42 and the point estimate >= 0. It is promotable as a
headline only under the plan's original rule (all-160 paired-mean CI lower
bound > 0 AND sign wins > 50%). Reported: overall, by k, and on the target set.

## Result, Run A -- gated closed loop: FAILS rule A, all four configurations

Re-aggregation only, no new separator calls; additivity re-checked at
0.00e+00 dB, so unflagged windows are exact ties by construction.
Full output: `runs/nov_closedloop_gate_report.txt`
(`PYTHONPATH=tools python3 tools/nov_closedloop_gate_report.py`).

| gate | budget | thr | vs soft, all 160 | Bonferroni m=4 | wins among flagged | target recall |
|---|---|---|---|---|---|---|
| `classic_jitter_deg` | 25% | 0.2685 | +0.028 [-0.052, +0.123] | [-0.072, +0.154] | 15/25 = 37.5% | 2/10 |
| `classic_jitter_deg` | 40% | 0.0564 | -0.001 [-0.109, +0.115] | [-0.138, +0.149] | 25/39 = 39.1% | 4/10 |
| `disagree_bart_deg` | 25% | 41.03 | +0.075 [-0.029, +0.204] | [-0.054, +0.248] | 27/13 = **67.5%** | 2/10 |
| `disagree_bart_deg` | 40% | 32.24 | +0.056 [-0.057, +0.191] | [-0.087, +0.237] | 35/29 = 54.7% | 3/10 |

**No configuration passes rule A.** Every Bonferroni CI lower bound is below
zero; two of the four fail the sign half as well. The best of them,
`disagree_bart_deg` at a 25% budget, wins 67.5% of the windows it touches and
still cannot move the corpus mean beyond +0.075 [-0.029, +0.204].

### Why it fails, which is the useful part

Not because the loop is weak on the flagged windows -- because **neither gate
knows where the loop pays**. The target set is 10 windows, 6.25% of val, so a
25% budget drawn at random would be expected to catch 2.5 of them and a 40%
budget 4.0. Measured recall is 2/10 and 4/10 for jitter, 2/10 and 3/10 for
Bartlett disagreement: **at or below chance for every configuration.** Gate
precision is 4.7-6.2%, i.e. indistinguishable from the target set's 6.25% base
rate. The association statistics say the same thing directly:

  * `classic_jitter_deg` is *anti*-informative -- its median is 0.0071 on the
    target windows against 0.0346 elsewhere, and its rank correlation with the
    per-window it1 gain is **-0.156**. Windows where the soft linker is visibly
    jittery are not the windows where it is wrong; a track dragged smoothly
    onto the wrong source by a loud interferer is exactly a LOW-jitter failure.
    That is a mechanism finding, and it is the opposite of what the escalation
    shape assumed.
  * `disagree_bart_deg` is uninformative rather than misleading: median 25.91 on
    target vs 27.83 elsewhere, rank correlation **+0.024** with the gain.

The one encouraging number is that when `disagree_bart_deg` does happen to
catch a target window, the gain there is large (+4.13 dB mean over the 2 caught
at 25%) -- consistent with iteration 1's +1.92 dB on the full target set. The
mechanism is real; the selector is not. Both gates also leave the k=3 loss in
place (k=3 mean is negative in all four configurations).

**Conclusion.** The escalation shape does not rescue N2, and the blocker is now
precisely located: it is a MISSING GATE, not a missing gain. A truth-free
statistic that detects "a track has been captured by a louder neighbour" would
be a contribution in its own right; the two the pipeline already computes are
not it, and one of them points the wrong way.

## Result, Run B -- context pooling: the k=3 fix FAILS its own rule; the arm marginally passes the headline rule for a different reason

`runs/b4_val_nov_closedloop2.json`, N=1, binary mask, `--closed-loop-ctx 1`.
Full output: `runs/nov_closedloop2_report.txt`
(`PYTHONPATH=tools python3 tools/nov_closedloop2_report.py`).
Additivity re-checked at 0.00e+00 dB. Pooling verified to do what it claims:
snapshots per masked covariance go from 4 to 9 (6 at window edges).

| arm | mean | median |
|---|---|---|
| hard20 | +7.149 | +8.280 |
| soft (shipped) | +7.694 | +8.287 |
| ctx=0 it1 (iteration 1) | +7.851 | +8.223 |
| ctx=1 it1 (this run) | +7.919 | +8.288 |

| comparison | paired mean | wins/losses |
|---|---|---|
| ctx=1 it1 - soft, all 160 | **+0.225 [+0.018, +0.449]** | 90/70 |
| k=2 (n=91) | +0.506 [+0.217, +0.821] | 61/30 |
| **k=3 (n=69)** | **-0.147 [-0.389, +0.094]** | 29/40 |
| target set (n=10) | +1.885 [+0.611, +3.311] | 8/2 |
| ctx=1 - ctx=0 (isolating the fix) | +0.068 [+0.009, +0.134] | 71/89 |
| ... at k=3 | **+0.025 [-0.036, +0.090]** | 33/36 |
| angular error vs soft | -0.420 [-0.553, -0.296] deg | |

**Rule B: FAILED.** The rule required the k=3 paired mean to stop being
negative -- CI lower bound above -0.42 AND point estimate >= 0. The lower bound
did move (-0.422 -> -0.389) but the point estimate is -0.147, still negative.
Isolating the fix, pooling changes k=3 by +0.025 [-0.036, +0.090]: a CI
centred on nothing. **Context pooling did not repair the k=3 loss.** The
diagnosis "the masked covariance is starved of snapshots at k=3" is therefore
not supported: tripling the snapshots leaves the loss where it was, so the k=3
failure is more likely the mask's ASSIGNMENT being wrong (three sources, the
binary mask hands the quiet source's bins to a loud neighbour) than its sample
count being small. That is a different and more expensive problem.

**Headline rule: marginally passed, and it must not be reported as a win.**
Over all 160, +0.225 [+0.018, +0.449] with 90/70 wins (56.3%) does clear the
plan's rule as literally written. Three reasons this is not a promotion:

  1. **It does not survive multiplicity.** This is the second N2 configuration
     tested against the same baseline on the same split. At Bonferroni m=2 the
     CI is [-0.006, +0.484] -- it includes zero. At m=3 (counting iteration 1's
     three iterations) [-0.016, +0.504]. The rule was written for one test, and
     this is not one test.
  2. **It is carried by a few windows.** The median gain is +0.053, the top 3
     of 160 windows contribute +0.109 of the +0.225 mean, and a 5% trimmed mean
     is +0.115. A mean that halves under trimming is a tail, not an effect.
  3. **It passes for the wrong reason.** The gain is k=2 (+0.506 [+0.217,
     +0.821], Bonferroni m=2 [+0.173, +0.872]) while the fix was built for k=3,
     where nothing moved. Reporting the pooled fix as validated would be
     claiming credit for an effect its stated mechanism cannot explain.

**Verdict for iteration 2 overall: N2 stays in "what does not work".** Run A
showed the escalation shape cannot be built because no available truth-free
gate finds the windows that pay (recall at or below chance; the jitter gate is
anti-correlated). Run B showed the k=3 loss is not a snapshot-budget problem.
The honest summary of the whole leg is unchanged from iteration 1 and now
better supported: closing the loop at the association step measurably improves
the trajectory (-0.42 to -0.49 deg, every configuration), pays ~+1.9 dB on the
6% of windows where proximity-based association actually fails, cannot find
those windows without truth, and is neutral-to-harmful at k=3.

If a later cycle returns to this, the two open leads in order of value are
(a) a truth-free "this track has been captured by a louder neighbour" detector
-- which Run A shows does not yet exist and would be a contribution by itself,
and (b) a k=3 mask whose ASSIGNMENT is contested rather than winner-take-all,
since Run B rules out the snapshot-count explanation. Neither is this
pre-registration.
