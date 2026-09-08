# N3 -- a tiny learned association scorer (`softlearn`)

Status: **PROMOTABLE** by the decision rule of
`docs/40_novelty/PLAN_NOVELTY_2026-08-28.md`. val only; test not read.

## The question

The paper carries one negative and one positive result that point the same way.
The negative: a 14.6M-parameter learned trajectory head loses 5.16 dB to
narrowband MUSIC plus a hand-written association step. The positive: replacing
the hard 20-degree association gate with the Cauchy weight
alpha(d) = 1/(1+(d/c)^2) is worth +0.55 dB on val (+1.21 on test). Read
together they suggest a thesis rather than a lever: *learning belongs in the
association step, not in the front end*. Direction finding is a well-posed
estimation problem that MUSIC already solves; association is a decision under
uncertainty, and there the shipped curve is a guess.

N3 tests exactly that. Keep the entire classical pipeline, keep the Hungarian
assignment hard, and learn ONLY the scalar update weight alpha for the assigned
(track, peak) pair -- 161 parameters against the dead head's 14.6M.

## Design

`model/assoc_scorer.py`. A 2-layer MLP (8 -> 16 -> 1, tanh, **161 parameters**)
that does not predict alpha directly but a **logit residual on the Cauchy
weight**:

    alpha = sigmoid( logit(alpha_cauchy(d)) + 2 * f(x) )

with the output layer zero-initialised. Two consequences, both deliberate. An
untrained scorer reproduces `spatial.tracking._link_soft` *exactly* -- pinned by
`tests/test_assoc_scorer.py` to < 1e-4 deg over four seeded scenes, and measured
end to end on val below -- so training starts from the shipped arm rather than
from noise. And "the residual is zero" stays a reachable answer: the learned arm
can only differ from Cauchy by what the residual buys, so a null result would
have shown up as one.

Features, all bounded and none truth-derived (so the scorer runs at test time
exactly as it trained):

| # | feature | why it is there |
|---|---|---|
| 0 | `d / c` | distance to the assigned peak, in gate units |
| 1 | `alpha_cauchy(d)` | what the shipped curve would have said |
| 2 | `log1p(score_j)/5` | MUSIC pseudo-spectrum height of that peak |
| 3 | `score_j / sum_j score_j` | its height relative to the frame's other peaks |
| 4 | `d_other / c` | distance from the peak to the NEAREST OTHER track |
| 5 | `alpha_prev` | the weight this track took last frame |
| 6 | `motion / c` | how far this track moved last frame |
| 7 | `k - 2` | source count |

Features 2 and 3 are the evidence the fixed curve throws away: MUSIC already
knows how confident it is in a peak, and alpha(d) is blind to it. The scored
front end is `spatial.doa.narrowband_music_peaks_scored` (added for the N1 leg),
reached through the thin `spatial/doa_scored.py` shim, which carries a local
fallback copy in case that twin moves; a test pins whichever is in force against
the unmodified `narrowband_music_peaks`.

The update rule is `_link_soft`'s, unchanged: same first-frame initialisation,
same Hungarian assignment, same spherical interpolation, same antipodal guard.
Only the step size differs.

## Training

`tools/dump_assoc_train.py` -> `tools/train_assoc_scorer.py`. **TRAIN split
only**, 400 session-mixed windows (draw seed 1234, deliberately not the
evaluation seed 0), k in {2,3}, authored levels, cone 30 deg, k_sub 3, true k --
the same construction as the evaluation, with the side swapped. No separator is
involved: the dump stores per-frame MUSIC peaks with their scores and the
reference trajectory read from each source's isolated render, interpolated onto
the frame grid on the sphere.

The loss is trajectory-supervised and teacher-free. The linker is unrolled
through the whole window with the learned alpha; the resulting tracks are
matched to the references with one Hungarian assignment per window (scoring is
permutation-invariant, so the labelling the linker happens to pick must not be
charged); the loss is the mean angular error of the matched tracks, in degrees.
Gradients reach the parameters only through alpha -- the assignment is computed
on detached positions and is not differentiated, so association identity stays a
hard classical decision and only the CONFIDENCE in it is learned. Adam, lr 1e-2,
16 windows per step, early stop (patience 8) on a held-out 60 of the 400 TRAIN
windows. **val was never read for training or model selection.**

    340 train / 60 held-out windows
    scorer parameters: 161
    cauchy baseline: train 10.478 deg  heldout 10.210 deg
    epoch   1  train 10.254  heldout  9.880 *
    epoch   3  train  9.932  heldout  9.198 *
    epoch  18  train  9.789  heldout  8.043 *
    epoch  24  train  9.517  heldout  7.716 *
    epoch  32  train  9.489  heldout  7.608 *   <- selected
    epoch  40  train  9.331  heldout  7.654      early stop
    best heldout 7.608 deg vs cauchy 10.210 deg

Held-out TRAIN trajectory error falls 10.21 -> 7.61 deg (-25%). That number is
optimistic as a point estimate -- it is the minimum of a noisy 40-epoch curve
over only 60 windows -- which is why nothing is claimed from it; it exists to
justify spending a val run. Full log: `runs/assoc_scorer/train_log.json`.

## What the scorer learned

alpha as a function of distance, holding the other features at typical values
(peak score 25, relative score 0.5, `d_other` 60 deg, previous alpha 0.5, motion
5 deg, k=2), against the Cauchy curve it replaces:

| d (deg) | Cauchy | learned | weak peak | strong peak | contested (`d_other`=5 deg) |
|---|---|---|---|---|---|
| 2 | 0.990 | 0.889 | 0.754 | 0.925 | 0.732 |
| 5 | 0.941 | 0.615 | 0.357 | 0.726 | 0.403 |
| 10 | 0.800 | 0.457 | 0.191 | 0.620 | 0.319 |
| 20 | 0.500 | 0.687 | 0.273 | 0.828 | 0.325 |
| 40 | 0.200 | 0.949 | 0.863 | 0.953 | 0.099 |
| 80 | 0.059 | 0.908 | 0.907 | 0.870 | 0.006 |
| 160 | 0.015 | 0.093 | 0.066 | 0.073 | 0.000 |

The learned policy is not a re-scaled Cauchy; it is a different shape and a
different variable. Near the track it smooths HARDER than Cauchy (0.46 vs 0.80
at 10 deg): small displacements are read as estimator noise, not as motion. Far
from the track it does the opposite of the gate and FOLLOWS the peak (0.95 at 40
deg, where Cauchy says 0.20) -- unless the assignment is contested, and then it
refuses (0.10 at 40 deg when another track is 5 deg from the same peak). And it
distrusts weak peaks at every distance. In one sentence: *distance is not
evidence that an association is wrong; contention and a weak peak are.* That is
a statement the hand-written curve structurally cannot make, because neither
variable is in it.

## val results

Run (background, cuda:0, threads pinned to 4):

    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 -u tools/b4_real_eval.py \
      --joint runs/joint_real_ft/last.pt --mixing session --levels authored \
      --classic-spec nbmusic --n 160 --side val --device cuda:0 \
      --classic-tracker softlearn --out runs/b4_val_nov_softlearn.json

Report `tools/nov_softlearn_report.py` (paired, 10^4 percentile bootstrap,
seed 0):

| arm | SI-SDR mean | median | classic_deg mean | median |
|---|---|---|---|---|
| hard20 (`b4_val_nbmusic_dis.json`) | +7.149 | +8.280 | 8.439 | 4.932 |
| soft (`b4_val_soft_all.json`) | +7.694 | +8.287 | 5.391 | 4.782 |
| **softlearn** (`b4_val_nov_softlearn.json`) | **+7.965** | **+8.761** | **5.174** | **4.643** |

| paired | SI-SDR mean [95% CI] | median | wins/losses | angle mean [95% CI] |
|---|---|---|---|---|
| softlearn - soft | **+0.271 [+0.075, +0.490] dB** | +0.015 | **95/65 (59.4%)** | -0.217 [-0.330, -0.119] deg |
| softlearn - hard20 | +0.816 [+0.460, +1.179] dB | +0.046 | 108/52 (67.5%) | -3.265 [-4.612, -2.042] deg |

**Decision rule: passed.** Against the relevant baseline (shipped soft) the
paired-mean CI lower bound is +0.075 > 0 and sign wins are 59.4% > 50%.

The trajectory metric the scorer was actually trained on moves in the same
direction and more decisively: -0.217 deg paired [-0.330, -0.119], better on
107 windows and worse on 52. A separation delta with no angular delta behind it
would have been noise; this one has a mechanism.

By source count: k=2 (n=91) +0.371 dB, k=3 (n=69) +0.138 dB. The angular gain is
the other way round (-0.101 vs -0.368 deg), so the three-source scenes get the
larger trajectory repair and the smaller separation payoff -- consistent with
the cone-limited k=3 regime the paper already reports, where a fixed trajectory
error costs less than the missing source does.

### Null control (this leg's most important run)

`softlearn` reaches the linker through its own module (`tools/softlearn_arm.py`),
which re-implements the NaN fill and the control-grid interpolation that
`classic_tracks` performs for every other arm. If that re-implementation
differed anywhere, the delta above would be an artefact of the code path rather
than of the learned alpha. So a scorer with a **zero residual** -- which IS the
Cauchy weight -- was run over the identical val draw:

    --classic-tracker softlearn --assoc-ckpt runs/assoc_scorer_zero/last.pt
    -> runs/b4_val_nov_softlearn_zero.json

    softlearn(zero residual) - soft:
        SI-SDR paired mean -0.000 [-0.000, +0.000] dB
        max |SI-SDR difference| over the 160 windows: 9.5e-07 dB
        max |angle difference|:                       2.5e-09 deg

The two code paths are numerically the same arm. Every dB of the +0.271 is the
learned alpha.

### Robustness of the +0.271 dB

The mean is tail-carried and this must not be hidden: the median window delta is
+0.015 dB, 48.8% of windows move by less than 0.1 dB, and the largest single
window contributes +11.2 dB.

| check | value |
|---|---|
| paired mean | +0.271 dB [+0.075, +0.490] |
| 10% trimmed mean | +0.117 dB |
| mean with the single largest window dropped | +0.202 dB [+0.042, +0.362] |
| sign test (95/65) | p = 0.022 |
| Wilcoxon signed-rank | p = 0.028 |

The effect survives dropping the outlier and survives two rank-based tests that
do not see the tail at all, so it is not one lucky window -- but it is a small,
diffuse effect on top of the soft linker, roughly half the size of what soft
itself bought over the hard gate. Corrected for the five directions of this
novelty leg the interval still excludes zero, if narrowly:
Bonferroni(m=5) CI **[+0.018, +0.576] dB**.

## Honest verdict

The thesis survives its first real test. 161 parameters placed in the
association step buy a measurable, mechanism-backed improvement on the tuning
split over a hand-written curve that a 14.6M-parameter front-end head could not
beat at all -- and the learned policy is legible: it keys on peak strength and
on assignment contention, two variables the fixed curve does not contain.

What this is NOT. It is not a test-split result: nothing here may be read as a
system number until a pre-registration is written and test is read once. It is
not a large effect -- +0.27 dB, median +0.015, and it needs the tail to reach
its mean. It is not evidence that scaling the scorer would help; the opposite
prediction (that the value is in WHERE the parameters go, not how many) is
untested. And the held-out TRAIN number (-25% angular error) is inflated by
early-stopping selection on 60 windows and should not be quoted.

The honest summary for the paper: on the tuning split, learning the association
weight beats the hand-written robust weight by a small but reliable margin,
while learning the front end loses to the classical one by 5.16 dB. That
asymmetry is the contribution, and it is worth pre-registering.

## Files

* `model/assoc_scorer.py` -- the scorer, the differentiable unroll, the linker
* `spatial/doa_scored.py` -- shim onto the scored narrowband-MUSIC front end
* `tools/dump_assoc_train.py` -- TRAIN-split window dump
* `tools/train_assoc_scorer.py` -- trajectory-supervised training
* `tools/softlearn_arm.py` -- the `softlearn` classical arm
* `tools/nov_softlearn_report.py` -- the paired report above
* `tests/test_assoc_scorer.py` -- parity, negative control, size, front-end pin
* runs: `assoc_train_dump.npz`, `assoc_scorer/`, `assoc_scorer_zero/`,
  `b4_val_nov_softlearn.json`, `b4_val_nov_softlearn_zero.json`

---

# Iteration 2 -- seeds, feature ablation, and the N5 stack

**Rules written before any of the runs below were launched** (2026-08-28).

1. **Seed robustness.** Retrain with seeds 1 and 2 -- same 400-window dump, same
   340/60 split, same early stopping -- and run val for each. The claim
   "learning the association weight beats the hand-written weight" survives only
   if **3/3 seeds give a positive paired mean vs soft**. If 2/3, the effect is
   reported as seed-dependent and the headline becomes the 3-seed mean with its
   spread. If 1/3 or fewer, N3 moves to "What does not work".
2. **Feature ablation.** Two more scorers, seed 0, identical in every respect
   except that one may not see the contention feature (`d_other`, index 4) and
   the other may not see the two MUSIC peak-score features (indices 2, 3). The
   mechanism paragraph above claims the gain comes from contention and peak
   strength rather than from distance. That claim stands only if **removing
   either feature group costs most of the gain vs soft**. If an ablated scorer
   keeps the full gain, the mechanism paragraph is wrong and gets rewritten to
   say the scorer is simply a better-shaped function of distance.
3. **Stack with N5.** `softlearnglobal` = the learned causal forward pass, then
   agent-N2's offline global robust IRLS fit (`lam=4`, their val-best). The two
   legs are orthogonal in principle -- a learned per-frame weight in a CAUSAL
   pass versus an OFFLINE re-fit of the whole window. **Additive** if the stack
   beats BOTH `softlearn` and `softglobal(lam=4)` with a positive CI lower
   bound; **overlapping** if it lands at or below the better of the two, which
   would mean both legs are repairing the same errors.

All runs: val only, n=160, seed 0, session mixing, authored levels, nbmusic,
cuda:0, threads pinned. test is not read.

## 1. Seed robustness -- 3/3 positive

Three scorers, seeds 0/1/2, identical data and identical held-out split
(`--split-seed 0`, fixed after the first attempt confounded the seed with the
split; the Cauchy baseline prints the same 10.210 deg in all three logs, which is
the check that the split really is fixed). Seed changes the initialisation of
`fc1` and the batch order only.

| seed | held-out TRAIN (deg) | val vs soft, SI-SDR [95% CI] | median | sign wins | val vs soft, angle |
|---|---|---|---|---|---|
| 0 | 7.608 | +0.271 [+0.075, +0.490] | +0.015 | 95/65 (59.4%) | -0.217 [-0.330, -0.119] |
| 1 | 8.067 | +0.329 [+0.146, +0.538] | +0.009 | 84/76 (52.5%) | -0.138 [-0.261, -0.030] |
| 2 | 7.363 | +0.349 [+0.104, +0.624] | +0.008 | 89/71 (55.6%) | -0.206 [-0.328, -0.098] |

**3/3 seeds positive**, all three CIs excluding zero, all three angular deltas
negative and excluding zero; mean of the paired means **+0.316 dB**. Averaged
window-by-window over the three seeds: +0.316 [+0.129, +0.518] dB, 91/69 wins.
Seed 0 -- the one iteration 1 reported -- is the *weakest* of the three on
SI-SDR, so the original number was not a lucky draw.

The honest caveat is the sign-win margin: 52.5% for seed 1 is barely above the
50% the decision rule asks for, and the medians (+0.008 to +0.015 dB) confirm
what iteration 1 already said -- this is a tail effect, reliable in the mean and
nearly invisible in the typical window.

## 2. Feature ablation -- the mechanism claim holds

Same seed, same data, same 161 parameters, same Cauchy base; the only difference
is that the named features are zeroed before the MLP sees them.

| scorer | held-out TRAIN (deg) | val vs soft [95% CI] | sign wins | % of the full gain retained |
|---|---|---|---|---|
| full (8 features) | 7.608 | **+0.271 [+0.075, +0.490]** | 95/65 (59.4%) | 100% |
| no contention (`d_other`) | 9.507 | +0.041 [-0.104, +0.226] | 95/65 (59.4%) | **15%** |
| no peak score (feat 2, 3) | 9.555 | +0.073 [-0.044, +0.246] | 73/87 (45.6%) | **27%** |

Removing either feature group destroys the effect: both ablated CIs include
zero, the no-peak-score scorer loses the sign test outright (45.6%), and both
angular deltas collapse to nothing (-0.018 and +0.009 deg, vs -0.217 for the
full scorer). The same ordering appears in training, before val was touched:
held-out TRAIN error recovers only 0.70 and 0.66 deg of the full scorer's 2.60
deg improvement over Cauchy.

By the rule stated above, **the mechanism paragraph stands**. The gain is not a
better-shaped function of distance -- distance is feature 0 and both ablated
scorers still have it, along with the Cauchy base itself. It comes from the two
things the hand-written weight cannot see: whether another track is contesting
this peak, and whether MUSIC actually believes in it.

## 3. Stack with N5 -- OVERLAPPING, not additive

`softlearnglobal` = the learned causal forward pass, then agent-N2's offline
global robust IRLS fit. `model.assoc_scorer.global_refine_from_seed` reuses N2's
`_assign_measurements` and `_irls_smooth_track` unchanged and repeats only their
outer loop, pinned bit-exactly against `link_frames_soft_global` by
`tests/test_assoc_scorer.py::test_global_refine_matches_soft_global`.

Run at three lam values. agent-N2's bracket puts the N5 optimum on a **plateau
at lam=8-16** (lam=4 was still on the way up), so lam=16 is the comparison that
matters; lam=4 and 8 are kept because they were already run and because the
conclusion has to be shown to be lam-independent, not read off one point.

| arm | vs soft [95% CI] | vs softlearn | vs softglobal at the same lam | windows that differ |
|---|---|---|---|---|
| softglobal lam=4 | +0.304 [+0.175, +0.439] | -- | -- | -- |
| **softlearnglobal lam=4** | +0.417 [+0.211, +0.644] | +0.146 [+0.009, +0.281] | **+0.113 [-0.048, +0.319]** | 27/160 |
| softglobal lam=8 | +0.389 [+0.248, +0.541] | -- | -- | -- |
| **softlearnglobal lam=8** | +0.481 [+0.268, +0.712] | +0.210 [+0.073, +0.347] | **+0.092 [-0.064, +0.289]** | 24/160 |
| softglobal lam=16 | +0.394 [+0.229, +0.563] | -- | -- | -- |
| **softlearnglobal lam=16** | +0.531 [+0.314, +0.766] | +0.260 [+0.129, +0.400] | **+0.137 [-0.033, +0.347]** | 26/160 |

The stack beats `softlearn`, but it does **not** beat `softglobal` at ANY of the
three lam values: every CI includes zero, including at the lam=16 plateau
(+0.137 [-0.033, +0.347]). The decisive number is not the CI though -- it is how
little the two arms differ at all. At every lam only about **25 of 160 windows**
move by any amount, the median delta is exactly +0.000 dB, and the paired
angular difference is -0.005, -0.006 and +0.007 deg respectively -- at lam=16 the
stack's trajectories are, if anything, marginally WORSE than plain `softglobal`'s.
The offline global fit re-assigns the peaks and re-smooths the whole window from
its own seed, and in doing so it *erases* almost everything the learned causal
pass did.

By the pre-registered rule this is **overlapping, not additive**: the two legs
repair the same errors, and N5's offline fit subsumes N3's learned weight. The
apparent +0.146 / +0.210 over `softlearn` is the global fit's own contribution
arriving, not a stack bonus.

That is a real result rather than a disappointment: it says the gain N3
identified is *reachable without learning at all*, once the causal constraint is
dropped. N3's remaining claim is therefore narrower and should be stated that
way -- learning helps **within a causal, online linker**, which is the setting
where the offline re-fit is unavailable.

Two facts from the N5 leg sharpen this rather than soften it. Their bracket puts
the optimum on a plateau (lam=8: +0.389, lam=16: +0.394 -- the same number
within noise), so the stack was tested at the best setting N5 has, not a
handicapped one. And at that optimum **the robust data term is a null** -- their
quadratic control matches it -- so what the offline fit contributes is
*smoothness*, with neither a robust loss nor a learned weight doing any work.
A trajectory prior that plain quadratic smoothing already supplies is not
something a 161-parameter scorer can add to.

## 4. Pre-registration draft (NOT run)

**Parameter count and exact features.** The scorer is `model.assoc_scorer.
AssocScorer(hidden=16, out_scale=2.0)`: `Linear(8,16)` -> `tanh` ->
`Linear(16,1)`, **161 parameters** (8x16+16 = 144, plus 16+1 = 17), read as a
logit residual on the Cauchy weight, alpha = sigmoid(logit(alpha_cauchy(d)) +
2 f(x)). The eight inputs, in order, are: (0) `d/c`, the angular distance from
the track to its Hungarian-assigned peak in units of the 20-degree gate; (1)
`alpha_cauchy(d) = 1/(1+(d/c)^2)`, which is also the base of the residual; (2)
`log1p(s_j)/5`, the band-averaged median-normalised MUSIC pseudo-spectrum height
of that peak; (3) `s_j / sum_j' s_j'`, its share of the frame's total peak
height; (4) `d_other/c`, the distance from that peak to the nearest OTHER track;
(5) the alpha this track took in the previous frame; (6) the angular distance
this track moved in the previous frame, in gate units; (7) `k-2`. Features 0, 4
and 6 are clipped at 9 gate units. No feature is derived from truth, so the arm
runs identically at training and at test time.

**Draft pre-registration, for a future single test read -- not executed here:**

> *Hypothesis.* On the held-out test split, replacing the fixed Cauchy update
> weight of the causal soft linker with the 161-parameter learned association
> scorer improves separation of the classical arm.
> *Arm.* `--classic-tracker softlearn --assoc-ckpt runs/assoc_scorer/last.pt`
> (seed 0, trained on TRAIN windows only, frozen before the test read), against
> the shipped `soft` arm, `--side test --n 160 --seed 0 --mixing session
> --levels authored --classic-spec nbmusic`; one read, no re-fitting.
> *Statistic.* Paired per-window SI-SDR difference of `classic_cond`, reported
> as the mean with a 10^4-sample percentile bootstrap CI (seed 0) and a sign
> test; pre-declared success is a CI lower bound above zero. `classic_deg` is
> reported alongside as the trained-for quantity. The three-seed val spread
> (+0.271/+0.329/+0.349 dB) is the pre-stated expectation, so a test delta far
> outside it is itself reportable.

## Iteration-2 verdict

The core claim survived every check that could have killed it: three seeds all
positive, and an ablation that pins the effect on exactly the two variables the
mechanism story named. What did NOT survive is the hope that N3 and N5 compose
-- the offline global fit reaches the same place on its own and overwrites the
learned pass almost exactly. The defensible claim from this leg is therefore:
*within a causal linker, a 161-parameter scorer beats the hand-written robust
weight; drop the causal constraint and a classical offline fit gets there
without learning.* Both halves belong in the paper.
