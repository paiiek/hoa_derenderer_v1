# H — textbook PDA and JPDA on the held-out split (PRE-REGISTRATION)

Written **before** any held-out run. Committed intent; the result document
`H_pda_jpda_result.md` reports against this and nothing else. The read happens
**once**, and only after the author's explicit go.

## Amendment 2026-09-08 (before the read; nothing has been read)

Two defects in the first version of this document, found while wiring the
read-out and fixed here rather than after the fact.

**1. Pairing was under-specified, and one comparison was impossible.** The
first version said the two new held-out runs would "pair with the already-read
soft and hard rows" without naming the files, and `tools/pda_true_report.py`
only knew the tuning-split names. The held-out split has **no** PDA-shaped,
JPDA-shaped, or standalone soft-association run — Table 2 is the tuning split
(X21/X25). The soft and hard arms exist there only inside the two headline
JSONs of the pre-registered 2026-08 read:

| held-out arm | file | field |
|---|---|---|
| soft Cauchy linker, known k, **before** escalation | `runs/b4_test_system.json` | `classic_cond` |
| hard 20 deg gate, known k | `runs/b4_test_esc.json` | `classic_cond` |

This is the same pair X1, X2 and X33 are re-aggregated from, at the same setting
as the commands below (session mixing, authored levels, nbmusic,
`runs/joint_real_ft/last.pt`, n = 160, seed 0); the identification is the
ledger's, recorded in `paper/SKELETON_v2.md` ("이미 읽힌 기준") and
`tools/nov_test_report.py`. `classic_esc` in the system file is soft **plus**
escalation and is not used: the PDA/JPDA arms have no escalation stage, so
`classic_cond` against `classic_cond` is the like-for-like quantity.
`tools/pda_true_report.py --side test` now hard-codes exactly these names and
pairs by `(ids, offset)`. Both files are already read; pairing with them is
re-aggregation, not a second read.

**2. H6e could not be tested on the held-out split.** "Both true filters beat
their shaped proxies" needs the shaped arms on the same windows, and they do not
exist there; running them would mean two more held-out arms, which this
registration forbids. H6e is therefore **re-scoped to the tuning split, where it
is already measured** (+4.16 dB and +1.77 dB, `H_pda_jpda_tune.md`), and is
struck from the held-out family. The held-out family is **H6a–H6d only**, four
hypotheses, so the correction there is **Bonferroni m = 4** — the multiplicity
of the family actually being read. The tuning-split table keeps m = 9 (the seven
of X25 plus these two arms), because that is the family it belongs to.

Everything else is unchanged: same frozen parameters, same commands, same
margin, one read.

## Why

Table 2 carries a "PDA-shaped" and a "JPDA-shaped" arm, and §3 says plainly what
they are not: an alpha-weighted multi-measurement update carrying "no Kalman
state, innovation covariance, clutter density, p_D or gate". The paper therefore
refuses to read anything about PDA or JPDA proper off them, and the GPT review of
2026-09-07 (R1) asked for the real filters. They now exist
(`spatial/tracking.py::link_frames_pda`, `tests/test_tracking_pda_true.py`), they
are tuned on the tuning split (`H_pda_jpda_tune.md`), and this document fixes the
single held-out comparison before it is run.

## What is under test

The soft Cauchy linker against **textbook** PDA (Bar-Shalom & Tse 1975) and
**textbook** JPDA (Fortmann, Bar-Shalom & Scheffe 1983): per-track Kalman state
on a constant-velocity model, innovation covariance S = H P H' + R, chi-square
validation gate at P_G, parametric Poisson clutter density lambda, detection
probability p_D, association probabilities beta (JPDA: enumerated feasible joint
events, tracks and measurements one-to-one), state update from the beta-weighted
combined innovation with the spread-of-innovations covariance term.

These are **association** baselines. k is given, tracks are born once on the
first frame with finite peaks and never die — exactly what every other Table 2
arm does — so counting is not part of this comparison and no claim about
counting may be read off it. All arms consume the identical narrowband-MUSIC
peaks; the linker is the only difference.

## Frozen parameters

Chosen on the tuning split by **angular error alone**, never SI-SDR
(`docs/40_novelty/H_pda_jpda_tune.md`, `tools/nov_pdajpda_tune.py`). Frozen here:

| arm | q (deg²/frame³) | r (deg) | P_G | lambda (per deg²) | p_D |
|---|---|---|---|---|---|
| true PDA  | 0.03 | 5  | 0.99  | 1e-3 | 0.99 |
| true JPDA | 1    | 10 | 0.999 | 1e-4 | 0.9  |

Nothing else may be adjusted. The soft arm keeps c = 20 deg and the hard arm its
20 deg gate, both inherited from the paper.

## The single held-out read — exact commands

Two runs, one per arm, at the shipped held-out setting (n = 160, seed 0, session
mixing, authored levels, nbmusic front end, `runs/joint_real_ft/last.pt`,
known k in {2,3}). They pair by `(ids, offset)` with the already-read soft and
hard rows; no other run is issued.

    flock /home/seung/.gpu0.lock ~/bin/oomguard -m 8G -H 7G -n 15 -- \
      env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      CUDA_VISIBLE_DEVICES=0 python3 -u tools/b4_real_eval.py \
      --joint runs/joint_real_ft/last.pt --mixing session --levels authored \
      --classic-spec nbmusic --n 160 --side test --seed 0 --device cuda:0 \
      --classic-tracker truepda \
      --pda-q 0.03 --pda-r 5 --pda-gate 0.99 --pda-clutter 1e-3 --pda-pd 0.99 \
      --out runs/b4_test_truepda.json

    (the same, with --classic-tracker truejpda
     --pda-q 1 --pda-r 10 --pda-gate 0.999 --pda-clutter 1e-4 --pda-pd 0.9
     --out runs/b4_test_truejpda.json)

Then, re-aggregation only, no further evaluation:

    python3 tools/pda_true_report.py --side test

which pairs the two new JSONs by `(ids, offset)` with `classic_cond` of
`runs/b4_test_system.json` (soft) and `runs/b4_test_esc.json` (hard 20 deg), both
already read, and applies the same bootstrap at m = 4.

Expected wall clock: about 8 minutes per arm at 2.9–4.0 s per window (X40),
so **under 20 minutes for the whole read**, one RTX 2080 Ti.

## Statistic

Paired per-window difference of the classical arm's SI-SDR (`classic_cond`),
10^4 percentile bootstrap over windows, seed 0, 95 % CI — the repo's `boot`.
Sign counts and paired angular error reported alongside. Multiplicity: the
held-out family is **H6a–H6d, so m = 4** (see the amendment); every interval in
the result document is reported both uncorrected and at alpha = 0.05/4. The
tuning-split table in `H_pda_jpda_tune.md` keeps m = 9, its own family (the
seven of X25 plus these two arms).

## What the tuning split already says, before the read

Stated here so no outcome can be reframed afterwards
(`H_pda_jpda_tune.md`, tuning split, n = 160):

* soft − true JPDA = **−0.02 dB** [−0.20, +0.15], sign 75/85, and the tuned JPDA
  is **better in angle** by 0.22 deg [+0.16, +0.28]. On the tuning split the
  soft weight does **not** beat textbook JPDA; the two are tied in SI-SDR.
* soft − true PDA = +0.56 dB [+0.13, +1.01], which does not survive Bonferroni.
* Both true filters beat their shaped proxies by a wide margin (+4.16 and
  +1.77 dB).

The expected held-out outcome is therefore a **tie against JPDA**, and the
hypotheses are written for that, not against it.

## Hypothesis family — four on the held-out split, no primary endpoint

* **H6a** soft is **non-inferior** to true JPDA at a margin of delta = 0.5 dB:
  Bonferroni CI lower bound on soft − true JPDA > −0.5.
* **H6b** soft is non-inferior to true PDA at the same delta = 0.5 dB.
* **H6c** soft − true PDA > 0 (superiority), Bonferroni CI lower bound > 0.
* **H6d** soft − true JPDA > 0 (superiority), Bonferroni CI lower bound > 0.
  **Pre-stated as expected to FAIL** on the tuning-split evidence above; it is
  registered so the failure is on the record rather than omitted.
* **H6e** both true filters beat their shaped Table 2 proxies. **Tuning split
  only** — the shaped arms were never run on the held-out split and will not be
  (amendment 2026-09-08). Already measured and PASSED there: true PDA −
  PDA-shaped +4.16 [+3.49, +4.86], true JPDA − JPDA-shaped +1.77 [+1.29, +2.28].
  It is not part of the held-out family and not part of its m.

delta = 0.5 dB is set as roughly half the paper's held-out association gain
(+1.21 dB, X1): a shortfall smaller than that would not change any sentence in
the paper, a larger one would.

## Outcomes, pre-committed

* **Non-inferiority holds (H6a/H6b), superiority fails (H6c/H6d)** — the
  expected outcome. Table 2 gains two rows, "PDA (Bar-Shalom & Tse 1975)" and
  "JPDA (Fortmann et al. 1983)", §3's disclaimer about the shaped arms is
  replaced by the measured comparison, and the claim is written in these words:
  the soft weight **matches** textbook JPDA within 0.5 dB while carrying no
  Kalman state, no gate, no clutter model and no joint enumeration. The
  contribution becomes cost and simplicity at equal accuracy, not accuracy. The
  abstract and §1 are edited accordingly.
* **Superiority also holds**: reported as measured, with the interval, and the
  existing framing stands.
* **Either true filter beats the soft linker** (Bonferroni CI upper bound < 0 on
  SI-SDR): reported as such, in the abstract, and the association headline is
  re-scoped to "a classical filter does this better; ours is the cheap
  approximation". Written down here so it cannot be reframed after the read.
* **Non-inferiority fails at 0.5 dB**: the soft linker is reported as worse than
  the true filter by the measured amount, and the corresponding claim comes out
  of the paper.
* H6e is settled on the tuning split and no held-out outcome can change it.

Every outcome is reported whatever it says. A failure is a failure.

## Discipline

* The held-out split is read **once**, for these two runs only.
* No parameter is re-tuned after the read, and no third arm is added.
* If a run crashes before completing 160 windows, the incident is logged in the
  result document and the run is repeated with the identical command; a
  completed read is never repeated.

## Deliverables

`spatial/tracking.py::link_frames_pda`, `tests/test_tracking_pda_true.py`,
`tools/nov_pdajpda_tune.py`, `tools/pda_true_report.py`, `scripts/h_pda_jpda.sh`,
`docs/40_novelty/H_pda_jpda_tune.md`, and after the read
`docs/40_novelty/H_pda_jpda_result.md`. `paper/main.tex` is not touched until
the result document exists.
