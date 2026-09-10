# Where the Hard Gate Fails: One Robust Weight for Linking and Counting Sources in Higher-Order Ambisonic De-rendering

Companion code and review trail for a paper submitted to ICASSP 2027. The submitted manuscript is
`paper/pdf/hoa_derenderer_v1_icassp2027.pdf`, four pages of content plus a references page.

## What it is

De-rendering a higher-order ambisonic (HOA) mixture means recovering each source's dry stem and its
trajectory over time. Between the per-frame direction estimates and the separator sits an
association step that decides which peak continues which track, and reference implementations
including ours use a hard angular gate. This repository removes that decision and reuses the angle
it fixed as the scale of a robust weight, the Cauchy M-estimator's IRLS weight
`alpha(d) = 1 / (1 + (d/c)^2)`, in two places: the association update, and an existence mass with
birth and death. Everything around the weight is a classical HOA pipeline, with narrowband MUSIC
direction estimation, beamforming and a separator.

## Headline results

Both uses were pre-registered on a held-out split of one production multitrack rendered to
fifth-order HOA.

| Result | Value |
|---|---|
| Association update, SI-SDR | +1.14 dB, at no added compute and no new hyperparameter |
| Counting accuracy, existence mass | 46.9% to 78.8%, gain survives blind counting |
| Pre-registered hypotheses that failed | 4 of 9, reported in full |

Two honest negatives sit alongside those numbers. The learned trajectory head underperforms
narrowband MUSIC at this corpus size. A textbook JPDA, implemented with Kalman state, innovation
covariance, a chi-square validation gate, Poisson clutter and detection probability, and read once
on the same held-out split, reaches an indistinguishable association gain, and non-inferiority of
our weight to JPDA at a 0.5 dB margin is not established. What the weight saves is therefore
machinery, not accuracy: one Cauchy-weighted step with no filter state, no validation gate, no
clutter model and no joint enumeration, at a per-window compute saving too small to matter.

## Repository layout

- `spatial/` — direction estimation, tracking and association, rendering, degradation, reverb.
- `model/` — the separator, the learned trajectory head, the association scorer, training loops.
- `tools/` — every experiment, ablation, report and figure script referenced by the paper.
- `tests/` — unit tests for the tracker invariants, direction estimation, rendering and conventions.
- `scripts/` — shell drivers that chain the tool invocations of a single experimental leg.
- `data/` — the synthetic scene generator and the split metadata; no audio is included.
- `docs/` — scope, conventions, data provenance, results, pre-registrations and the review trail.
- `paper/` — LaTeX source, bibliography, figures, every review ledger, and the
  compiled submission under `paper/pdf/`.
- `runs/` — the small result JSON and text outputs that back the numbers in the paper.

## How to run

Unit tests:

```
python3 -m pytest -q
```

The synthetic multi-production forest, which needs no licensed material:

```
python3 tools/synth_forest.py --n 60 --out runs/synth_forest.json
```

The held-out corpus evaluation has this shape:

```
python3 tools/b4_real_eval.py --n 160 --out runs/b4_test_system.json
```

The Ambisonic-DML corpus is licensed and is **not** included in this repository, so the corpus
evaluations cannot be re-run from here. Their outputs are committed under `runs/` so that every
number in the paper can be traced to the file it came from. The synthetic generator is fully
self-contained and can be re-run.

## Pre-registration and review trail

Every read of the held-out split was pre-registered before the read. The registrations are in
`docs/40_novelty/*_prereg.md`. The held-out split has been read four times and is now closed.

`docs/REVIEW_STATUS.md` is the single redemption table across all review rounds, and
`docs/30_results/NUMBERS.md` is the authority for every number. The review originals are the
`paper/REVIEW_*.md` ledgers.

## Companion repository

A companion submission takes the learned-set-prediction bet explicitly:
https://github.com/paiiek/hoa_derenderer_v2

## Citation

```bibtex
@misc{paik2026robustweight,
  author = {Seungryeol Paik},
  title  = {One Robust Weight for Linking and Counting Sources in Higher-Order Ambisonic De-rendering},
  year   = {2026},
  note   = {Submitted to ICASSP 2027}
}
```

## Acknowledgement

This work was supported by the InnoCORE program of the Ministry of Science and ICT
(AI Meta-Scientist, N10260110). Affiliations: KAIST InnoCORE AI Meta-Scientist, Korea Advanced Institute
of Science and Technology (KAIST); Department of Intelligence and Information, Seoul National
University (SNU).

License: to be decided by the author; all rights reserved until then.
