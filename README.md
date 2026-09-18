# The Hard Gate Fails in Bursts: Pricing Soft Association in Higher-Order Ambisonic De-rendering

Companion code and review trail for a paper submitted to ICASSP 2027.

> Manuscript: [`paper/pdf/hoa_derenderer_v1_icassp2027.pdf`](paper/pdf/hoa_derenderer_v1_icassp2027.pdf)
> (four pages of content plus a references page).
> Every number: [`docs/30_results/NUMBERS.md`](docs/30_results/NUMBERS.md).
> Companion submission: [hoa_derenderer_v2](https://github.com/paiiek/hoa_derenderer_v2).

De-rendering a higher-order ambisonic (HOA) mixture means recovering each source's dry stem and its
trajectory. Between the per-frame direction estimates and the separator sits an association step
that decides which peak continues which track, and reference implementations — ours included — use
a **hard angular gate**. That gate rarely fails, but when it fails it fails in bursts. This work
removes the decision and reuses the angle it fixed as the scale of a robust weight, the Cauchy
M-estimator's IRLS weight `alpha(d) = 1 / (1 + (d/c)^2)`, in two places: the association update,
and an existence mass with birth and death. Everything else is a classical pipeline — narrowband
MUSIC, beamforming, a separator.

---

## What it buys

Both uses were pre-registered on a held-out split of one production multitrack rendered to
fifth-order HOA, read and then closed.

| | result |
|---|---|
| **Association update** | **+1.14 dB** SI-SDR \[+0.62, +1.68], no added compute, no new hyperparameter |
| **Counting, existence mass** | **46.9 % to 78.8 %** \[71.8, 84.4]; the gain survives blind counting |
| **Registered hypotheses that failed** | **4 of 9**, reported in full |

<p align="center">
  <img src="paper/figures/fig_window_delta.png" width="560"
       alt="Per-window SI-SDR difference, system minus hard gate, held out"><br>
  <sub>Per-window SI-SDR, system &minus; hard gate, held out (<i>n</i> = 160), sorted; positive
  means the soft form is better, dashed line is the median. Most windows are a tie: the price is
  paid in the tail.</sub>
</p>

## What it does not buy

Two negatives sit next to those numbers, and the paper leads with them rather than burying them.

- **The learned trajectory head loses to narrowband MUSIC** at this corpus size.
- **A textbook JPDA ties it.** Implemented with Kalman state, innovation covariance, a chi-square
  validation gate, Poisson clutter and detection probability, read once on the same held-out split,
  it reaches an indistinguishable association gain. Non-inferiority of our weight to JPDA at a
  0.5 dB margin is **not** established.

So what the weight saves is **machinery, not accuracy**: one Cauchy-weighted step, no filter state,
no validation gate, no clutter model, no joint enumeration — at a per-window compute saving too
small to matter. Where a gate rarely fails, replacing it gains nothing; count the bursts first.

---

## Repository layout

| directory | contents |
|---|---|
| `spatial/` | direction estimation, tracking and association, rendering, degradation, reverb |
| `model/` | the separator, the learned trajectory head, the association scorer, training loops |
| `tools/` | every experiment, ablation, report and figure script referenced by the paper |
| `tests/` | unit tests for the tracker invariants, direction estimation, rendering, conventions |
| `scripts/` | shell drivers chaining the tool invocations of a single experimental leg |
| `data/` | the synthetic scene generator and the split metadata; no audio |
| `docs/` | scope, conventions, provenance, results, pre-registrations, the review trail |
| `paper/` | LaTeX source, bibliography, figures, review ledgers, and the build under `paper/pdf/` |
| `runs/` | the result JSON and text outputs backing every number in the paper |

## Running it

```bash
python3 -m pytest -q                                              # unit tests
python3 tools/synth_forest.py --n 60 --out runs/synth_forest.json # synthetic forest, no licence needed
python3 tools/b4_real_eval.py --n 160 --out runs/b4_test_system.json   # corpus evaluation, shape only
```

The Ambisonic-DML corpus is licensed and **not** included here, so the corpus evaluations cannot be
re-run from this repository. Their outputs are committed under `runs/`, so every number in the paper
traces to the file it came from. The synthetic generator is self-contained and does re-run.

<details>
<summary><b>Pre-registration and review trail</b></summary>

Every read of the held-out split was pre-registered before the read; the registrations are in
`docs/40_novelty/*_prereg.md`. The split has been read four times and is now **closed**.

`docs/REVIEW_STATUS.md` is the single redemption table across all review rounds, and
`docs/30_results/NUMBERS.md` is the authority for every number. The review originals are the
`paper/REVIEW_*.md` ledgers.

</details>

## Citation

```bibtex
@misc{paik2026robustweight,
  author = {Seungryeol Paik},
  title  = {The Hard Gate Fails in Bursts: Pricing Soft Association in Higher-Order Ambisonic De-rendering},
  year   = {2026},
  note   = {Submitted to ICASSP 2027}
}
```

## Acknowledgement

This work was supported by the InnoCORE program of the Ministry of Science and ICT
(AI Meta-Scientist, N10260110). Affiliations: KAIST InnoCORE AI Meta-Scientist, Korea Advanced
Institute of Science and Technology (KAIST); Department of Intelligence and Information, Seoul
National University (SNU).

License: to be decided by the author; all rights reserved until then.
