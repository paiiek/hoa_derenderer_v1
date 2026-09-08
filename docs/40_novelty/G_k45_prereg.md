# G — does the soft-over-hard gain extend to k = 4 and 5? (val ONLY; PRE-STATED)

Written before any run. Motivation (experiments review 2026-08-30, weakness #1):
the paper measures k in {2,3} while its own mechanism (bursts under the hard
gate, X24; soft−JPDA margin growing with k, X27) predicts a larger gain with
more sources.

## Reading rule — fixed before launch

> The association claim **extends** to a source count k if the paired
> `soft − hard20` bootstrap CI (10^4, seed 0) lower bound is > 0 at that k.
> Both k = 4 and k = 5 are reported whatever they say; a failure is a failure.

Nothing else is pre-registered here: the point estimates are reported as
measured, no claim about monotonicity in k is tested.

## Design

Exactly the shipped val setting (n=160, seed 0, session mixing, authored
levels, nbmusic, `runs/joint_real_ft/last.pt`, c = 20°, known k) with `--k 4`
resp. `--k 5` and the MUSIC subspace rank raised with k (`--classic-ksub 4` /
`5`), because SB14 fixed rank 3 as optimal only for k ≤ 3; a rank-3 subspace at
k = 5 would measure rank deficiency, not association. Arms: `gate` vs `soft`.
Runtime per window per arm is logged from the same runs (weakness #7).

Commands: `scripts/g_k45.sh`. Report: `docs/40_novelty/G_k45_result.md`.
