# Joint estimation: traj_head_v2_big head + oracle_traj_allcond separator

n=96 scenes, seed0=30000000, order 5, all conditions, head step 3000, separator step 4000.

| conditioning | + model | + unit (classical readout) | k=2 | k=3 |
|---|---|---|---|---|
| oracle | **+13.95** [+11.5, +17.9] | +12.04 | +15.40 | +12.78 |
| head | **+11.53** [+6.4, +15.7] | +10.27 | +14.04 | +8.31 |
| classical | **+10.82** [+7.6, +13.9] | +9.10 | +12.43 | +9.16 |
| head_blind | **+11.54** [+6.3, +15.7] | +10.31 | +14.04 | +8.51 |
| classical_blind | **+4.85** [+1.3, +10.4] | +4.70 | +7.33 | +3.19 |
| classical_track | **+3.23** [-3.4, +11.7] | +4.33 | +4.33 | +2.26 |
| classical_gate | **+11.32** [+4.8, +15.5] | +10.31 | +13.74 | +8.35 |

source count (blind, merge at 15deg), n=96:

- accuracy **58%**, 95% Wilson CI [48%, 68%]
- majority-class baseline **61%** (k is binary here -- read the accuracy against THIS, not against 0)
- balanced accuracy 62%, MCC +0.28 (chance-corrected; 0 = chance)
- per-class recall: k=2 47%, k=3 76%
- confusion: true 2 -> 1: 3, true 2 -> 2: 28, true 2 -> 3: 28, true 3 -> 1: 1, true 3 -> 2: 8, true 3 -> 3: 28

median SA-SDR (cardinality-aware; over-counting is NOT free here): oracle 13.8, head 5.3, classical 10.9, head_blind 6.9, classical_blind 2.3, classical_track 1.2, classical_gate 1.9 dB

median SI-SIR (leakage; SI-SDR cannot separate leaked from distorted): oracle 25.4, head 20.9, classical 18.9, head_blind 22.0, classical_blind 12.1, classical_track 18.9, classical_gate 23.3 dB


median angular error (active frames): head **6.0deg**, classical fine grid 4.4deg
  head: k=2 5.2deg, k=3 7.7deg
  classical: k=2 4.0deg, k=3 4.9deg
  head_blind: 6.1deg
  classical_blind: 6.7deg
  classical_track: 12.4deg
  classical_gate: 5.1deg

## Verdict

Paired per-scene deltas, median [95% bootstrap CI over scenes], with the
SD of the per-scene difference -- the quantity that decides whether an
effect this size is supportable at this n.

| comparison | delta dB | 95% CI | paired SD |
|---|---|---|---|
| head+model vs classical floor (classical+unit) | **+1.17** | [+0.55, +1.95] | 4.4 |
| cost of estimating the trajectory (head - oracle) | **-1.88** | [-2.78, -1.34] | 3.8 |
| head vs classical conditioning, same separator | +0.25 | [-0.00, +0.58] | 4.1 |
| cost of dropping the permutation and count oracles | +0.00 | [+0.00, +0.00] | 1.3 |
| blind system vs blind classical, nearest neighbour | **+4.30** | [+3.16, +5.61] | 6.2 |
| blind system vs constant-velocity tracking (a WEAKER competitor) | **+4.09** | [+2.42, +5.67] | 9.5 |
| **blind system vs gated linking -- the strongest classical arm** | +0.00 | [-0.08, +0.05] | 8.7 |
| gated linking vs the truth-assisted classical arm | +0.22 | [+0.00, +0.52] | 8.5 |

Leakage, paired the same way (SI-SIR; higher is cleaner):

| comparison | delta dB | 95% CI | paired SD |
|---|---|---|---|
| head_blind vs gated linking | **-0.65** | [-1.22, -0.14] | 12.2 |
| head_blind vs oracle conditioning | **-2.68** | [-4.18, -1.89] | 7.1 |

per-item values written to runs/dump_blindk.json

Bold delta = CI excludes zero. A delta whose CI straddles zero is a tie, however large it looks.
