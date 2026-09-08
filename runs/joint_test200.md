# Joint estimation: traj_head_anechoic head + oracle_traj_anechoic separator

n=200 scenes, seed0=30000000, order 5, anechoic rho=0, head step 2000, separator step 2000.

| conditioning | + model | + unit (classical readout) | k=2 | k=3 |
|---|---|---|---|---|
| oracle | **+24.16** [+19.8, +28.8] | +15.05 | +26.70 | +22.03 |
| head | **+19.67** [+8.2, +25.8] | +8.66 | +23.52 | +12.86 |
| classical | **+13.59** [+9.6, +17.7] | +7.10 | +15.16 | +12.10 |
| head_blind | **+19.54** [+7.0, +25.8] | +8.71 | +23.43 | +12.69 |
| classical_blind | **-0.27** [-3.0, +3.2] | +0.15 | +1.39 | -2.07 |
| classical_track | **-0.33** [-3.9, +7.7] | +0.25 | +0.01 | -1.40 |
| classical_gate | **+9.39** [-0.0, +24.7] | +7.95 | +12.51 | +6.45 |

source count (blind, merge at 15deg), n=200:

- accuracy **60%**, 95% Wilson CI [54%, 67%]
- majority-class baseline **58%** (k is binary here -- read the accuracy against THIS, not against 0)
- balanced accuracy 64%, MCC +0.31 (chance-corrected; 0 = chance)
- per-class recall: k=2 44%, k=3 83%
- confusion: true 2 -> 1: 6, true 2 -> 2: 51, true 2 -> 3: 59, true 3 -> 2: 14, true 3 -> 3: 70

median SA-SDR (cardinality-aware; over-counting is NOT free here): oracle 22.1, head 5.5, classical 13.2, head_blind 7.2, classical_blind 0.5, classical_track 0.5, classical_gate 0.5 dB

median SI-SIR (leakage; SI-SDR cannot separate leaked from distorted): oracle 29.5, head 25.6, classical 24.7, head_blind 26.1, classical_blind 6.9, classical_track 13.9, classical_gate 23.7 dB


median angular error (active frames): head **5.1deg**, classical fine grid 3.5deg
  head: k=2 4.3deg, k=3 5.9deg
  classical: k=2 3.5deg, k=3 3.6deg
  head_blind: 5.2deg
  classical_blind: 5.3deg
  classical_track: 29.1deg
  classical_gate: 4.9deg

## Verdict

Paired per-scene deltas, median [95% bootstrap CI over scenes], with the
SD of the per-scene difference -- the quantity that decides whether an
effect this size is supportable at this n.

| comparison | delta dB | 95% CI | paired SD |
|---|---|---|---|
| head+model vs classical floor (classical+unit) | **+11.71** | [+10.58, +13.04] | 10.4 |
| cost of estimating the trajectory (head - oracle) | **-2.69** | [-3.54, -2.02] | 9.1 |
| head vs classical conditioning, same separator | **+3.42** | [+2.61, +4.47] | 10.1 |
| cost of dropping the permutation and count oracles | +0.00 | [+0.00, +0.00] | 3.4 |
| blind system vs blind classical, nearest neighbour | **+17.62** | [+15.42, +19.47] | 11.7 |
| blind system vs constant-velocity tracking (a WEAKER competitor) | **+13.28** | [+11.61, +15.33] | 14.4 |
| **blind system vs gated linking -- the strongest classical arm** | **+0.78** | [+0.32, +1.60] | 16.5 |
| gated linking vs the truth-assisted classical arm | -1.07 | [-3.49, +0.57] | 15.2 |

Leakage, paired the same way (SI-SIR; higher is cleaner):

| comparison | delta dB | 95% CI | paired SD |
|---|---|---|---|
| head_blind vs gated linking | **+0.33** | [+0.09, +0.93] | 18.2 |
| head_blind vs oracle conditioning | **-1.34** | [-1.94, -0.81] | 8.4 |

per-item values written to runs/dump_joint200.json

Bold delta = CI excludes zero. A delta whose CI straddles zero is a tie, however large it looks.
