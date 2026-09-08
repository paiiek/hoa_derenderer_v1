# Joint estimation: traj_head_v2_big head + oracle_traj_anechoic separator

n=200 scenes, seed0=30000000, order 5, anechoic rho=0, head step 3000, separator step 4000.

| conditioning | + model | + unit (classical readout) | k=2 | k=3 |
|---|---|---|---|---|
| oracle | **+24.02** [+19.4, +28.3] | +15.05 | +25.99 | +22.01 |
| head | **+12.23** [+3.0, +22.4] | +5.41 | +17.20 | +6.12 |
| classical | **+11.25** [+7.5, +16.4] | +7.10 | +13.22 | +10.19 |
| head_blind | **+11.66** [+0.4, +22.4] | +5.40 | +17.00 | +4.83 |
| classical_blind | **-0.69** [-3.0, +2.1] | -0.00 | +0.11 | -2.67 |
| classical_track | **-1.03** [-6.3, +6.5] | +0.21 | +0.00 | -2.99 |
| classical_gate | **+6.99** [-2.8, +23.6] | +7.30 | +11.74 | +3.21 |

source count (blind, merge at 15deg), n=200:

- accuracy **58%**, 95% Wilson CI [51%, 65%]
- majority-class baseline **58%** (k is binary here -- read the accuracy against THIS, not against 0)
- balanced accuracy 59%, MCC +0.33 (chance-corrected; 0 = chance)
- per-class recall: k=2 53%, k=3 65%
- confusion: true 2 -> 1: 25, true 2 -> 2: 61, true 2 -> 3: 30, true 3 -> 1: 1, true 3 -> 2: 28, true 3 -> 3: 55

median SA-SDR (cardinality-aware; over-counting is NOT free here): oracle 21.1, head 5.2, classical 11.3, head_blind 5.9, classical_blind 0.5, classical_track 0.3, classical_gate 0.3 dB

median SI-SIR (leakage; SI-SDR cannot separate leaked from distorted): oracle 30.9, head 24.0, classical 28.0, head_blind 25.3, classical_blind 7.3, classical_track 23.4, classical_gate 26.9 dB


median angular error (active frames): head **4.9deg**, classical fine grid 3.5deg
  head: k=2 3.8deg, k=3 6.8deg
  classical: k=2 3.5deg, k=3 3.6deg
  head_blind: 5.8deg
  classical_blind: 6.3deg
  classical_track: 29.6deg
  classical_gate: 4.8deg

## Verdict

Paired per-scene deltas, median [95% bootstrap CI over scenes], with the
SD of the per-scene difference -- the quantity that decides whether an
effect this size is supportable at this n.

| comparison | delta dB | 95% CI | paired SD |
|---|---|---|---|
| head+model vs classical floor (classical+unit) | **+5.73** | [+3.25, +7.16] | 10.9 |
| cost of estimating the trajectory (head - oracle) | **-8.73** | [-11.02, -7.35] | 10.5 |
| head vs classical conditioning, same separator | **+0.92** | [+0.02, +1.96] | 10.8 |
| cost of dropping the permutation and count oracles | +0.00 | [+0.00, +0.00] | 4.1 |
| blind system vs blind classical, nearest neighbour | **+10.47** | [+8.41, +12.42] | 12.2 |
| blind system vs constant-velocity tracking (a WEAKER competitor) | **+7.86** | [+6.12, +9.67] | 15.4 |
| **blind system vs gated linking -- the strongest classical arm** | +0.00 | [-0.00, +0.21] | 17.0 |
| gated linking vs the truth-assisted classical arm | -0.22 | [-2.44, +1.17] | 16.0 |

Leakage, paired the same way (SI-SIR; higher is cleaner):

| comparison | delta dB | 95% CI | paired SD |
|---|---|---|---|
| head_blind vs gated linking | -0.02 | [-0.26, +0.17] | 18.2 |
| head_blind vs oracle conditioning | **-2.83** | [-4.55, -1.94] | 10.3 |

per-item values written to runs/dump_anechoic200.json

Bold delta = CI excludes zero. A delta whose CI straddles zero is a tie, however large it looks.
