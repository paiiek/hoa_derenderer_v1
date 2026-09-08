# Joint estimation: traj_head_v2_big head + oracle_traj_allcond separator

n=48 scenes, seed0=30000000, order 5, all conditions, head step 3000, separator step 4000.

| conditioning | + model | + unit (classical readout) | k=2 | k=3 |
|---|---|---|---|---|
| oracle | **+14.51** [+12.1, +18.9] | +12.22 | +16.80 | +12.82 |
| head | **+11.82** [+6.5, +16.7] | +10.34 | +14.29 | +7.70 |
| classical | **+11.02** [+7.6, +14.7] | +9.08 | +12.34 | +9.01 |
| head_blind | **+12.06** [+6.4, +16.7] | +10.45 | +14.29 | +8.47 |
| classical_blind | **+5.75** [+3.2, +11.4] | +5.41 | +7.50 | +4.12 |
| classical_track | **+4.17** [-2.4, +12.7] | +5.26 | +5.10 | +2.64 |
| classical_gate | **+12.51** [+5.7, +17.6] | +11.24 | +14.24 | +8.61 |
| oracle#2 | **+14.37** [+11.5, +18.8] | +12.22 | +15.96 | +11.87 |
| head#2 | **+12.43** [+8.0, +17.2] | +10.34 | +14.24 | +8.62 |
| classical#2 | **+11.04** [+7.9, +15.1] | +9.08 | +13.07 | +9.39 |
| head_blind#2 | **+12.35** [+8.0, +17.2] | +10.45 | +14.24 | +8.62 |
| classical_blind#2 | **+6.40** [+3.4, +11.8] | +5.41 | +8.66 | +4.37 |
| classical_track#2 | **+7.14** [+2.4, +13.2] | +5.26 | +8.31 | +4.15 |
| classical_gate#2 | **+13.19** [+8.0, +17.3] | +11.24 | +14.35 | +9.65 |

source count (blind, merge at 15deg): **60% correct** over 48 scenes; true 2 -> 1: 2, true 2 -> 2: 18, true 2 -> 3: 12, true 3 -> 2: 5, true 3 -> 3: 11

median SI-SIR (leakage; SI-SDR cannot separate leaked from distorted): oracle 25.6, head 21.5, classical 18.7, head_blind 22.3, classical_blind 12.4, classical_track 22.3, classical_gate 25.1, oracle#2 25.3, head#2 19.8, classical#2 18.4, head_blind#2 20.3, classical_blind#2 12.2, classical_track#2 15.8, classical_gate#2 22.4 dB


median angular error (active frames): head **6.0deg**, classical fine grid 4.3deg
  head: k=2 5.2deg, k=3 8.0deg
  classical: k=2 3.8deg, k=3 6.0deg
  head_blind: 6.1deg
  classical_blind: 6.2deg
  classical_track: 11.7deg
  classical_gate: 4.7deg

## Verdict

Paired per-scene deltas, median [95% bootstrap CI over scenes], with the
SD of the per-scene difference -- the quantity that decides whether an
effect this size is supportable at this n.

| comparison | delta dB | 95% CI | paired SD |
|---|---|---|---|
| head+model vs classical floor (classical+unit) | **+1.12** | [+0.34, +2.33] | 4.6 |
| cost of estimating the trajectory (head - oracle) | **-2.30** | [-3.39, -1.19] | 4.0 |
| head vs classical conditioning, same separator | +0.25 | [-0.08, +0.76] | 4.3 |
| cost of dropping the permutation and count oracles | +0.00 | [+0.00, +0.00] | 1.1 |
| blind system vs blind classical, nearest neighbour | **+3.86** | [+2.16, +5.73] | 5.8 |
| blind system vs constant-velocity tracking (a WEAKER competitor) | **+3.43** | [+1.93, +6.58] | 9.1 |
| **blind system vs gated linking -- the strongest classical arm** | -0.03 | [-0.38, +0.06] | 8.5 |
| gated linking vs the truth-assisted classical arm | +0.23 | [-0.01, +1.01] | 8.6 |

Leakage, paired the same way (SI-SIR; higher is cleaner):

| comparison | delta dB | 95% CI | paired SD |
|---|---|---|---|
| head_blind vs gated linking | **-0.79** | [-1.44, -0.09] | 12.4 |
| head_blind vs oracle conditioning | **-3.91** | [-5.14, -1.82] | 7.0 |

Second separator on the SAME scenes (positive = sep2 better):

| conditioning | delta dB | 95% CI | paired SD |
|---|---|---|---|
| oracle | **-0.38** | [-0.63, -0.21] | 1.2 |
| head | +0.20 | [-0.01, +0.32] | 1.4 |
| classical | +0.21 | [-0.00, +0.45] | 0.9 |
| head_blind | +0.05 | [-0.01, +0.26] | 1.3 |
| classical_blind | **+0.39** | [+0.18, +0.69] | 0.9 |
| classical_track | **+1.51** | [+0.76, +2.67] | 4.2 |
| classical_gate | +0.01 | [-0.11, +0.30] | 3.0 |

Bold delta = CI excludes zero. A delta whose CI straddles zero is a tie, however large it looks.
