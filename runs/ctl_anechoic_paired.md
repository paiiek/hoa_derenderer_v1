# Joint estimation: traj_head_v2_big head + oracle_traj_anechoic separator

n=48 scenes, seed0=30000000, order 5, anechoic rho=0, head step 3000, separator step 4000.

| conditioning | + model | + unit (classical readout) | k=2 | k=3 |
|---|---|---|---|---|
| oracle | **+24.93** [+20.9, +28.1] | +14.75 | +27.42 | +21.91 |
| head | **+12.80** [+4.5, +23.1] | +6.32 | +21.91 | +6.52 |
| classical | **+11.33** [+6.5, +17.1] | +6.99 | +12.74 | +9.90 |
| head_blind | **+12.80** [+0.4, +23.1] | +6.32 | +21.91 | +5.78 |
| classical_blind | **-0.23** [-2.7, +2.0] | +0.05 | +0.90 | -2.67 |
| classical_track | **-0.96** [-6.3, +6.9] | +0.44 | +0.03 | -3.11 |
| classical_gate | **+16.07** [-0.8, +25.9] | +10.07 | +23.89 | +8.33 |

source count (blind, merge at 15deg): **65% correct** over 48 scenes; true 2 -> 1: 6, true 2 -> 2: 21, true 2 -> 3: 5, true 3 -> 2: 6, true 3 -> 3: 10

median SI-SIR (leakage; SI-SDR cannot separate leaked from distorted): oracle 32.2, head 26.7, classical 29.8, head_blind 28.3, classical_blind -5.4, classical_track -7.3, classical_gate -14.7 dB


median angular error (active frames): head **4.6deg**, classical fine grid 3.5deg
  head: k=2 3.6deg, k=3 6.4deg
  classical: k=2 3.4deg, k=3 3.7deg
  head_blind: 5.2deg
  classical_blind: 5.0deg
  classical_track: 20.8deg
  classical_gate: 4.0deg

## Verdict

Paired per-scene deltas, median [95% bootstrap CI over scenes], with the
SD of the per-scene difference -- the quantity that decides whether an
effect this size is supportable at this n.

| comparison | delta dB | 95% CI | paired SD |
|---|---|---|---|
| head+model vs classical floor (classical+unit) | **+7.11** | [+3.24, +10.88] | 10.2 |
| cost of estimating the trajectory (head - oracle) | **-8.01** | [-12.37, -4.69] | 9.8 |
| head vs classical conditioning, same separator | +1.53 | [-1.16, +4.12] | 10.5 |
| cost of dropping the permutation and count oracles | +0.00 | [+0.00, +0.00] | 3.1 |
| blind system vs blind classical, nearest neighbour | **+12.64** | [+8.95, +16.13] | 11.8 |
| blind system vs constant-velocity tracking (a WEAKER competitor) | **+7.71** | [+4.09, +10.40] | 15.5 |
| **blind system vs gated linking -- the strongest classical arm** | -0.72 | [-2.63, +0.00] | 14.3 |
| gated linking vs the truth-assisted classical arm | +3.02 | [-0.49, +5.41] | 13.3 |

Bold delta = CI excludes zero. A delta whose CI straddles zero is a tie, however large it looks.
