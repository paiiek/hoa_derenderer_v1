# Joint estimation: traj_head_v2_big head + oracle_traj_allcond separator

n=48 scenes, seed0=30000000, order 5, all conditions, head step 3000, separator step 4000.

| conditioning | + model | + unit (classical readout) | k=2 | k=3 |
|---|---|---|---|---|
| oracle | **+11.82** [+6.8, +15.5] | +9.80 | +12.47 | +10.93 |
| head | **+8.25** [+4.0, +13.6] | +7.33 | +10.82 | +5.48 |
| classical | **+9.05** [+4.7, +12.7] | +7.58 | +9.83 | +7.41 |
| head_blind | **+8.25** [+3.9, +13.6] | +7.18 | +10.73 | +5.08 |
| classical_blind | **+4.31** [+0.9, +10.4] | +4.39 | +4.73 | +3.53 |
| classical_track | **+1.73** [-3.0, +9.0] | +3.40 | +2.29 | +0.99 |
| classical_gate | **+8.97** [+3.4, +13.1] | +8.22 | +10.35 | +6.94 |

source count (blind, merge at 15deg): **58% correct** over 48 scenes; true 2 -> 1: 2, true 2 -> 2: 18, true 2 -> 3: 12, true 3 -> 2: 6, true 3 -> 3: 10

median SI-SIR (leakage; SI-SDR cannot separate leaked from distorted): oracle 23.2, head 19.3, classical 18.0, head_blind 19.8, classical_blind 13.4, classical_track 17.9, classical_gate 21.7 dB


median angular error (active frames): head **7.1deg**, classical fine grid 4.7deg
  head: k=2 5.8deg, k=3 9.2deg
  classical: k=2 4.0deg, k=3 5.8deg
  head_blind: 7.2deg
  classical_blind: 7.9deg
  classical_track: 15.8deg
  classical_gate: 5.1deg

## Verdict

Paired per-scene deltas, median [95% bootstrap CI over scenes], with the
SD of the per-scene difference -- the quantity that decides whether an
effect this size is supportable at this n.

| comparison | delta dB | 95% CI | paired SD |
|---|---|---|---|
| head+model vs classical floor (classical+unit) | +0.50 | [-0.11, +1.18] | 3.7 |
| cost of estimating the trajectory (head - oracle) | **-1.62** | [-2.64, -0.87] | 3.5 |
| head vs classical conditioning, same separator | -0.04 | [-0.35, +0.58] | 3.7 |
| cost of dropping the permutation and count oracles | +0.00 | [+0.00, +0.00] | 1.6 |
| blind system vs blind classical, nearest neighbour | **+2.04** | [+0.76, +4.17] | 5.6 |
| blind system vs constant-velocity tracking (a WEAKER competitor) | **+3.15** | [+0.74, +7.16] | 8.7 |
| **blind system vs gated linking -- the strongest classical arm** | **-0.22** | [-0.66, -0.09] | 6.6 |
| gated linking vs the truth-assisted classical arm | +0.15 | [-0.03, +0.72] | 6.6 |

Leakage, paired the same way (SI-SIR; higher is cleaner):

| comparison | delta dB | 95% CI | paired SD |
|---|---|---|---|
| head_blind vs gated linking | **-1.17** | [-1.76, -0.80] | 11.0 |
| head_blind vs oracle conditioning | **-4.11** | [-5.10, -2.43] | 6.9 |

Bold delta = CI excludes zero. A delta whose CI straddles zero is a tie, however large it looks.
