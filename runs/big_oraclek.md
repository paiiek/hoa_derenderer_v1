# Joint estimation: traj_head_v2_big head + oracle_traj_allcond separator

n=96 scenes, seed0=30000000, order 5, all conditions, head step 3000, separator step 4000.

| conditioning | + model | + unit (classical readout) | k=2 | k=3 |
|---|---|---|---|---|
| oracle | **+13.95** [+11.5, +17.9] | +12.04 | +15.40 | +12.78 |
| head | **+11.53** [+6.4, +15.7] | +10.27 | +14.04 | +8.31 |
| classical | **+10.82** [+7.6, +13.9] | +9.10 | +12.43 | +9.16 |
| head_blind | **+11.53** [+6.4, +15.7] | +10.27 | +14.04 | +8.31 |
| classical_blind | **+5.80** [+0.7, +10.8] | +5.24 | +8.47 | +3.24 |
| classical_track | **+3.43** [-4.3, +13.7] | +4.42 | +8.87 | +0.76 |
| classical_gate | **+12.37** [+4.0, +16.5] | +10.65 | +14.34 | +7.50 |

median SA-SDR (cardinality-aware; over-counting is NOT free here): oracle 13.8, head 5.3, classical 10.9, head_blind 10.8, classical_blind 2.6, classical_track 1.4, classical_gate 2.0 dB

median SI-SIR (leakage; SI-SDR cannot separate leaked from distorted): oracle 25.4, head 20.9, classical 18.9, head_blind 20.9, classical_blind 11.9, classical_track 20.8, classical_gate 22.3 dB


median angular error (active frames): head **6.0deg**, classical fine grid 4.4deg
  head: k=2 5.2deg, k=3 7.7deg
  classical: k=2 4.0deg, k=3 4.9deg
  head_blind: 6.0deg
  classical_blind: 6.2deg
  classical_track: 7.7deg
  classical_gate: 4.9deg

## Verdict

Paired per-scene deltas, median [95% bootstrap CI over scenes], with the
SD of the per-scene difference -- the quantity that decides whether an
effect this size is supportable at this n.

| comparison | delta dB | 95% CI | paired SD |
|---|---|---|---|
| head+model vs classical floor (classical+unit) | **+1.17** | [+0.55, +1.95] | 4.4 |
| cost of estimating the trajectory (head - oracle) | **-1.88** | [-2.78, -1.34] | 3.8 |
| head vs classical conditioning, same separator | +0.25 | [-0.00, +0.58] | 4.1 |
| cost of dropping the permutation and count oracles | +0.00 | [+0.00, +0.00] | 0.2 |
| blind system vs blind classical, nearest neighbour | **+4.23** | [+2.87, +5.14] | 6.5 |
| blind system vs constant-velocity tracking (a WEAKER competitor) | **+4.09** | [+2.13, +6.30] | 9.8 |
| **blind system vs gated linking -- the strongest classical arm** | -0.06 | [-0.40, +0.03] | 9.4 |
| gated linking vs the truth-assisted classical arm | **+0.36** | [+0.11, +0.79] | 9.4 |

Leakage, paired the same way (SI-SIR; higher is cleaner):

| comparison | delta dB | 95% CI | paired SD |
|---|---|---|---|
| head_blind vs gated linking | **-0.54** | [-1.01, -0.12] | 12.2 |
| head_blind vs oracle conditioning | **-3.74** | [-4.78, -2.27] | 6.9 |

per-item values written to runs/dump_oraclek.json

Bold delta = CI excludes zero. A delta whose CI straddles zero is a tie, however large it looks.
