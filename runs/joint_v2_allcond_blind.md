# Joint estimation: traj_head_v2_allcond head + oracle_traj_allcond separator

n=48 scenes, seed0=30000000, order 5, all conditions, head step 3000, separator step 4000.

| conditioning | + model | + unit (classical readout) | k=2 | k=3 |
|---|---|---|---|---|
| oracle | **+17.79** [+12.5, +21.6] | +14.20 | +19.52 | +12.84 |
| head | **+12.00** [+6.8, +19.1] | +10.37 | +18.79 | +8.23 |
| classical | **+11.65** [+8.1, +16.5] | +10.09 | +14.28 | +8.83 |
| head_blind | **+12.10** [+6.6, +19.1] | +10.87 | +18.79 | +8.23 |
| classical_blind | **+6.29** [+1.6, +10.7] | +5.54 | +7.37 | +5.23 |
| classical_track | **+2.76** [-3.9, +12.9] | +5.11 | +3.95 | +0.35 |
| classical_gate | **+13.10** [+8.0, +20.4] | +11.69 | +18.60 | +9.46 |

source count (blind, merge at 15deg): **71% correct** over 48 scenes; true 2 -> 1: 1, true 2 -> 2: 21, true 2 -> 3: 10, true 3 -> 2: 3, true 3 -> 3: 13


median angular error (active frames): head **7.3deg**, classical fine grid 4.1deg
  head: k=2 6.0deg, k=3 11.5deg
  classical: k=2 3.5deg, k=3 6.0deg
  head_blind: 7.5deg
  classical_blind: 6.2deg
  classical_track: 9.5deg
  classical_gate: 4.7deg

## Verdict

- system (head + model) vs the classical floor (classical + unit): **+1.91 dB**
- cost of estimating the trajectory (oracle - head, both + model): **-5.79 dB**
- the head's conditioning vs classical conditioning, same separator: **+0.35 dB**
- cost of dropping the permutation and count oracles (head_blind - head): **+0.10 dB**
- fully blind system vs blind classical, nearest-neighbour linking: **+5.81 dB**
- vs blind classical, constant-velocity tracking (measured worse than nearest neighbour -- not a bracket end): **+9.35 dB**
