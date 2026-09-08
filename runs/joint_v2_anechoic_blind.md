# Joint estimation: traj_head_v2_anechoic head + oracle_traj_anechoic separator

n=48 scenes, seed0=30000000, order 5, anechoic rho=0, head step 3000, separator step 4000.

| conditioning | + model | + unit (classical readout) | k=2 | k=3 |
|---|---|---|---|---|
| oracle | **+24.93** [+20.9, +28.1] | +14.75 | +27.42 | +21.91 |
| head | **+11.75** [+4.2, +22.8] | +6.20 | +17.90 | +4.78 |
| classical | **+11.33** [+6.5, +17.1] | +6.99 | +12.74 | +9.90 |
| head_blind | **+11.32** [+3.3, +22.8] | +6.27 | +16.98 | +4.55 |
| classical_blind | **-0.92** [-3.1, +2.0] | -0.00 | -0.53 | -2.02 |
| classical_track | **-2.77** [-7.8, +5.3] | +0.47 | -0.70 | -4.41 |
| classical_gate | **+15.94** [-1.4, +25.8] | +9.56 | +22.37 | +8.22 |

source count (blind, merge at 15deg): **67% correct** over 48 scenes; true 2 -> 1: 2, true 2 -> 2: 19, true 2 -> 3: 11, true 3 -> 1: 1, true 3 -> 2: 2, true 3 -> 3: 13


median angular error (active frames): head **6.0deg**, classical fine grid 3.5deg
  head: k=2 3.9deg, k=3 8.4deg
  classical: k=2 3.4deg, k=3 3.7deg
  head_blind: 6.3deg
  classical_blind: 4.8deg
  classical_track: 30.8deg
  classical_gate: 4.0deg

## Verdict

- system (head + model) vs the classical floor (classical + unit): **+4.76 dB**
- cost of estimating the trajectory (oracle - head, both + model): **-13.18 dB**
- the head's conditioning vs classical conditioning, same separator: **+0.43 dB**
- cost of dropping the permutation and count oracles (head_blind - head): **-0.43 dB**
- fully blind system vs blind classical, nearest-neighbour linking: **+12.24 dB**
- vs blind classical, constant-velocity tracking (measured worse than nearest neighbour -- not a bracket end): **+14.09 dB**
