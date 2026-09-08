# Joint estimation: traj_head_v2_k3only head + oracle_traj_anechoic separator

n=48 scenes, seed0=30000000, order 5, anechoic rho=0, head step 3000, separator step 4000.

| conditioning | + model | + unit (classical readout) | k=2 | k=3 |
|---|---|---|---|---|
| oracle | **+24.93** [+20.9, +28.1] | +14.75 | +27.42 | +21.91 |
| head | **+9.65** [+2.5, +21.9] | +6.25 | +16.73 | +4.31 |
| classical | **+11.33** [+6.5, +17.1] | +6.99 | +12.74 | +9.90 |
| head_blind | **+9.65** [+2.5, +22.1] | +6.63 | +17.82 | +4.31 |
| classical_blind | **-0.23** [-2.3, +2.3] | +1.20 | +0.41 | -1.85 |
| classical_track | **-2.80** [-8.3, +3.3] | +0.47 | -1.23 | -6.53 |
| classical_gate | **+13.04** [-1.4, +25.4] | +9.37 | +15.89 | +9.19 |

source count (blind, merge at 15deg): **56% correct** over 48 scenes; true 2 -> 1: 1, true 2 -> 2: 12, true 2 -> 3: 19, true 3 -> 2: 1, true 3 -> 3: 15


median angular error (active frames): head **7.6deg**, classical fine grid 3.5deg
  head: k=2 7.1deg, k=3 12.2deg
  classical: k=2 3.4deg, k=3 3.7deg
  head_blind: 7.7deg
  classical_blind: 4.7deg
  classical_track: 30.8deg
  classical_gate: 4.2deg

## Verdict

- system (head + model) vs the classical floor (classical + unit): **+2.66 dB**
- cost of estimating the trajectory (oracle - head, both + model): **-15.28 dB**
- the head's conditioning vs classical conditioning, same separator: **-1.68 dB**
- cost of dropping the permutation and count oracles (head_blind - head): **-0.00 dB**
- fully blind system vs blind classical, nearest-neighbour linking: **+9.88 dB**
- vs blind classical, constant-velocity tracking (measured worse than nearest neighbour -- not a bracket end): **+12.45 dB**
- **vs blind classical, gated linking -- the strongest classical arm measured, and it needs no oracle at all: -3.39 dB**
  (the same arm against the truth-assisted `classical`: +1.71 dB -- a blind linker beating a truth-assisted one)
