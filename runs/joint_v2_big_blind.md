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


median angular error (active frames): head **4.6deg**, classical fine grid 3.5deg
  head: k=2 3.6deg, k=3 6.4deg
  classical: k=2 3.4deg, k=3 3.7deg
  head_blind: 5.2deg
  classical_blind: 5.0deg
  classical_track: 20.8deg
  classical_gate: 4.0deg

## Verdict

- system (head + model) vs the classical floor (classical + unit): **+5.81 dB**
- cost of estimating the trajectory (oracle - head, both + model): **-12.12 dB**
- the head's conditioning vs classical conditioning, same separator: **+1.48 dB**
- cost of dropping the permutation and count oracles (head_blind - head): **-0.00 dB**
- fully blind system vs blind classical, nearest-neighbour linking: **+13.03 dB**
- vs blind classical, constant-velocity tracking (measured worse than nearest neighbour -- not a bracket end): **+13.76 dB**
- **vs blind classical, gated linking -- the strongest classical arm measured, and it needs no oracle at all: -3.26 dB**
  (the same arm against the truth-assisted `classical`: +4.74 dB -- a blind linker beating a truth-assisted one)
