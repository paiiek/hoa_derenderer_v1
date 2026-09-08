# Joint estimation: traj_head_v2_big head + oracle_traj_allcond separator

n=48 scenes, seed0=30000000, order 5, all conditions, head step 3000, separator step 4000.

| conditioning | + model | + unit (classical readout) | k=2 | k=3 |
|---|---|---|---|---|
| oracle | **+11.67** [+6.7, +15.7] | +10.05 | +12.47 | +10.99 |
| head | **+8.28** [+4.0, +13.6] | +7.74 | +10.54 | +5.48 |
| classical | **+9.13** [+5.1, +12.9] | +7.78 | +10.02 | +7.26 |
| head_blind | **+8.28** [+3.9, +13.6] | +7.45 | +10.45 | +5.25 |
| classical_blind | **+3.67** [+0.3, +10.1] | +4.05 | +4.77 | +2.77 |
| classical_track | **+3.30** [-2.8, +10.6] | +3.42 | +4.03 | +2.82 |
| classical_gate | **+8.95** [+3.3, +13.9] | +7.77 | +10.53 | +6.11 |

source count (blind, merge at 15deg): **58% correct** over 48 scenes; true 2 -> 1: 2, true 2 -> 2: 18, true 2 -> 3: 12, true 3 -> 2: 6, true 3 -> 3: 10


median angular error (active frames): head **6.8deg**, classical fine grid 4.7deg
  head: k=2 5.9deg, k=3 9.2deg
  classical: k=2 4.1deg, k=3 5.7deg
  head_blind: 7.0deg
  classical_blind: 7.9deg
  classical_track: 13.6deg
  classical_gate: 5.2deg

## Verdict

- system (head + model) vs the classical floor (classical + unit): **+0.50 dB**
- cost of estimating the trajectory (oracle - head, both + model): **-3.39 dB**
- the head's conditioning vs classical conditioning, same separator: **-0.85 dB**
- cost of dropping the permutation and count oracles (head_blind - head): **+0.00 dB**
- fully blind system vs blind classical, nearest-neighbour linking: **+4.61 dB**
- vs blind classical, constant-velocity tracking (measured worse than nearest neighbour -- not a bracket end): **+4.98 dB**
- **vs blind classical, gated linking -- the strongest classical arm measured, and it needs no oracle at all: -0.67 dB**
  (the same arm against the truth-assisted `classical`: -0.18 dB -- a blind linker beating a truth-assisted one)
