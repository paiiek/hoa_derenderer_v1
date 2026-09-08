# Joint estimation: traj_head_v2_allcond head + oracle_traj_allcond separator

n=48 scenes, seed0=30000000, order 5, all conditions, head step 3000, separator step 4000.

| conditioning | + model | + unit (classical readout) |
|---|---|---|
| oracle | **+17.79** [+12.5, +21.6] | +14.20 |
| head | **+12.00** [+6.8, +19.1] | +10.37 |
| classical | **+11.65** [+8.1, +16.5] | +10.09 |

head SI-SDR by sources: k=2 +18.79, k=3 +8.23

median angular error (active frames): head **7.3deg**, classical fine grid 4.1deg

## Verdict

- system (head + model) vs the classical floor (classical + unit): **+1.91 dB**
- cost of estimating the trajectory (oracle - head, both + model): **-5.79 dB**
- the head's conditioning vs classical conditioning, same separator: **+0.35 dB**
