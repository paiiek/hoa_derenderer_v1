# Joint estimation: traj_head_v2_anechoic head + oracle_traj_anechoic separator

n=48 scenes, seed0=30000000, order 5, anechoic rho=0, head step 3000, separator step 4000.

| conditioning | + model | + unit (classical readout) |
|---|---|---|
| oracle | **+24.93** [+20.9, +28.1] | +14.75 |
| head | **+11.75** [+4.2, +22.8] | +6.20 |
| classical | **+11.33** [+6.5, +17.1] | +6.99 |

head SI-SDR by sources: k=2 +17.90, k=3 +4.78

median angular error (active frames): head **6.0deg**, classical fine grid 3.5deg

## Verdict

- system (head + model) vs the classical floor (classical + unit): **+4.76 dB**
- cost of estimating the trajectory (oracle - head, both + model): **-13.18 dB**
- the head's conditioning vs classical conditioning, same separator: **+0.43 dB**
