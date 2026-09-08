# Across-run paired deltas: runs/ab_dump_joint_ord1.json minus runs/ab_dump_base_ord1.json

Same seeds, so item i is the same scene in both. Positive = the first run is better.

| arm / metric | delta dB | 95% CI | paired SD |
|---|---|---|---|
| head_blind SI-SDR | **+2.36** | [+2.14, +2.78] | 6.0 |
| head_blind SA-SDR | +0.23 | [-0.35, +0.58] | 4.3 |
| classical_gate SI-SDR | **+3.65** | [+3.04, +4.25] | 8.1 |
| classical_gate SA-SDR | **+0.15** | [+0.08, +0.22] | 1.4 |
| oracle SI-SDR | **-0.19** | [-0.30, -0.11] | 1.5 |
| oracle SA-SDR | -0.06 | [-0.24, +0.13] | 1.4 |
