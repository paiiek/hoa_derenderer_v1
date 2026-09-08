# What joint training changed in the trajectory

n=96 scenes, seed0=30000000, anechoic, uncorrelated. Baseline head `traj_head_v2_big` vs joint `joint_long`.

| quantity | baseline | joint | paired delta |
|---|---|---|---|
| SEPARATION: inter-track distance minus true (deg) | -2.57 | 2.49 | **+4.21** [+4.11, +4.31] |
|   ... where true separation < 30 deg | -8.29 | 4.37 | **+12.18** [+11.75, +12.50] |
| SMOOTHING: frame-to-frame step (deg) | 0.23 | 0.19 | **-0.03** [-0.03, -0.03] |
| SILENCE: error in INACTIVE frames (deg) | 31.67 | 16.52 | **-10.47** [-10.76, -10.26] |
|   ... error in ACTIVE frames (deg) | 4.63 | 4.76 | **+0.10** [+0.08, +0.13] |
| REPAIRED YARDSTICK: error over ALL frames (deg) | 6.11 | 5.77 | **-0.57** [-0.60, -0.54] |

Frames: active 88158, inactive 26571 (23% of all).

Delta is joint minus baseline, paired per frame. Bold = CI excludes zero.

True inter-source distance, median 86.7 deg; close pairs (<30 deg) are 12% of active frame-pairs.
