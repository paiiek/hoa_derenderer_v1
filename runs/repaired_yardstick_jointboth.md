# What joint training changed in the trajectory

n=96 scenes, seed0=30000000, anechoic, uncorrelated. Baseline head `traj_head_v2_big` vs joint `joint_both`.

| quantity | baseline | joint | paired delta |
|---|---|---|---|
| SEPARATION: inter-track distance minus true (deg) | -2.57 | 1.16 | **+3.57** [+3.50, +3.65] |
|   ... where true separation < 30 deg | -8.29 | -0.83 | **+8.89** [+8.74, +9.01] |
| SMOOTHING: frame-to-frame step (deg) | 0.23 | 0.21 | **-0.02** [-0.02, -0.02] |
| SILENCE: error in INACTIVE frames (deg) | 31.67 | 20.15 | **-7.35** [-7.51, -7.18] |
|   ... error in ACTIVE frames (deg) | 4.63 | 4.77 | **+0.12** [+0.10, +0.14] |
| REPAIRED YARDSTICK: error over ALL frames (deg) | 6.11 | 5.90 | **-0.37** [-0.40, -0.35] |
|   … same, MEAN not median (deg) | 15.20 | 11.99 | **-3.21** [-3.29, -3.13] |
|   … MEAN over ACTIVE frames only (deg) | 7.41 | 7.15 | **-0.26** [-0.30, -0.22] |

Frames: active 88158, inactive 26571 (23% of all).

Delta is joint minus baseline, paired per frame. Bold = CI excludes zero.

True inter-source distance, median 86.7 deg; close pairs (<30 deg) are 12% of active frame-pairs.
