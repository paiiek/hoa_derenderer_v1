# What joint training changed in the trajectory

n=96 scenes, seed0=30000000, anechoic, uncorrelated. Baseline head `ab_head_ord2` vs joint `ab_joint_ord2`.

| quantity | baseline | joint | paired delta |
|---|---|---|---|
| SEPARATION: inter-track distance minus true (deg) | -5.50 | 1.82 | **+8.49** [+8.39, +8.58] |
|   ... where true separation < 30 deg | -4.76 | 5.31 | **+10.92** [+10.60, +11.18] |
| SMOOTHING: frame-to-frame step (deg) | 0.28 | 0.25 | **-0.03** [-0.03, -0.03] |
| SILENCE: error in INACTIVE frames (deg) | 35.67 | 24.09 | **-8.21** [-8.42, -8.00] |
|   ... error in ACTIVE frames (deg) | 6.94 | 9.35 | **+2.16** [+2.12, +2.19] |

Delta is joint minus baseline, paired per frame. Bold = CI excludes zero.

True inter-source distance, median 86.7 deg; close pairs (<30 deg) are 12% of active frame-pairs.
