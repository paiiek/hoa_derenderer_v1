# What joint training changed in the trajectory

n=96 scenes, seed0=30000000, anechoic, uncorrelated. Baseline head `ab_head_ord1` vs joint `ab_joint_ord1`.

| quantity | baseline | joint | paired delta |
|---|---|---|---|
| SEPARATION: inter-track distance minus true (deg) | -5.78 | 14.09 | **+22.10** [+21.91, +22.31] |
|   ... where true separation < 30 deg | -2.39 | 11.43 | **+16.00** [+15.70, +16.31] |
| SMOOTHING: frame-to-frame step (deg) | 0.27 | 0.21 | **-0.06** [-0.06, -0.06] |
| SILENCE: error in INACTIVE frames (deg) | 23.33 | 17.17 | **-4.53** [-4.77, -4.28] |
|   ... error in ACTIVE frames (deg) | 8.81 | 16.07 | **+6.37** [+6.29, +6.46] |

Delta is joint minus baseline, paired per frame. Bold = CI excludes zero.

True inter-source distance, median 86.7 deg; close pairs (<30 deg) are 12% of active frame-pairs.
