# What joint training changed in the trajectory

n=96 scenes, seed0=30000000, anechoic, uncorrelated. Baseline head `ab_head_ord3` vs joint `ab_joint_ord3`.

| quantity | baseline | joint | paired delta |
|---|---|---|---|
| SEPARATION: inter-track distance minus true (deg) | -2.33 | 3.94 | **+6.90** [+6.80, +6.99] |
|   ... where true separation < 30 deg | -5.03 | 4.58 | **+10.61** [+10.46, +10.81] |
| SMOOTHING: frame-to-frame step (deg) | 0.26 | 0.23 | **-0.02** [-0.02, -0.02] |
| SILENCE: error in INACTIVE frames (deg) | 28.94 | 17.76 | **-7.77** [-7.99, -7.61] |
|   ... error in ACTIVE frames (deg) | 5.37 | 6.86 | **+1.37** [+1.34, +1.39] |

Delta is joint minus baseline, paired per frame. Bold = CI excludes zero.

True inter-source distance, median 86.7 deg; close pairs (<30 deg) are 12% of active frame-pairs.
