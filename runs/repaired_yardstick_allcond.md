# What joint training changed in the trajectory

n=96 scenes, seed0=30000000, full rho/DRR sweep. Baseline head `traj_head_v2_big` vs joint `joint_allcond2`.

| quantity | baseline | joint | paired delta |
|---|---|---|---|
| SEPARATION: inter-track distance minus true (deg) | -3.40 | 1.30 | **+4.49** [+4.38, +4.60] |
|   ... where true separation < 30 deg | -9.72 | 1.96 | **+10.66** [+10.34, +10.93] |
| SMOOTHING: frame-to-frame step (deg) | 0.40 | 0.29 | **-0.09** [-0.09, -0.09] |
| SILENCE: error in INACTIVE frames (deg) | 28.32 | 16.80 | **-9.70** [-10.02, -9.29] |
|   ... error in ACTIVE frames (deg) | 5.84 | 6.16 | **+0.22** [+0.19, +0.24] |
| REPAIRED YARDSTICK: error over ALL frames (deg) | 6.63 | 6.72 | **-0.08** [-0.11, -0.06] |
|   … same, MEAN not median (deg) | 12.30 | 10.35 | **-1.95** [-2.02, -1.87] |
|   … MEAN over ACTIVE frames only (deg) | 8.82 | 8.82 | +0.00 [-0.05, +0.06] |

Frames: active 100993, inactive 13736 (12% of all).

Delta is joint minus baseline, paired per frame. Bold = CI excludes zero.

True inter-source distance, median 85.1 deg; close pairs (<30 deg) are 11% of active frame-pairs.
