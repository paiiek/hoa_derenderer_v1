# Contraction bias: is the close-source collapse in the readout?

head `traj_head_v2_big`, n=96 scenes with k>=2, seed0=30000000, anechoic, uncorrelated.

Same logits, same slot assignment, three readouts. Collapse is the
inter-track separation minus the true separation: negative = the tracks
are pulled together.

| readout | collapse, true sep < 30 deg | bias, true sep >= 30 deg | active-frame error |
|---|---|---|---|
| GLOBAL | -8.29 [-9.08, -7.57] | -2.16 [-2.27, -2.06] | 4.63 [4.60, 4.66] |
| LOCAL 10deg | -8.46 [-8.99, -8.12] | +0.10 [-0.07, +0.25] | 5.90 [5.87, 5.94] |
| LOCAL 20deg | -10.92 [-11.19, -10.52] | +0.13 [+0.01, +0.24] | 5.03 [5.00, 5.06] |
| LOCAL 40deg | -11.92 [-12.33, -11.56] | -0.38 [-0.48, -0.27] | 4.70 [4.67, 4.73] |
| ARGMAX | -8.09 [-8.58, -7.60] | -0.07 [-0.23, +0.05] | 6.53 [6.49, 6.57] |
| EVIDENCE | -12.15 [-12.41, -11.84] | -83.28 [-84.08, -82.33] | 8.10 [8.02, 8.18] |

## Reference-free form: sep(GLOBAL) - sep(LOCAL 10deg)

How much the far tail moves the tracks together, without using the truth
for anything but the binning.

| true separation | drift (deg) |
|---|---|
| < 30 deg | -0.714 [-1.091, -0.435] |
| >= 30 deg | -2.016 [-2.088, -1.931] |

## Is the evidence even resolvable?

Fraction of live frames where the raw steered power has NO dip between
the two true directions -- one lobe, not two.

| true separation | merged into one lobe | frames where the test is vacuous |
|---|---|---|
| < 30 deg | 99% of 3087 frames | 7% (midpoint quantises onto a source cell) |
| >= 30 deg | 25% of 24844 frames | 0% (midpoint quantises onto a source cell) |

Per band (the head sees the four bands separately). SH matched-filter
beamwidth is set by the ORDER, not by frequency -- Y carries no frequency
index -- so no band should resolve better, and this checks that.

| band | merged, true sep < 30 deg |
|---|---|
| 0 | 100% |
| 1 | 98% |
| 2 | 97% |
| 3 | 98% |

CONTRACTION predicts: collapse much smaller under LOCAL/ARGMAX, and the
drift strongly negative for close pairs and ~0 for far pairs.
