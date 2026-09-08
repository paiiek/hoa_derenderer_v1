########## order 1
# Contraction bias: is the close-source collapse in the readout?

head `ab_head_ord1`, n=96 scenes with k>=2, seed0=30000000, anechoic, uncorrelated.

Same logits, same slot assignment, three readouts. Collapse is the
inter-track separation minus the true separation: negative = the tracks
are pulled together.

| readout | collapse, true sep < 30 deg | bias, true sep >= 30 deg | active-frame error |
|---|---|---|---|
| GLOBAL | -2.39 [-3.42, -1.56] | -6.22 [-6.44, -6.02] | 8.81 [8.76, 8.87] |
| LOCAL 10deg | -0.83 [-1.38, -0.26] | -1.94 [-2.17, -1.69] | 11.75 [11.68, 11.84] |
| LOCAL 20deg | -1.64 [-1.91, -1.38] | -2.03 [-2.32, -1.81] | 11.04 [10.97, 11.10] |
| LOCAL 40deg | -1.23 [-1.96, -0.50] | -2.05 [-2.31, -1.83] | 9.79 [9.72, 9.85] |
| ARGMAX | -0.68 [-1.02, -0.31] | -1.91 [-2.25, -1.58] | 12.07 [12.00, 12.14] |
| EVIDENCE | -12.17 [-12.53, -11.84] | -84.62 [-85.18, -83.90] | 20.64 [20.35, 20.92] |

## Reference-free form: sep(GLOBAL) - sep(LOCAL 10deg)

How much the far tail moves the tracks together, without using the truth
for anything but the binning.

| true separation | drift (deg) |
|---|---|
| < 30 deg | -3.427 [-3.771, -3.130] |
| >= 30 deg | -4.380 [-4.511, -4.223] |

## Is the evidence even resolvable?

Fraction of live frames where the raw steered power has NO dip between
the two true directions -- one lobe, not two.

| true separation | merged into one lobe | frames where the test is vacuous |
|---|---|---|
| < 30 deg | 98% of 3087 frames | 7% (midpoint quantises onto a source cell) |
| >= 30 deg | 97% of 24844 frames | 0% (midpoint quantises onto a source cell) |

Per band (the head sees the four bands separately). SH matched-filter
beamwidth is set by the ORDER, not by frequency -- Y carries no frequency
index -- so no band should resolve better, and this checks that.

| band | merged, true sep < 30 deg |
|---|---|
| 0 | 99% |
| 1 | 97% |
| 2 | 99% |
| 3 | 99% |

CONTRACTION predicts: collapse much smaller under LOCAL/ARGMAX, and the
drift strongly negative for close pairs and ~0 for far pairs.
########## order 2
# Contraction bias: is the close-source collapse in the readout?

head `ab_head_ord2`, n=96 scenes with k>=2, seed0=30000000, anechoic, uncorrelated.

Same logits, same slot assignment, three readouts. Collapse is the
inter-track separation minus the true separation: negative = the tracks
are pulled together.

| readout | collapse, true sep < 30 deg | bias, true sep >= 30 deg | active-frame error |
|---|---|---|---|
| GLOBAL | -4.76 [-5.13, -4.42] | -5.66 [-5.87, -5.46] | 6.94 [6.89, 6.99] |
| LOCAL 10deg | -2.98 [-3.51, -2.38] | +0.16 [-0.07, +0.36] | 9.15 [9.10, 9.20] |
| LOCAL 20deg | -3.51 [-3.86, -3.24] | +0.24 [-0.00, +0.48] | 8.44 [8.38, 8.50] |
| LOCAL 40deg | -4.36 [-4.73, -3.88] | -0.30 [-0.53, -0.04] | 7.60 [7.56, 7.65] |
| ARGMAX | -2.67 [-3.23, -2.21] | +0.04 [-0.21, +0.30] | 9.46 [9.41, 9.52] |
| EVIDENCE | -12.14 [-12.51, -11.86] | -84.36 [-84.96, -83.78] | 12.66 [12.34, 12.96] |

## Reference-free form: sep(GLOBAL) - sep(LOCAL 10deg)

How much the far tail moves the tracks together, without using the truth
for anything but the binning.

| true separation | drift (deg) |
|---|---|
| < 30 deg | -2.216 [-2.454, -2.010] |
| >= 30 deg | -4.529 [-4.667, -4.430] |

## Is the evidence even resolvable?

Fraction of live frames where the raw steered power has NO dip between
the two true directions -- one lobe, not two.

| true separation | merged into one lobe | frames where the test is vacuous |
|---|---|---|
| < 30 deg | 99% of 3087 frames | 7% (midpoint quantises onto a source cell) |
| >= 30 deg | 75% of 24844 frames | 0% (midpoint quantises onto a source cell) |

Per band (the head sees the four bands separately). SH matched-filter
beamwidth is set by the ORDER, not by frequency -- Y carries no frequency
index -- so no band should resolve better, and this checks that.

| band | merged, true sep < 30 deg |
|---|---|
| 0 | 99% |
| 1 | 98% |
| 2 | 99% |
| 3 | 99% |

CONTRACTION predicts: collapse much smaller under LOCAL/ARGMAX, and the
drift strongly negative for close pairs and ~0 for far pairs.
########## order 3
# Contraction bias: is the close-source collapse in the readout?

head `ab_head_ord3`, n=96 scenes with k>=2, seed0=30000000, anechoic, uncorrelated.

Same logits, same slot assignment, three readouts. Collapse is the
inter-track separation minus the true separation: negative = the tracks
are pulled together.

| readout | collapse, true sep < 30 deg | bias, true sep >= 30 deg | active-frame error |
|---|---|---|---|
| GLOBAL | -5.03 [-5.51, -4.53] | -2.10 [-2.22, -1.99] | 5.37 [5.33, 5.40] |
| LOCAL 10deg | -3.36 [-3.64, -2.83] | +1.51 [+1.38, +1.68] | 7.65 [7.60, 7.70] |
| LOCAL 20deg | -3.97 [-4.37, -3.56] | +1.47 [+1.31, +1.66] | 6.80 [6.76, 6.84] |
| LOCAL 40deg | -4.53 [-4.85, -4.11] | +1.04 [+0.92, +1.18] | 5.95 [5.91, 5.99] |
| ARGMAX | -2.95 [-3.20, -2.58] | +1.33 [+1.18, +1.51] | 8.14 [8.09, 8.19] |
| EVIDENCE | -12.18 [-12.53, -11.86] | -84.12 [-84.76, -83.41] | 9.21 [9.05, 9.45] |

## Reference-free form: sep(GLOBAL) - sep(LOCAL 10deg)

How much the far tail moves the tracks together, without using the truth
for anything but the binning.

| true separation | drift (deg) |
|---|---|
| < 30 deg | -2.229 [-2.388, -2.102] |
| >= 30 deg | -4.286 [-4.388, -4.174] |

## Is the evidence even resolvable?

Fraction of live frames where the raw steered power has NO dip between
the two true directions -- one lobe, not two.

| true separation | merged into one lobe | frames where the test is vacuous |
|---|---|---|
| < 30 deg | 98% of 3087 frames | 7% (midpoint quantises onto a source cell) |
| >= 30 deg | 48% of 24844 frames | 0% (midpoint quantises onto a source cell) |

Per band (the head sees the four bands separately). SH matched-filter
beamwidth is set by the ORDER, not by frequency -- Y carries no frequency
index -- so no band should resolve better, and this checks that.

| band | merged, true sep < 30 deg |
|---|---|
| 0 | 100% |
| 1 | 99% |
| 2 | 98% |
| 3 | 99% |

CONTRACTION predicts: collapse much smaller under LOCAL/ARGMAX, and the
drift strongly negative for close pairs and ~0 for far pairs.
