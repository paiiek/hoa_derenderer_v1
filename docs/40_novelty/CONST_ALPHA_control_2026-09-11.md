# Constant-alpha control for the soft association weight (val only)

Tuning split only. No test read. Files: `runs/b4_val_softconst.json`, `runs/softconst.out`.

## 1. Code diff

Three additive changes, no existing path touched.

- `spatial/tracking.py::_link_soft` gains a kernel `"const"` whose `weight(d)` returns `0.5`
  regardless of d. The update becomes `pos <- 0.5*pos + 0.5*peak` (renormalised on the sphere),
  i.e. plain exponential smoothing toward the assigned peak. 1/2 is the matched constant: it is
  the Cauchy weight at d = c, so the arm differs from the shipped linker only in that the weight
  no longer falls away as the peak moves off the track.
- `tools/b4_real_eval.py` maps tracker name `softconst` -> kernel `const` and adds it to the
  `--classic-tracker` choices.
- `tests/test_tracking_const.py` (new, 4 tests): the const step is exactly 0.5 of the way to the
  peak at d = 2, 20, 60, 120 deg; the Cauchy step shrinks with d (>0.9 near, <0.1 far); const and
  Cauchy agree exactly at d = c = 20 deg. All 57 tracking tests pass.

`const_mean` (mean observed Cauchy weight) was NOT implemented. It is not trivial: the mean would
have to be measured by instrumenting a full val pass and then fed back as a constant, which is a
second run plus a new calibration number. Skipped deliberately; `const = 0.5` is already the
principled matched value, not a fitted one.

## 2. Reproduction check (this mattered)

The invocation given in the task did NOT reproduce the stored arms. Two flags were missing, and
the checkpoint was wrong:

- `--mixing session --levels authored` are required; the default `--mixing offset` draws entirely
  different windows (zero overlap with the stored 160).
- The stored real-corpus val arms use `--joint runs/joint_real_ft/last.pt`, not
  `runs/joint_allcond2/last.pt`. With `joint_allcond2` the draws matched but every audio number
  differed, because `classic_cond` is separated by the checkpoint's separator.

Also worth recording: an `--n 16` probe is useless as a subset check. The window draw depends on
n, so a short run shares no windows with the n=160 file.

The verified command, which reproduces `runs/b4_val_softgauss.json` bit-exactly (160/160 rows,
identical ids and offsets, max |delta SI-SDR| = 0.000e+00, max |delta angle| = 0.000e+00):

```
flock /home/seung/.gpu0.lock ~/bin/oomguard -m 8G -H 7G -n 15 -- \
  env OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 python3 tools/b4_real_eval.py \
  --joint runs/joint_real_ft/last.pt --side val --n 160 --k 2 3 --seed 0 \
  --mixing session --levels authored --classic-spec nbmusic \
  --classic-tracker softgauss --device cuda:0 --out <path>
```

The softconst arm was run with the same line, `--classic-tracker softconst`.

## 3. Report output

`python3 tools/nov_assoc_report.py runs/b4_val_softconst.json`

```
hard20         n=160 mean +7.15 median +8.28  angle median 4.93
soft           n=160 mean +7.69 median +8.29  angle median 4.78
softfb         n=160 mean +7.84 median +8.50  angle median 4.76

b4_val_softconst n=160 mean +7.52 median +8.73  angle median 4.63
  b4_val_softconst - hard20: paired mean +0.37 [-0.04, +0.77] dB  median +0.07  wins/losses 106/54 (66.2%)  angle -3.15 [-4.48, -1.95] deg
  b4_val_softconst - soft: paired mean -0.18 [-0.44, +0.06] dB  median +0.02  wins/losses 101/59 (63.1%)  angle -0.10 [-0.17, -0.02] deg
  b4_val_softconst - softfb: paired mean -0.32 [-0.60, -0.08] dB  median -0.00  wins/losses 79/81 (49.4%)  angle -0.20 [-0.54, +0.02] deg
```

Same family, recomputed against hard20 for one table:

| arm minus hard20 | paired mean, dB (95% CI) |
| --- | --- |
| soft (Cauchy) | +0.55 [+0.21, +0.88] |
| softgauss | +0.52 [+0.16, +0.89] |
| softconst | +0.37 [-0.04, +0.77] |

## 4. Reading

A constant alpha of one half, which ignores the peak-to-track angle entirely, is not separable
from the shipped Cauchy weight on this split: the paired difference is -0.18 dB with a CI of
[-0.44, +0.06] that contains zero, and the angular difference is -0.10 deg. So the measurement
does not support a claim that the *robustness* of the weight is what earns the gain. What it
supports is the weaker and more honest claim: a partial update -- any partial update at this
scale -- is what beats the hard switch, and the shape of the fall-off adds nothing detectable at
n = 160. The one caveat against calling the control a clean tie is that constant alpha is also
the only arm in the family whose own advantage over the hard gate fails to exclude zero
(+0.37 [-0.04, +0.77], against +0.55 [+0.21, +0.88] for Cauchy and +0.52 [+0.16, +0.89] for the
Gaussian). The point estimates therefore order Cauchy > Gaussian > constant, consistent with a
small real benefit from down-weighting distant peaks, but the study is underpowered to resolve a
difference of ~0.2 dB. The safe wording for the paper is that softness, not the particular robust
kernel, carries the effect; the kernel family (Cauchy, Gaussian, Huber, Geman-McClure, constant)
is indistinguishable within CI.
