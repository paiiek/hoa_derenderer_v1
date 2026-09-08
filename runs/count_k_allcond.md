collecting VAL (seed 1e7)
  16/96
  32/96
  48/96
  64/96
  80/96
  96/96
collecting TEST (seed 3e7)
  16/96
  32/96
  48/96
  64/96
  80/96
  96/96

TEST n=96  k=3 share 0.39  majority baseline 61.5%

| estimator | val thr | TEST acc | 95% CI | MCC |
|---|---|---|---|---|
| spread | 42.5 (dir +1) | **57.3%** | [47.3%, 66.7%] | +0.22 |  (not better than majority)
| d23 | 59.6 (dir +1) | **60.4%** | [50.4%, 69.6%] | +0.33 |  (not better than majority)
| d13 | 32.3 (dir +1) | **77.1%** | [67.7%, 84.4%] | +0.50 |
| eigengap | 0.5 (dir +1) | **38.5%** | [29.4%, 48.5%] | +0.00 |  (not better than majority)

wrote runs/count_k_allcond.json
Reminder: beating the majority baseline is the bar. Bare accuracy on a binary k is uninterpretable without it.
