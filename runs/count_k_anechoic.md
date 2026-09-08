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
| spread | 30.9 (dir +1) | **46.9%** | [37.2%, 56.8%] | +0.11 |  (not better than majority)
| d23 | 57.6 (dir +1) | **65.6%** | [55.7%, 74.4%] | +0.35 |
| d13 | 32.3 (dir +1) | **74.0%** | [64.4%, 81.7%] | +0.46 |
| eigengap | 2.0 (dir +1) | **70.8%** | [61.1%, 79.0%] | +0.41 |

wrote runs/count_k_anechoic.json
Reminder: beating the majority baseline is the bar. Bare accuracy on a binary k is uninterpretable without it.
