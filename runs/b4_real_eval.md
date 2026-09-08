/home/seung/.local/lib/python3.12/site-packages/numpy/_core/_methods.py:132: RuntimeWarning: invalid value encountered in reduce
  ret = umr_sum(arr, axis, dtype, out, keepdims, where=where)
89 scenes usable (paired, calibrated, fit R^2 >= 0.95)
  mix   1 k=3 ids=[82, 54, 61]  oracle_ref  -0.34  head  -1.86  ang 135.1
  mix   2 k=2 ids=[37, 39]  oracle_ref  +4.97  head  +5.41  ang  90.1
  mix   3 k=3 ids=[93, 62, 80]  oracle_ref  +4.14  head  +0.27  ang 127.3
  mix   4 k=2 ids=[30, 83]  oracle_ref +11.61  head +11.18  ang   3.5
  mix   5 k=3 ids=[56, 31, 15]  oracle_ref  +2.91  head  -3.74  ang  65.9
  mix   6 k=3 ids=[84, 50, 37]  oracle_ref  +4.68  head  +2.18  ang  99.0
  mix   7 k=2 ids=[38, 27]  oracle_ref  +1.80  head  -0.85  ang  24.9
  mix   8 k=3 ids=[12, 18, 102]  oracle_ref  +1.64  head  -6.97  ang  63.4
  mix   9 k=3 ids=[92, 87, 54]  oracle_ref  -0.36  head  -2.40  ang 116.7
  mix  10 k=2 ids=[38, 49]  oracle_ref  +1.40  head  -8.86  ang  24.1
  mix  11 k=2 ids=[107, 94]  oracle_ref  +2.99  head  -3.81  ang  20.4
  mix  12 k=2 ids=[49, 111]  oracle_ref  +3.55  head  +3.10  ang 111.0
  mix  13 k=2 ids=[110, 29]  oracle_ref  +1.76  head  +1.90  ang 115.2
  mix  14 k=3 ids=[29, 83, 17]  oracle_ref  +2.54  head  +1.85  ang 121.8
  mix  15 k=2 ids=[3, 81]  oracle_ref  +1.12  head  +1.62  ang  44.5
  mix  16 k=2 ids=[107, 4]  oracle_ref  +3.21  head  +1.66  ang  81.8
  mix  17 k=2 ids=[57, 53]  oracle_ref  -1.35  head  -0.90  ang   7.2
  mix  18 k=2 ids=[109, 64]  oracle_ref  -4.19  head  -1.94  ang 126.8
  mix  19 k=3 ids=[50, 102, 84]  oracle_ref  +6.69  head  -4.86  ang  87.9
  mix  20 k=2 ids=[102, 80]  oracle_ref  +2.41  head  +0.12  ang   9.1
  mix  21 k=2 ids=[110, 57]  oracle_ref  -2.03  head  -1.11  ang   9.8
  mix  22 k=2 ids=[79, 33]  oracle_ref  +1.23  head  +1.17  ang 113.5
  mix  23 k=3 ids=[84, 41, 89]  oracle_ref  -0.98  head  -5.26  ang  14.8
  mix  24 k=2 ids=[19, 82]  oracle_ref  -1.67  head  -0.04  ang   3.4
  mix  25 k=3 ids=[17, 80, 9]  oracle_ref  +1.44  head  -4.11  ang  17.5
  mix  26 k=3 ids=[34, 64, 21]  oracle_ref  +6.89  head  -1.13  ang  85.7
  mix  27 k=2 ids=[19, 27]  oracle_ref  +6.25  head  -2.37  ang   8.6
  mix  28 k=3 ids=[55, 21, 88]  oracle_ref  +2.89  head  -4.08  ang  60.7
  mix  29 k=2 ids=[57, 80]  oracle_ref  +2.61  head  -5.97  ang  35.5
  mix  30 k=2 ids=[28, 32]  oracle_ref  +6.27  head  +4.18  ang   3.0
  mix  31 k=2 ids=[98, 57]  oracle_ref  -0.27  head  -0.67  ang  15.0
  mix  32 k=2 ids=[18, 51]  oracle_ref  +0.17  head  -2.48  ang  85.6
  mix  33 k=3 ids=[42, 41, 37]  oracle_ref  +0.73  head  -5.28  ang  23.3
  mix  34 k=2 ids=[62, 12]  oracle_ref  +0.67  head  +3.14  ang  19.3
  mix  35 k=3 ids=[4, 19, 30]  oracle_ref  +5.01  head  +3.47  ang  63.8
  mix  36 k=2 ids=[43, 81]  oracle_ref  +2.39  head  +2.97  ang  89.5
  mix  37 k=3 ids=[79, 29, 58]  oracle_ref  -3.04  head  -3.10  ang  42.7
  mix  38 k=3 ids=[18, 79, 93]  oracle_ref  +2.11  head  +1.90  ang 101.3
  mix  39 k=3 ids=[18, 37, 12]  oracle_ref  +0.41  head  +0.23  ang  99.0
  mix  40 k=3 ids=[58, 55, 64]  oracle_ref  +2.93  head  -5.51  ang  25.2

| arm | SI-SDR median [95% CI] | SA-SDR |
|---|---|---|
| oracle_ref | +1.95 [+1.18, +2.90] | +2.10 |
| head_blind | -0.87 [-2.37, +0.72] | +1.57 |

paired head_blind - oracle_ref: -1.80 dB [-3.26, -0.42]
head angular error vs isolated-render reference: 62.0 deg [24.5, 86.8]
wrote runs/b4_real_eval.json
