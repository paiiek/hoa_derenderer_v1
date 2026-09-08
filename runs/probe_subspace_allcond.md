# Is the close-source wall in the evidence, or only in the beamformer?

order 5, n=96 scenes with k>=2, seed0=30000000, full rho/DRR sweep.

## Merged into one lobe (no dip between the two true directions)

Lower is better. This is the wall: at 98-99% no estimator can separate them.

| spectrum | close (<30 deg) | far (>=30 deg) |
|---|---|---|
| BARTLETT | 99% of 3886 | 24% of 33581 |
| MUSIC k=2 | 87% of 3886 | 11% of 33581 |
| MUSIC k=3 | 84% of 3886 | 7% of 33581 |

(close: 7% of frames vacuous -- midpoint quantises onto a source cell; excluded above)

(far: 0% of frames vacuous -- midpoint quantises onto a source cell; excluded above)

## Two-peak readout error off the raw spectrum (deg, median [95% CI])

The wall's practical consequence: picking two peaks off a merged lobe.

| spectrum | close | far |
|---|---|---|
| BARTLETT | 9.6 [9.5, 9.8] (n=4183) | 45.7 [45.4, 46.0] (n=33581) |
| MUSIC k=2 | 8.3 [8.1, 8.6] (n=4183) | 30.2 [29.7, 30.9] (n=33581) |
| MUSIC k=3 | 8.1 [7.8, 8.2] (n=4183) | 27.6 [26.9, 28.2] (n=33581) |

GO if MUSIC's close-pair merge rate drops well below Bartlett's AND the
far column does not get worse. NO-GO if it merges just as often --
then the wall is the array, not the beamformer, and the method leg moves on.
