# Is the close-source wall in the evidence, or only in the beamformer?

order 5, n=96 scenes with k>=2, seed0=30000000, anechoic, uncorrelated.

## Merged into one lobe (no dip between the two true directions)

Lower is better. This is the wall: at 98-99% no estimator can separate them.

| spectrum | close (<30 deg) | far (>=30 deg) |
|---|---|---|
| BARTLETT | 99% of 3087 | 25% of 24844 |
| MUSIC k=2 | 67% of 3087 | 3% of 24844 |
| MUSIC k=3 | 47% of 3087 | 1% of 24844 |

(close: 7% of frames vacuous -- midpoint quantises onto a source cell; excluded above)

(far: 0% of frames vacuous -- midpoint quantises onto a source cell; excluded above)

## Two-peak readout error off the raw spectrum (deg, median [95% CI])

The wall's practical consequence: picking two peaks off a merged lobe.

| spectrum | close | far |
|---|---|---|
| BARTLETT | 10.4 [10.2, 10.5] (n=3317) | 48.4 [48.1, 48.8] (n=24844) |
| MUSIC k=2 | 5.8 [5.4, 6.4] (n=3317) | 4.1 [4.0, 4.2] (n=24844) |
| MUSIC k=3 | 4.6 [4.5, 4.8] (n=3317) | 4.3 [4.2, 4.4] (n=24844) |

GO if MUSIC's close-pair merge rate drops well below Bartlett's AND the
far column does not get worse. NO-GO if it merges just as often --
then the wall is the array, not the beamformer, and the method leg moves on.
