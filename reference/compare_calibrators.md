# Compare calibration methods on the same observation

Every method is run on the same observed series and known parameters.
Optional truth gives parameter-recovery metrics. Optional simulator
gives a reconstruction RMSE using the calibrated point estimate.

## Usage

``` r
compare_calibrators(
  observed,
  calibrators,
  known = list(),
  truth = NULL,
  simulator = NULL,
  reconstruct = NULL,
  n_reps = 1L,
  seed = 123L
)
```

## Arguments

- observed:

  Numeric observed series.

- calibrators:

  Named list of `calibrator` objects.

- known:

  Named list of known parameters passed to every calibrator.

- truth:

  Optional named vector of true parameters.

- simulator:

  Optional simulator used to reconstruct a fitted curve.

- reconstruct:

  Optional function(estimate, known, simulator, seed) that returns one
  reconstructed curve. Use this when the point estimate contains derived
  parameters or must be mapped before simulation.

- n_reps:

  Number of reconstruction replicates. The pointwise median curve is
  compared with the observation.

- seed:

  Reconstruction seed.

## Value

A `calibrator_comparison` object.
