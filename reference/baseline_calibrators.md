# Create the standard comparison baselines

Returns ABC-MCMC, ABC-SMC, Nelder-Mead, and Differential Evolution
calibrators. Add the user's primary method (e.g. BiLSTM or Transformer)
to this list before calling
[`compare_calibrators()`](https://sima-njf.github.io/epiworldRcalibrate/reference/compare_calibrators.md).

## Usage

``` r
baseline_calibrators(
  simulator,
  bounds,
  known_names = character(),
  derive = NULL,
  type = simulator$type,
  abc_mcmc_args = list(),
  abc_smc_args = list(),
  nm_args = list(),
  de_args = list()
)
```

## Arguments

- simulator:

  A `simulator` object.

- bounds:

  Search range for each parameter being calibrated.

- known_names:

  Names of parameters supplied at
  [`calibrate()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate.md)
  time instead of being searched over.

- derive:

  Optional `function(estimate, known)` adding derived parameters (e.g.
  R0) to the result.

- type:

  Label of the epidemic model (by default that of `simulator`).

- abc_mcmc_args, abc_smc_args, nm_args, de_args:

  Extra tuning arguments for each method, passed to
  [`make_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/make_calibrator.md).

## Value

A named list of four `calibrator` objects.
