# Build a calibration method by name

A single entry point for every search-based calibration method built
into this package (a trained BiLSTM is created separately, with
[`pretrained_sir_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/pretrained_sir_calibrator.md)
/
[`bilstm_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/bilstm_calibrator.md)).
Pick a method by name and supply the search range (`bounds`) and which
values are already known (`known_names`); everything else is forwarded
to that method's own tuning arguments through `...` - for example
`n_samples`/`burnin` for `"ABC-MCMC"`, or `maxiter` for `"DE"`.

## Usage

``` r
make_calibrator(
  method,
  simulator,
  bounds,
  known_names = character(),
  derive = NULL,
  ...
)
```

## Arguments

- method:

  One of `"ABC-MCMC"`, `"ABC-SMC"`, `"NelderMead"`, `"DE"`.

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

- ...:

  Extra tuning arguments for the chosen method.

## Value

A `calibrator` object.
