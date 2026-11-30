# Create the current epiworldR SIR simulator

`parameters$preval` is the share of the population initially infected.
To start mid-epidemic, `parameters` may also hold `start_recovered`, the
share initially recovered. With `parameters$report_rate`, the curve
holds reported cases, as in
[`seir_simulator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/seir_simulator.md).

## Usage

``` r
sir_simulator(ndays = 60, priors = NULL, keep_day_zero = TRUE)
```

## Arguments

- ndays:

  Number of simulated days. The current SIR adapter preserves the
  historical day-zero convention and returns `ndays + 1` values.

- priors:

  Optional named list overriding the default prior ranges (`c(min, max)`
  each): `n`, `recov`, `preval`, `crate`, `R0`. Optional extras, as in
  [`seir_simulator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/seir_simulator.md):
  `report_rate` and `overdispersion`, drawn log-uniformly, and
  `weekday_sd`, drawn uniformly.

- keep_day_zero:

  If TRUE (the historical convention), the curve starts with day 0, the
  number initially infected, followed by new infections on days 1 to
  `ndays` (`ndays + 1` values). If FALSE, the curve holds only new
  infections on days 1 to `ndays`, like the SEIR adapter.
