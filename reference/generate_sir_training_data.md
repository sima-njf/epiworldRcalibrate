# Generate the built-in SIR training bank

Generate the built-in SIR training bank

## Usage

``` r
generate_sir_training_data(
  n_sims = 5000,
  ndays = 60,
  seed = 122,
  priors = NULL,
  save = FALSE,
  name = "sir",
  output_dir = tempdir(),
  keep_day_zero = TRUE
)
```

## Arguments

- n_sims:

  Number of simulated parameter sets.

- ndays:

  Number of simulated days. Historical SIR output contains `ndays + 1`
  values including day zero.

- seed:

  Master random seed.

- priors:

  Optional prior overrides passed to
  [`sir_simulator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/sir_simulator.md).

- save:

  If TRUE, save the bank as CSV files in `output_dir`.

- name:

  File/model label.

- output_dir:

  Directory the CSV files are written to when `save = TRUE`.

- keep_day_zero:

  Passed to
  [`sir_simulator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/sir_simulator.md).
