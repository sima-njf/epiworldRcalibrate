# Generate the built-in SEIR training bank

Generate the built-in SEIR training bank

## Usage

``` r
generate_seir_training_data(
  n_sims = 20000,
  ndays = 365,
  seed = 122,
  priors = NULL,
  save = FALSE,
  name = "seir",
  output_dir = tempdir()
)
```

## Arguments

- n_sims:

  Number of simulated parameter sets.

- ndays:

  Number of returned incidence days.

- seed:

  Master random seed.

- priors:

  Optional prior overrides passed to
  [`seir_simulator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/seir_simulator.md).

- save:

  If TRUE, save the bank as CSV files in `output_dir`.

- name:

  File/model label.

- output_dir:

  Directory the CSV files are written to when `save = TRUE`.
