# Simulate training data for an any-length BiLSTM

Simulates noise-free epidemics of `ModelSEIRCONN` / `ModelSIRCONN`
(every new infectious person counted) with parameters drawn from
`priors`, and writes the files
[`train_window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/train_window_calibrator.md)
and
[`tune_window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/tune_window_calibrator.md)
read: the parameters, the daily new infectious, and the log share in
each state at the start of each day. Each epidemic starts with a share
`preval` exposed (SEIR) or infectious (SIR), drawn on the log scale.
Epidemics with fewer than `min_cases` cases are dropped.

## Usage

``` r
simulate_window_data(
  model = c("SEIR", "SIR"),
  n_sims,
  output_dir,
  n_days = 365L,
  priors = NULL,
  min_cases = 20L,
  seed = 122L,
  cores = 1L
)
```

## Arguments

- model:

  `"SEIR"` or `"SIR"`.

- n_sims:

  Number of epidemics kept.

- output_dir:

  Where to write the files.

- n_days:

  Days simulated.

- priors:

  Named list of ranges (`c(min, max)`): `n`, `recov`, `crate`, `incub`
  (SEIR), `R0`, `preval`. Missing entries use the shipped models'
  ranges.

- min_cases:

  Minimum number of cases.

- seed:

  Random seed.

- cores:

  Number of cores (forked processes).

## Value

Invisibly, a `window_data` list with the model, the file paths and the
settings.

## Details

The shipped models used 1,000,000 epidemics of 365 days and the default
priors (about 2 hours on 32 cores for SEIR).
