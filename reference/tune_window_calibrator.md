# Tune the settings of an any-length BiLSTM

A hyperparameter search with Optuna (Python): each trial trains a
network for `epochs` epochs on `subset` of the training epidemics with
settings drawn from the search space (learning rate 1e-4 to `lr_max`,
batch size 32 to 256, hidden size 64 to 256, 1 to 3 layers, dropout 0 to
0.5) and is scored on the validation error, half R0 and half the
starting state; weak trials are stopped early. Several R sessions (for
example several GPU jobs) can share one search by using the same
`output_dir`.

## Usage

``` r
tune_window_calibrator(
  data,
  output_dir,
  n_trials = 40L,
  epochs = 20L,
  subset = 100000L,
  lr_max = 0.001,
  timeout = NULL,
  device = "auto",
  window_min = 15L
)
```

## Arguments

- data:

  A `window_data` object from
  [`simulate_window_data()`](https://sima-njf.github.io/epiworldRcalibrate/reference/simulate_window_data.md)
  (or the path of its folder).

- output_dir:

  Where the search is stored (`journal.log`, `trials.csv`,
  `best_params.json`).

- n_trials:

  Number of trials.

- epochs:

  Epochs per trial.

- subset:

  Number of epidemics used (the first ones).

- lr_max:

  Largest learning rate tried.

- timeout:

  Optional time limit in seconds.

- device:

  `"auto"`, `"cpu"` or `"cuda"`.

- window_min:

  Shortest window length in days (the longest is the simulated length,
  at most 365).

## Value

The best settings (a list), also saved as `best_params.json`.

## Details

The shipped models' settings come from 40 trials of 20 epochs on 100,000
epidemics, with windows of 30 to 365 days; the shipped networks were
then trained with these settings on windows of 15 to 365 days.
