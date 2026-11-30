# Train an any-length BiLSTM for windows of daily new infections

Trains one network per seed on data from
[`simulate_window_data()`](https://sima-njf.github.io/epiworldRcalibrate/reference/simulate_window_data.md):
inputs are random windows of 15 to 365 days inside the informative part
of each epidemic (before the first week without new infections), log(1 +
count), and the known values; outputs are ptran, R0 and the log shares
in each state at the window start. Then simulates `n_calib` more
epidemics, cuts one random window from each, and stores the networks'
errors on them for the R0 range of
[`window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/window_calibrator.md).
The result can be used with
`window_calibrator(model, model_dir = output_dir)`.

## Usage

``` r
train_window_calibrator(
  data,
  output_dir,
  seeds = c(122L, 1L, 2L, 3L, 4L),
  hyperparameters = NULL,
  epochs = 50L,
  lr_schedule = "cosine",
  window_min = 15L,
  window_max = NULL,
  n_calib = 100000L,
  device = "auto",
  resume = TRUE,
  cores = 1L
)
```

## Arguments

- data:

  A `window_data` object from
  [`simulate_window_data()`](https://sima-njf.github.io/epiworldRcalibrate/reference/simulate_window_data.md)
  (or the path of its folder).

- output_dir:

  Where to save the networks and the calibration windows.

- seeds:

  One network per seed.

- hyperparameters:

  List with `learning_rate`, `batch_size`, `hidden_size`, `num_layers`,
  `dropout` (for example the result of
  [`tune_window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/tune_window_calibrator.md)),
  or the path of its JSON file. `NULL` uses the shipped models'
  settings.

- epochs, lr_schedule, device, resume:

  Passed to
  [`train_bilstm_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/train_bilstm_calibrator.md).
  With `resume = TRUE` a stopped run continues from its last epoch.

- window_min, window_max:

  Range of window lengths (by default 15 days to the simulated length,
  at most 365).

- n_calib:

  Number of calibration windows for the R0 range.

- cores:

  Cores for simulating the calibration windows.

## Value

Invisibly, `output_dir`.

## Details

The shipped models used 5 seeds, 50 epochs, the tuned settings and a
cosine learning-rate schedule; each network took about 4 hours on a
recent GPU for SEIR.
