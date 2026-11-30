# Compare calibration methods on windows of daily new infections

Runs every calibrator on every window, then scores each fit with
[`predict_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/predict_cases.md):
coverage and interval score of the window and of the days after it, and,
when the truth is given, the errors of R0, ptran, crate and the starting
state.

## Usage

``` r
compare_methods(
  windows,
  model = c("SEIR", "SIR"),
  calibrators = NULL,
  method = "simulation",
  n = 500L,
  cores = 1L
)
```

## Arguments

- windows:

  A list of windows. Each is a list with `cases` (the daily new
  infections of the window), the known values (`n`, `recov`, and `incub`
  for SEIR), and optionally `future` (the counts after the window), the
  truth (`R0`, `ptran`, `crate`, and `state`: the shares at the window
  start, named like the estimates) and labels (single character values
  such as `wave` or `position`, copied to the result).
  [`real_data_windows()`](https://sima-njf.github.io/epiworldRcalibrate/reference/real_data_windows.md)
  makes such a list from the data shipped with the package.

- model:

  `"SEIR"` or `"SIR"`.

- calibrators:

  Named list of calibrators; by default DeepIMC (the BiLSTM) and the
  four standard baselines.

- method, n:

  Passed to
  [`predict_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/predict_cases.md).

- cores:

  Number of (window, method) pairs run in parallel (forked processes; 1
  on Windows). Calibrators that use Python (the BiLSTM) are fitted in
  the main process first, because torch can hang in a forked process;
  their predictions are still made in parallel.

## Value

A data frame with one row per window and method: the labels, the
estimates of R0, ptran and crate with their 95% ranges (when the method
gives one), the true values and absolute errors (when given), the
starting-state error (percentage points), coverage and interval score of
the window and of the days after it, seconds and model runs. See
[`plot_comparison()`](https://sima-njf.github.io/epiworldRcalibrate/reference/plot_comparison.md)
and
[`plot_estimates()`](https://sima-njf.github.io/epiworldRcalibrate/reference/plot_estimates.md).
