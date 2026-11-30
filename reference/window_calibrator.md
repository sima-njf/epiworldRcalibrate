# The any-length BiLSTM calibrator for windows of daily new infections

Estimates R0, ptran, crate and the state on the first day of the window
(the shares exposed, infectious and recovered) from a window of daily
new infectious people of any length (15 to 365 days for the shipped
models) from any part of an epidemic. The package ships one SEIR and one
SIR model, each the average of 5 networks trained on 1,000,000
noise-free simulated epidemics of `ModelSEIRCONN` / `ModelSIRCONN`. Only
R0 = ptran x crate / recov can be learned from a curve: ptran and crate
are reported, but not separately reliable. If the contact rate is known
from other data (a contact survey such as POLYMOD), give it with the
known values, for example
`calibrate(cases, cal, n = 10000, recov = 1/7, incub = 5, crate = 8)`:
the fit then reports ptran = R0 x recov / crate, with the 95% range that
follows from that of R0, and its draws use that contact rate.

## Usage

``` r
window_calibrator(
  model = c("SEIR", "SIR"),
  model_dir = NULL,
  device = "auto",
  k = 500L,
  n_draws = 500L
)
```

## Arguments

- model:

  `"SEIR"` or `"SIR"`.

- model_dir:

  Directory of a trained model (made by
  [`train_window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/train_window_calibrator.md)).
  `NULL` uses the model shipped with the package.

- device:

  `"auto"`, `"cpu"` or `"cuda"`.

- k:

  Number of similar calibration windows for the R0 range.

- n_draws:

  Number of parameter draws kept for
  [`predict_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/predict_cases.md).

## Value

A `calibrator`;
[`calibrate()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate.md)
returns a `window_fit`.

## Details

The 95% R0 range comes from 100,000 simulated calibration windows: the
errors of the `k` windows whose estimates, known values and length are
closest to the new window. The same windows give `n_draws` parameter
sets (R0 and starting state) used by
[`predict_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/predict_cases.md).

Use with
[`calibrate()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate.md):
`calibrate(cases, window_calibrator("SEIR"), n = 5000, recov = 1/7, incub = 5)`.
