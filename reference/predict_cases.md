# Predict daily cases from a window fit

Turns a `window_fit` (from
[`calibrate()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate.md)
with
[`window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/window_calibrator.md)
or
[`window_baselines()`](https://sima-njf.github.io/epiworldRcalibrate/reference/window_baselines.md))
into 95% bands of the daily new infectious people and of the number
currently infectious, for the window and `ahead` days after it.

## Usage

``` r
predict_cases(
  fit,
  ahead = 0L,
  method = c("simulation", "renewal"),
  n = 500L,
  initial_state = c("fitted", "renewal"),
  seed = 1L
)
```

## Arguments

- fit:

  A `window_fit`.

- ahead:

  Days to predict after the window.

- method:

  `"simulation"` or `"renewal"`.

- n:

  Number of runs or draws.

- initial_state:

  `"fitted"` or `"renewal"`.

- seed:

  Random seed.

## Value

A data frame with `day`, whether the day is in the window, the observed
count (in the window), and the median, lower and upper 95% limits of the
daily new infectious (`new_*`) and the number infectious (`infected_*`).

## Details

- `method = "simulation"`: `n` runs of `ModelSEIRCONN` / `ModelSIRCONN`
  from the estimated starting state, with parameters drawn from the
  method's uncertainty (the BiLSTM's R0 range, the ABC posterior; one
  parameter set for DE and Nelder-Mead).

- `method = "renewal"`: the renewal equation
  `C_t = R0 (S_(t-1) / n) sum_k g_k C_(t-k)` (g: the model's generation
  interval), one curve per draw, with a Poisson count around it on each
  day. It gives the model's average curve and is about 200 times faster.

`initial_state = "renewal"` works out the starting state (the initial
cases) by the renewal equation instead of using the fitted one: with R0
fixed at 30 values from the fit's R0 range, the shares that bring the
renewal curve closest to the observed window.
