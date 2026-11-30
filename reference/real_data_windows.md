# Windows of real data for calibrate() and compare_methods()

Cuts windows of the given lengths from the beginning, the middle
(centered on the peak of the 7-day average) and the end of each wave in
[real_data_waves](https://sima-njf.github.io/epiworldRcalibrate/reference/real_data_waves.md),
as in the report. With the defaults it returns the report's 315 windows
(270 from US states, 45 from Utah and Baltimore). Windows longer than a
wave are skipped.

## Usage

``` r
real_data_windows(
  waves = NULL,
  lengths = c(30L, 60L, 90L),
  positions = c("beginning", "middle", "end"),
  ahead = 14L
)
```

## Arguments

- waves:

  Names from `real_data_waves$wave`; `NULL` for all.

- lengths:

  Window lengths (days).

- positions:

  Any of `"beginning"`, `"middle"`, `"end"`.

- ahead:

  Days after the window kept as `future` (where the data continue).

## Value

A named list of windows, each with `cases`, `future`, the known values
`n`, `recov` and `incub`, the labels `wave`, `group`, `disease` and
`position`, and `time` (the dates of the window).

## Examples

``` r
windows <- real_data_windows("New York Omicron 2021-22", lengths = 60)
w <- windows[[1]]
if (FALSE) { # \dontrun{
fit <- calibrate(w$cases, window_calibrator("SEIR"), n = w$n, recov = w$recov, incub = w$incub)
results <- compare_methods(windows, "SEIR", cores = 3)
} # }
```
