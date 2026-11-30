# Plot the fit of a window

The 95% band and median of
[`predict_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/predict_cases.md)
over the window (and `ahead` days after it) with the observed counts:
one panel per method for a `window_fits` list.

## Usage

``` r
# S3 method for class 'window_fit'
plot(x, ahead = 0L, future = NULL, n = 200L, ...)

# S3 method for class 'window_fits'
plot(x, ahead = 0L, future = NULL, n = 200L, ...)
```

## Arguments

- x:

  A `window_fit` or `window_fits` from
  [`calibrate_window()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_window.md).

- ahead:

  Days after the window to run the model on.

- future:

  Counts observed after the window (optional).

- n:

  Number of model runs.

- ...:

  Passed to
  [`plot_bands()`](https://sima-njf.github.io/epiworldRcalibrate/reference/plot_bands.md)
  (for example `ncol`).

## Value

Invisibly, the coverage and interval score of each band.
