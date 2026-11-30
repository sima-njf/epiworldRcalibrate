# Extract a point estimate from a calibration result

Works for both structured benchmark results and simple named numeric
outputs such as the BiLSTM adapter.

## Usage

``` r
calibration_estimate(x)
```

## Arguments

- x:

  A calibration result, such as a `window_fit` or the output of
  [`calibrate()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate.md).

## Value

A named numeric vector of estimates.
