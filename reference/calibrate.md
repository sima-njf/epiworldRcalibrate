# Calibrate observed data

This function is deliberately model- and method-agnostic. All details
are supplied by the `calibrator` object.

## Usage

``` r
calibrate(daily_cases, calibrator, ...)
```

## Arguments

- daily_cases:

  Observed epidemic curve or other input expected by the calibrator.

- calibrator:

  A `calibrator` object.

- ...:

  Additional arguments passed to all three calibrator steps.

## Value

The post-processed calibration result.
