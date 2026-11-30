# Create the original pretrained SIR BiLSTM calibrator

This is a compatibility adapter for the already-trained 61-day SIR
model. It is separate from the generic BiLSTM engine because the
original checkpoint used its own architecture and saved scalers.

## Usage

``` r
pretrained_sir_calibrator(model_dir = NULL)
```

## Arguments

- model_dir:

  Directory of the model; `NULL` uses the one shipped with the package.

## Value

A `calibrator`; use it with
[`calibrate()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate.md)
and the known values `n` and `recov`.
