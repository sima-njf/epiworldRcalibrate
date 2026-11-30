# Compare methods: errors, coverage, interval score and time

One panel per measure, one row per method: a small point for each window
and a large point for the mean (blue: DeepIMC). Coverage has a line at
95%; time is on a log scale.

## Usage

``` r
plot_comparison(
  results,
  measures = c("R0_error", "state_error", "coverage", "interval_score", "coverage_ahead",
    "seconds"),
  ncol = 3
)
```

## Arguments

- results:

  A data frame from
  [`compare_methods()`](https://sima-njf.github.io/epiworldRcalibrate/reference/compare_methods.md).

- measures:

  Columns of `results` to show; those that are all `NA` are left out.

- ncol:

  Number of panel columns.

## Value

Invisibly, the means by method.
