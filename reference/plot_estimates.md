# Estimates with 95% ranges, by window and method

One panel per window: each method's estimate (point) and 95% range (bar,
when the method gives one), with the true value as an orange line when
known.

## Usage

``` r
plot_estimates(
  results,
  parameter = c("R0", "ptran", "crate"),
  windows = NULL,
  ncol = 3
)
```

## Arguments

- results:

  A data frame from
  [`compare_methods()`](https://sima-njf.github.io/epiworldRcalibrate/reference/compare_methods.md).

- parameter:

  `"R0"`, `"ptran"` or `"crate"`.

- windows:

  Which windows (values of `results$window`); at most 12 are shown.

- ncol:

  Number of panel columns.

## Value

Invisibly, `NULL`.
