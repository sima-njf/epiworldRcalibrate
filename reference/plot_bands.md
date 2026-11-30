# Plot the 95% bands of several methods

One panel per method: the band and median of
[`predict_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/predict_cases.md),
the observed window (filled points) and, if given, the counts after it
(open points), with the coverage and interval score of the window (and
of the days after it).

## Usage

``` r
plot_bands(
  bands,
  future = NULL,
  what = c("new", "infected"),
  truth = NULL,
  ncol = min(3, length(bands)),
  xlab = "day of the window",
  ylab = NULL
)
```

## Arguments

- bands:

  A data frame from
  [`predict_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/predict_cases.md),
  or a named list of them (names: the methods).

- future:

  Counts after the window (optional).

- what:

  `"new"` (daily new infectious) or `"infected"` (number infectious;
  then give the true values in `truth`).

- truth:

  Values to show instead of the observed counts (for example the true
  number infectious of a simulated epidemic), covering the window and
  the days after it.

- ncol:

  Number of panel columns.

- xlab, ylab:

  Axis labels.

## Value

Invisibly, a data frame of the scores shown.

## Examples

``` r
if (FALSE) { # \dontrun{
bands <- lapply(fits, predict_cases, ahead = 14)
plot_bands(bands, future = after_window)
} # }
```
