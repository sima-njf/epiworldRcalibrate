# Score a band from predict_cases()

Score a band from predict_cases()

## Usage

``` r
score_band(
  band,
  y = band$observed[band$in_window],
  days = seq_along(y),
  what = c("new", "infected")
)
```

## Arguments

- band:

  A data frame from
  [`predict_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/predict_cases.md).

- y:

  The values to compare with: by default the observed window.

- days:

  Which days of the band (by default the days of `y`).

- what:

  `"new"` (daily new infectious) or `"infected"` (number infectious).

## Value

Coverage (%), mean band width, error of the median (mean absolute
difference) and interval score.
