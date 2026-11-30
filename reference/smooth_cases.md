# Smooth daily counts

By default (`smoothing = "ma7"`) the centred 7-day moving average, the
usual smoothing of daily counts before an epidemic model is fitted (it
removes a weekly reporting cycle); fewer days are averaged at the ends
of the series. Otherwise a Gaussian kernel smoother
([`stats::ksmooth`](https://rdrr.io/r/stats/ksmooth.html), normal
kernel) whose bandwidth is a fraction of the length of the series. The
fraction can be given, or chosen from the data in one of two ways.

## Usage

``` r
smooth_cases(
  cases,
  smoothing = "ma7",
  model = c("SEIR", "SIR"),
  ...,
  known = NULL,
  runs = 200L,
  cores = 1L,
  seed = 1L
)
```

## Arguments

- cases:

  Daily counts.

- smoothing:

  `"ma7"` (centred 7-day moving average, the default and the main
  smoothing of the paper), `"cv"` (Gaussian kernel, bandwidth chosen by
  cross-validation), `"calibration"` (bandwidth chosen by calibrating
  DeepIMC on held-out days), `"none"`, or a number between 0 and 1: the
  bandwidth of the Gaussian kernel as a fraction of the series (0.2 and
  0.5 are used in the paper).

- model:

  `"SEIR"` or `"SIR"` (for `smoothing = "calibration"`).

- ...:

  The known values for `smoothing = "calibration"`: `n`, `recov` and,
  for SEIR, `incub`.

- known:

  The known values as a list instead (for example from
  [`known_values()`](https://sima-njf.github.io/epiworldRcalibrate/reference/known_values.md)).

- runs:

  Model runs per fraction and set of days (`"calibration"`).

- cores:

  Processes for the model runs (`"calibration"`; forked, so 1 on
  Windows).

- seed:

  Random seed (`"calibration"`).

## Value

The smoothed counts, with the kernel's fraction in the attribute
`"bandwidth"` (0 for `"none"`, `NA` for `"ma7"`); with `"calibration"`,
the held-out score of every fraction tried in the attribute `"scores"`.

## Details

- `smoothing = "cv"`: from the counts themselves, by leave-one-out
  cross-validation (Wand and Jones, 1995, Kernel Smoothing): of the
  fractions from 2% to 100% of the series, the one whose kernel best
  predicts each day from the other days. It needs no model runs.

- `smoothing = "calibration"`: by calibrating DeepIMC on held-out days,
  as in the paper. For each of ten fractions from 2% to 100%, the counts
  are smoothed from every other day only, calibrated by DeepIMC
  ([`window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/window_calibrator.md))
  and run `runs` times with the agent-based model, and the runs are
  scored by the weighted interval score against the raw counts of the
  days left out; then the two sets of days swap. The fraction with the
  lowest mean held-out score is chosen and the counts are smoothed with
  it from all days. It needs the `model` and its known values (`n`,
  `recov` and, for SEIR, `incub`), 15 to 365 days, and 20 DeepIMC fits
  and `20 * runs` model runs (about two minutes on one core with the
  default 200 runs).

## Examples

``` r
y <- c(1, 3, 2, 6, 9, 7, 14, 18, 15, 25, 30, 22, 35, 41, 30, 44, 50, 38)
smooth_cases(y)
#>  [1]  3.000000  4.200000  4.666667  6.000000  8.428571 10.142857 13.428571
#>  [8] 16.857143 18.714286 22.714286 26.571429 28.285714 32.428571 36.000000
#> [15] 37.142857 39.666667 40.600000 40.500000
#> attr(,"bandwidth")
#> [1] NA
smooth_cases(y, "cv")
#>  [1]  3.205347  3.997239  5.102081  6.587190  8.488151 10.795109 13.456227
#>  [8] 16.389886 19.499551 22.689707 25.883028 29.018820 32.028062 34.805891
#> [15] 37.220536 39.154271 40.546155 41.410892
#> attr(,"bandwidth")
#> [1] 0.34
smooth_cases(y, 0.2)
#>  [1]  2.072448  2.741717  3.929141  5.692811  7.745501 10.127373 13.017930
#>  [8] 16.075733 19.323924 22.865252 26.012697 28.969989 32.402851 35.486243
#> [15] 38.103335 40.942367 42.823645 42.789889
#> attr(,"bandwidth")
#> [1] 0.2
if (FALSE) { # \dontrun{
smooth_cases(y, "calibration", model = "SEIR", known = known_values("COVID-19", "SEIR"))
} # }
```
