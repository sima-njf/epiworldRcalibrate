# Calibrate a whole epidemic curve, with or without smoothing and splitting

A model with constant parameters cannot follow a curve whose course
changes (an intervention, a change in behaviour, a new variant). With
`split = TRUE` the curve is split where its growth rate changes
([`split_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/split_curve.md));
each part is smoothed on its own
([`smooth_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/smooth_cases.md))
and calibrated in its own window by DeepIMC or one of the standard
methods
([`calibrate_window()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_window.md)).
Splitting first keeps the smoothing from carrying the counts of one part
into the next. With `split = FALSE` the whole curve is one window; with
`smoothing = FALSE` (or `"none"`) the raw counts are calibrated.

## Usage

``` r
calibrate_curve(
  cases,
  dates = NULL,
  model = c("SEIR", "SIR"),
  method = "DeepIMC",
  split = TRUE,
  smoothing = "ma7",
  ...,
  known = NULL,
  weekday = FALSE,
  max_breakpoints = 5L,
  min_days = 15L,
  settings = list(),
  abc_distance = c("summary", "curve"),
  smoothing_runs = 200L,
  cores = 1L,
  seed = 1L
)
```

## Arguments

- cases:

  Daily counts.

- dates:

  Optional dates of the counts (class `Date`).

- model:

  `"SEIR"` or `"SIR"`.

- method:

  `"DeepIMC"` (default), `"ABC_SMC"`, `"ABC_MCMC"`, `"DE"`,
  `"NELDERMEAD"` (any spelling, see
  [`calibrate_window()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_window.md)),
  or a calibrator.

- split:

  `TRUE` (split by segmented regression), `FALSE` (the whole curve in
  one window), or the days (positions or dates) at which new parts
  start.

- smoothing:

  `TRUE` or `"ma7"` (centred 7-day moving average, the default and the
  main smoothing of the paper), `FALSE` or `"none"` (the raw counts),
  `"cv"` (Gaussian kernel, bandwidth chosen by cross-validation of the
  counts), `"calibration"` (bandwidth chosen by calibrating DeepIMC on
  held-out days; see
  [`smooth_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/smooth_cases.md)),
  or a fraction of each part for the Gaussian kernel (for example 0.2).
  With `"calibration"` the bandwidth of each part is always chosen with
  DeepIMC, whatever the `method`, and the part smoothed with it is
  calibrated by `method`; it takes about two minutes per part on one
  core.

- ...:

  The known values: `n`, `recov` and, for SEIR, `incub`; and optionally
  `crate`, the contact rate per day if it is known from other data (a
  contact survey): ptran = R0 x recov / crate is then reported for each
  part (the curve alone cannot separate ptran from crate).

- known:

  The known values as a list instead (for example from
  [`known_values()`](https://sima-njf.github.io/epiworldRcalibrate/reference/known_values.md));
  values in `...` replace those in `known`.

- weekday, max_breakpoints, min_days:

  Passed to
  [`split_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/split_curve.md).
  Use `weekday = TRUE` for counts by date of report, which have a weekly
  cycle.

- settings, abc_distance:

  Passed to
  [`calibrate_window()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_window.md).

- smoothing_runs:

  Model runs per bandwidth and set of days when
  `smoothing = "calibration"`.

- cores:

  Processes for those model runs (forked, so 1 on Windows).

- seed:

  Random seed, set before each part.

## Value

A `curve_fit`: `parts` (each part's days, cases, bandwidth, R0 with its
95% range, effective reproduction number on its first day, ptran, crate
and seconds), `fits` (the `window_fit` of each part), `split` (the
[`split_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/split_curve.md)
result, if any), the counts, the `smoothed` counts that were calibrated
and, with `smoothing = "calibration"`, `bandwidth_scores` (the held-out
score of every bandwidth tried for each part).
[`plot()`](https://rdrr.io/r/graphics/plot.default.html) shows the curve
the fits imply
([`recover_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/recover_curve.md)).

## Details

The counts are read as the daily new infections (or cases, or
admissions) of an effective population of `n` people; give the known
values of the disease: `n`, `recov` (1 / infectious period) and, for
SEIR, `incub` (the latent period in days), or
`known = known_values("COVID-19", "SEIR")`. Each part needs 15 to 365
days for DeepIMC, and at most `n` cases (the model cannot infect more
people than it has); other parts are skipped with a warning. The paper
treats every curve as the epidemic of an effective population of
`n = 10000`, the range the networks were trained on.

## Examples

``` r
if (FALSE) { # \dontrun{
data(sars_hongkong_2003)
kv <- known_values("SARS", "SEIR")
# Split by segmented regression, each part smoothed by the 7-day average
y <- sars_hongkong_2003$cases
d <- sars_hongkong_2003$date
fit <- calibrate_curve(y, d, model = "SEIR", known = kv)
fit
plot(fit)
# One window, raw counts, differential evolution
fit_de <- calibrate_curve(y, d, model = "SEIR", method = "DE", split = FALSE,
                          smoothing = FALSE, known = kv)
} # }
```
