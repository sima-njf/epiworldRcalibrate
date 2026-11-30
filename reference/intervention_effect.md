# The epidemic without a measure: cases expected and averted

The fits to the two parts next to a cut give the reproduction number
before and after it. To see what changed at the cut, the fit to the part
before the cut is run on over the part after it, as if transmission had
not changed: `n` runs of the agent-based model from the state estimated
on the first day of the part before the cut, each with one of the
method's parameter draws. Compared with the counts observed after the
cut, the runs give the cases expected without the measure and the cases
averted, with 95% intervals.

## Usage

``` r
intervention_effect(
  fit,
  cut = NULL,
  interventions = NULL,
  outbreak = NULL,
  max_lag = 14L,
  n = 500L,
  early_days = 28L,
  seed = 1L
)
```

## Arguments

- fit:

  A `curve_fit` from
  [`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md),
  split so that a part starts at the cut.

- cut:

  The first day after the cut: a date or a day of the curve. By default
  the intervention cut found by
  [`find_intervention()`](https://sima-njf.github.io/epiworldRcalibrate/reference/find_intervention.md)
  from `interventions`.

- interventions, outbreak, max_lag:

  Passed to
  [`find_intervention()`](https://sima-njf.github.io/epiworldRcalibrate/reference/find_intervention.md)
  when `cut` is not given; `interventions` also labels the measure.

- n:

  Number of model runs.

- early_days:

  The cases averted are also given for the first `early_days` days after
  the cut.

- seed:

  Random seed.

## Value

An `intervention_effect`: `summary` (a one-row data frame: the cut, the
measure, the days before and after, R0 and the effective reproduction
number (Reff = R0 x the share susceptible on the first day of the part)
before and after, the cases observed after the cut, the cases expected
without the measure (median and 95% interval), and the cases averted and
their share, also over the first `early_days` days), `bands` (by day:
the observed counts, the band of each part's own fit, and the band
without the measure), and `match` (from
[`find_intervention()`](https://sima-njf.github.io/epiworldRcalibrate/reference/find_intervention.md),
if used). [`plot()`](https://rdrr.io/r/graphics/plot.default.html) shows
it.

## Details

This is a scenario of the model rather than a forecast: it assumes that
nothing but the measure changed at the cut. When the counts after the
cut approach the effective population `n`, the fit after the cut
describes an epidemic running out of susceptible people rather than one
changed by the measure; when the counts before the cut are few, the runs
may die out.

## Examples

``` r
if (FALSE) { # \dontrun{
nz <- subset(covid_waves_2020, region == "New Zealand")
fit <- calibrate_curve(nz$cases, nz$date, model = "SEIR", weekday = TRUE,
                       known = known_values("COVID-19", "SEIR"))
eff <- intervention_effect(fit, interventions = interventions, outbreak = "New Zealand COVID-19")
eff
plot(eff)
} # }
```
