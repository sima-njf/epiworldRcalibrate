# Find the breakpoint of a curve that follows a known measure

The breakpoints are estimated from the counts alone
([`split_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/split_curve.md))
and then compared with the dates of the known restrictions. A breakpoint
is an *intervention cut* when it comes 0 to `max_lag` days after a known
restriction (by default 14 days, the longest incubation period of
COVID-19, as in Boudou et al. 2021) and the growth rate falls there; of
several, the one where the growth rate falls most is chosen, matched to
the latest restriction before it.

## Usage

``` r
find_intervention(x, interventions, outbreak = NULL, max_lag = 14L)
```

## Arguments

- x:

  A `curve_split`
  ([`split_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/split_curve.md))
  or a `curve_fit`
  ([`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md)
  with `split = TRUE`).

- interventions:

  Known measures: a data frame with `date`, `measure` and `kind` (only
  `"restriction"` rows are used), such as
  [interventions](https://sima-njf.github.io/epiworldRcalibrate/reference/interventions.md),
  or dates.

- outbreak:

  Optional: keep only the rows of `interventions` with this `outbreak`
  (for example `"New Zealand COVID-19"`).

- max_lag:

  Longest delay, in days, from a measure to the breakpoint.

## Value

An `intervention_match` data frame, one row per breakpoint: its day and
date, the growth rate per day before and after it and the change, the
latest restriction 0 to `max_lag` days before it (date, measure and
delay), whether it qualifies (a restriction before it and a fall in
growth), and which one is `chosen`.

## Examples

``` r
data(covid_waves_2020); data(interventions)
nz <- subset(covid_waves_2020, region == "New Zealand")
s <- split_curve(nz$cases, nz$date, weekday = TRUE)
find_intervention(s, interventions, outbreak = "New Zealand COVID-19")
#>  breakpoint_day breakpoint growth_before growth_after change measure_date
#>              29 2020-03-29         0.295       -0.117 -0.412   2020-03-25
#>                          measure lag_days qualifies chosen
#>  Non-essential workplaces closed        4      TRUE   TRUE
#> Intervention cut: 2020-03-29 - 4 days after 2020-03-25 ( Non-essential workplaces closed ); growth +0.295 -> -0.117 per day.
```
