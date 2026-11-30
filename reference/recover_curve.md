# Recover the epidemic curve from a calibration, and show it

Runs the agent-based model again over each part of a
[`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md)
fit, `n` times from the estimated state on the first day of the part
with parameters drawn from the method's uncertainty: the epidemic the
estimates imply (its median and 95% band), to compare with the observed
counts. With `run_on = TRUE` each part's fit is also run on over the
next part, as if the change at the breakpoint had not happened (the
epidemic without the change, for example without an intervention; see
also
[`intervention_effect()`](https://sima-njf.github.io/epiworldRcalibrate/reference/intervention_effect.md)).
No days after the curve are predicted. `recover_curve()` and
`run_epidemic()` are the same function.

## Usage

``` r
recover_curve(fit, n = 500L, run_on = FALSE, seed = 1L)

run_epidemic(fit, n = 500L, run_on = FALSE, seed = 1L)

# S3 method for class 'curve_run'
plot(
  x,
  interventions = NULL,
  smoothed = TRUE,
  main = NULL,
  xlab = "",
  ylab = "Daily count",
  ...
)
```

## Arguments

- fit:

  A `curve_fit` from
  [`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md).

- n:

  Number of runs per part.

- run_on:

  Also run each part's fit on over the next part.

- seed:

  Random seed.

- x:

  A `curve_run`.

- interventions:

  Known measures to mark: a data frame with `date` and `measure` (and
  `kind`: restrictions in orange, relaxations in green), such as a
  subset of
  [interventions](https://sima-njf.github.io/epiworldRcalibrate/reference/interventions.md),
  or dates. They are numbered at the top of the plot and listed under
  it.

- smoothed:

  Also draw the smoothed counts that were calibrated.

- main, xlab, ylab:

  Title and axis labels.

- ...:

  Passed to [`plot()`](https://rdrr.io/r/graphics/plot.default.html).

## Value

A `curve_run`: a data frame with, for each part and day, the date, the
observed count, and the median and 95% band of the daily new infectious
(`what = "fit"`, and `what = "run on"` over the next part); plot it with
[`plot()`](https://rdrr.io/r/graphics/plot.default.html), which can also
mark known measures.

## Examples

``` r
if (FALSE) { # \dontrun{
fit <- calibrate_curve(sars_hongkong_2003$cases, sars_hongkong_2003$date, model = "SEIR",
                       known = known_values("SARS", "SEIR"))
run <- recover_curve(fit, run_on = TRUE)
plot(run, interventions = subset(interventions, outbreak == "Hong Kong SARS 2003"))
} # }
```
