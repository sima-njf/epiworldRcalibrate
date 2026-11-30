# Real epidemic curves: smoothing, splitting and recovering the curve

A real epidemic curve is not one window with constant parameters: people
change their behaviour, measures are taken and lifted, reporting has a
weekly cycle. This vignette shows how
[`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md)
handles a whole curve:

- **smoothing**: the counts can be smoothed before they are calibrated
  (by default with a centred 7-day moving average) or used as they are;
- **splitting**: the curve can be split where its growth rate changes
  (segmented regression), and each part calibrated on its own, or
  calibrated in one window;
- **recovering the curve**:
  [`recover_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/recover_curve.md)
  runs the agent-based model again from each part’s estimates, to show
  the epidemic the estimates imply against the counts.

It uses the real data that come with the package.
[`vignette("calibrating-windows")`](https://sima-njf.github.io/epiworldRcalibrate/articles/calibrating-windows.md)
introduces the five calibration methods, and
[`vignette("interventions")`](https://sima-njf.github.io/epiworldRcalibrate/articles/interventions.md)
uses the splits to study interventions.

``` r

library(epiworldRcalibrate)
```

## The data in the package

Every dataset is loaded with
[`data()`](https://rdrr.io/r/utils/data.html):

| Dataset | What | Days |
|----|----|----|
| `flu_baltimore_1918` | influenza cases, Baltimore, 1918 | 92 |
| `sars_hongkong_2003` | SARS cases, Hong Kong, 2003 | 107 |
| `sars_toronto_2003` | SARS cases, Toronto, 2003 | 110 |
| `mers_korea_2015` | MERS cases, South Korea, 2015 | 36 |
| `ebola_sierraleone_2014` | Ebola cases, Sierra Leone, 2014-15 | 483 |
| `ebola_kikwit_1995` | Ebola cases, Kikwit, 1995 | 192 |
| `smallpox_kosovo_1972` | smallpox cases, Kosovo, 1972 | 57 |
| `flu_pennsylvania_2009` | influenza cases in a school, Pennsylvania, 2009 | 32 |
| `measles_hagelloch_1861` | measles cases, Hagelloch, 1861 | 87 |
| `covid_admissions_utah` | COVID-19 hospital admissions, Utah, 2020-25 | 1,888 |
| `admissions_utah` | influenza and COVID-19 admissions, Utah, 2020-24 | 1,500 |
| `covid_utah` | COVID-19 cases, Utah, 2020-25 | 1,876 |
| `covid_us_states` | COVID-19 cases, US states, 2020-23 | 1,143 per state |
| `covid_waves_2020` | 27 COVID-19 waves of 2020 | 46 to 153 per wave |
| `interventions` | dated measures of these outbreaks | 117 measures |
| `disease_parameters` | incubation period and serial interval of each disease |  |

``` r

data(sars_hongkong_2003)
head(sars_hongkong_2003)
#>         date cases
#> 1 2003-02-15     1
#> 2 2003-02-16     0
#> 3 2003-02-17     0
#> 4 2003-02-18     1
#> 5 2003-02-19     0
#> 6 2003-02-20     0
```

``` r

show <- list(`Baltimore influenza 1918` = flu_baltimore_1918, `Hong Kong SARS 2003` = sars_hongkong_2003,
             `Toronto SARS 2003` = sars_toronto_2003, `Kikwit Ebola 1995` = ebola_kikwit_1995,
             `Kosovo smallpox 1972` = smallpox_kosovo_1972, `Hagelloch measles 1861` = measles_hagelloch_1861)
op <- par(mfrow = c(2, 3), mar = c(3, 3.5, 2.5, 0.5), las = 1)
for (nm in names(show)) {
  d <- show[[nm]]
  plot(if (is.null(d$date)) d$day else d$date, d$cases, type = "h", col = "#2a78d6", main = nm, xlab = "", ylab = "",
       cex.main = 0.95)
}
```

![plot of chunk data-plot](figures/curves-data-plot-1.png)

``` r

par(op)
```

## Known values and the effective population

Besides the counts, the models need the known values of the disease
([`vignette("calibrating-windows")`](https://sima-njf.github.io/epiworldRcalibrate/articles/calibrating-windows.md)).
[`known_values()`](https://sima-njf.github.io/epiworldRcalibrate/reference/known_values.md)
gives those of the paper, from the incubation period and serial interval
in `disease_parameters`:

``` r

disease_parameters[, 1:4]
#>     disease incubation serial_interval serial_interval_sd
#> 1  COVID-19        5.2             7.5                3.4
#> 2 influenza        1.4             2.6                1.5
#> 3      SARS        6.4             8.4                3.8
#> 4     Ebola       11.4            15.3                9.3
#> 5      MERS        6.7            12.6                2.8
#> 6  smallpox       12.0            22.4                6.1
#> 7   measles       12.5            14.9                3.9
kv <- known_values("SARS", "SEIR")
kv
#> $n
#> [1] 10000
#> 
#> $recov
#> [1] 0.25
#> 
#> $incub
#> [1] 6.4
```

The networks were trained on populations of 5,000 to 10,000 people. As
in the paper, every curve is read as the epidemic of an *effective
population* of 10,000: the people who could be reached by the outbreak
the counts come from. A part of a curve with more cases than that cannot
be calibrated and is skipped with a warning.

## Splitting a curve

[`split_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/split_curve.md)
fits a negative binomial regression of the daily counts on time whose
slope (the growth rate of the log counts per day) changes at breakpoints
(Muggeo 2003; Kuechenhoff et al. 2021). The number of breakpoints, 0 to
5, is chosen by BIC among the fits whose parts all have at least 15
days.

``` r

s <- split_curve(sars_hongkong_2003$cases, sars_hongkong_2003$date)
s
#> Segmented regression: 3 breakpoints (chosen by BIC), 4 parts
#>  day       date growth_before growth_after
#>   23 2003-03-09         0.231        0.080
#>   40 2003-03-26         0.080       -0.060
#>   90 2003-05-15        -0.060       -0.078
#>  part start end       from         to days cases
#>     1     1  22 2003-02-15 2003-03-08   22    58
#>     2    23  39 2003-03-09 2003-03-25   17   539
#>     3    40  89 2003-03-26 2003-05-14   50   844
#>     4    90 107 2003-05-15 2003-06-01   18    26
```

[`plot()`](https://rdrr.io/r/graphics/plot.default.html) shows the
counts, the regression and the growth rate of each part; `interventions`
marks the known measures (here the ones in the package for Hong Kong):

``` r

hk <- subset(interventions, outbreak == "Hong Kong SARS 2003")
data.frame(date = hk$date, measure = substr(hk$measure, 1, 75), kind = hk$kind)
#>         date                                                                     measure        kind
#> 1 2003-03-10 Prince of Wales Hospital closes Ward 8A to admission, discharge and visitin restriction
#> 2 2003-03-27 SARS made a notifiable disease; hospitals stop visits to SARS patients and  restriction
#> 3 2003-03-29 Classes suspended in all schools (until 21 April); health declarations at t restriction
#> 4 2003-03-31 Amoy Gardens Block E isolated; close contacts must stay home and report dai restriction
#> 5 2003-04-03             No visiting in all acute hospital wards; in-patients wear masks restriction
#> 6 2003-04-10                    Home quarantine of household contacts of confirmed cases restriction
#> 7 2003-04-25           Home quarantine extended to household contacts of suspected cases restriction
par(mar = c(7, 4, 3, 1))
plot(s, interventions = hk, main = "Hong Kong SARS 2003")
```

![plot of chunk split-plot](figures/curves-split-plot-1.png)

For counts by date of report, which have a weekly cycle, use
`weekday = TRUE` to add day-of-week effects to the regression.

## Calibrating a curve: with or without smoothing, with or without splitting

[`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md)
does the split, the smoothing and the calibration. Its two switches are
`split` (`TRUE`, `FALSE`, or the days at which new parts start) and
`smoothing` (`TRUE` or `"ma7"` for the 7-day moving average, `FALSE` or
`"none"` for the raw counts, or the other smoothers of
[`smooth_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/smooth_cases.md)).
Here are the four combinations with DeepIMC:

``` r

y <- sars_hongkong_2003$cases; d <- sars_hongkong_2003$date
fits <- list(
  `split, smoothed`     = calibrate_curve(y, d, model = "SEIR", split = TRUE,  smoothing = TRUE,  known = kv),
  `split, raw`          = calibrate_curve(y, d, model = "SEIR", split = TRUE,  smoothing = FALSE, known = kv),
  `one window, smoothed` = calibrate_curve(y, d, model = "SEIR", split = FALSE, smoothing = TRUE,  known = kv),
  `one window, raw`     = calibrate_curve(y, d, model = "SEIR", split = FALSE, smoothing = FALSE, known = kv))
fits$`split, smoothed`
#> DeepIMC calibration of a 107 day SEIR curve in 4 parts (split by segmented regression) ; smoothing: 7-day moving average 
#>  part       from         to days cases   R0 R0_lower R0_upper  Reff seconds
#>     1 2003-02-15 2003-03-08   22    58 3.94    3.650     4.25 3.930   5.170
#>     2 2003-03-09 2003-03-25   17   539 2.35    1.950     2.78 2.310   0.110
#>     3 2003-03-26 2003-05-14   50   844 1.63    0.760     2.05 0.527   0.077
#>     4 2003-05-15 2003-06-01   18    26 2.05    0.306     4.19 0.972   0.058
#> R0 = ptran x crate / recov; Reff = R0 x the share susceptible on the first day of the part.
fits$`one window, raw`
#> DeepIMC calibration of a 107 day SEIR curve in 1 part  ; smoothing: none (raw counts) 
#>  part       from         to days cases  R0 R0_lower R0_upper Reff seconds
#>     1 2003-02-15 2003-06-01  107  1470 2.6     2.45     2.73 2.59   0.077
#> R0 = ptran x crate / recov; Reff = R0 x the share susceptible on the first day of the part.
```

Each part has its own R0 with a 95% range and its own effective
reproduction number on its first day (`Reff`, R0 times the share still
susceptible).

## Recovering the curve

[`recover_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/recover_curve.md)
runs the agent-based model 500 times over each part, from the part’s
estimated starting state with parameters drawn from its uncertainty. Its
median and 95% band are the epidemic the estimates imply; if the
calibration is good, they follow the observed counts.

``` r

runs <- lapply(fits, recover_curve)
op <- par(mfrow = c(2, 2), mar = c(3, 4, 3, 1))
for (nm in names(runs)) plot(runs[[nm]], main = nm, cex.main = 0.95)
```

![plot of chunk recover](figures/curves-recover-1.png)

``` r

par(op)
```

How close each version comes to the raw counts: the mean absolute error
of the median, the share of days inside the 95% band, and the interval
score (band width plus a penalty for each count outside it; lower is
better):

``` r

score_run <- function(r) {
  r <- r[r$what == "fit", ]
  c(MAE = mean(abs(r$median - r$observed)), coverage = coverage(r$observed, r$lower, r$upper),
    interval_score = interval_score(r$observed, r$lower, r$upper))
}
round(t(sapply(runs, score_run)), 2)
#>                        MAE coverage interval_score
#> split, smoothed       5.33    92.52          40.06
#> split, raw            5.22    91.59          37.18
#> one window, smoothed 70.77    46.73        1089.64
#> one window, raw      70.82    46.73        1024.63
```

A single window with constant parameters must describe the rise and the
fall of the outbreak with one R0; the split lets each part have its own.

`run_on = TRUE` also runs each part’s fit on over the next part, as if
nothing had changed at the breakpoint;
[`vignette("interventions")`](https://sima-njf.github.io/epiworldRcalibrate/articles/interventions.md)
builds on this.

``` r

par(mar = c(7, 4, 3, 1))
plot(recover_curve(fits$`split, smoothed`, run_on = TRUE), interventions = hk,
     main = "Each part run on over the next one")
```

![plot of chunk run-on](figures/curves-run-on-1.png)

## The five methods on the same curve

`method` chooses the calibration method of every part: `"DeepIMC"`,
`"ABC_SMC"`, `"ABC_MCMC"`, `"DE"` or `"NELDERMEAD"`. The standard
methods take minutes per part instead of a fraction of a second.

``` r

methods <- c("DeepIMC", "ABC_SMC", "ABC_MCMC", "DE", "NELDERMEAD")
by_method <- lapply(setNames(methods, methods), function(m)
  calibrate_curve(y, d, model = "SEIR", method = m, known = kv))
tab <- do.call(rbind, lapply(names(by_method), function(m) {
  p <- by_method[[m]]$parts
  data.frame(method = m, part = p$part, from = p$from, to = p$to, R0 = p$R0, R0_lower = p$R0_lower,
             R0_upper = p$R0_upper, seconds = p$seconds)
}))
tab[, c("R0", "R0_lower", "R0_upper")] <- round(tab[, c("R0", "R0_lower", "R0_upper")], 2)
tab$seconds <- signif(tab$seconds, 2)
tab
#>        method part       from         to   R0 R0_lower R0_upper seconds
#> 1     DeepIMC    1 2003-02-15 2003-03-08 3.94     3.65     4.25   0.072
#> 2     DeepIMC    2 2003-03-09 2003-03-25 2.35     1.95     2.78   0.056
#> 3     DeepIMC    3 2003-03-26 2003-05-14 1.63     0.76     2.05   0.067
#> 4     DeepIMC    4 2003-05-15 2003-06-01 2.05     0.31     4.19   0.055
#> 5     ABC_SMC    1 2003-02-15 2003-03-08 3.35     2.11     4.85  63.000
#> 6     ABC_SMC    2 2003-03-09 2003-03-25 2.35     1.63     3.59  77.000
#> 7     ABC_SMC    3 2003-03-26 2003-05-14 1.50     0.81     4.89 260.000
#> 8     ABC_SMC    4 2003-05-15 2003-06-01 1.29     0.83     4.31 120.000
#> 9    ABC_MCMC    1 2003-02-15 2003-03-08 3.33     1.44     4.93  40.000
#> 10   ABC_MCMC    2 2003-03-09 2003-03-25 3.06     1.37     4.90  45.000
#> 11   ABC_MCMC    3 2003-03-26 2003-05-14 2.34     0.88     4.83  92.000
#> 12   ABC_MCMC    4 2003-05-15 2003-06-01 2.85     0.85     4.91  45.000
#> 13         DE    1 2003-02-15 2003-03-08 4.53       NA       NA 100.000
#> 14         DE    2 2003-03-09 2003-03-25 2.29       NA       NA 100.000
#> 15         DE    3 2003-03-26 2003-05-14 3.65       NA       NA 140.000
#> 16         DE    4 2003-05-15 2003-06-01 1.91       NA       NA  74.000
#> 17 NELDERMEAD    1 2003-02-15 2003-03-08 2.93       NA       NA   1.300
#> 18 NELDERMEAD    2 2003-03-09 2003-03-25 3.02       NA       NA   1.000
#> 19 NELDERMEAD    3 2003-03-26 2003-05-14 0.85       NA       NA   4.000
#> 20 NELDERMEAD    4 2003-05-15 2003-06-01 3.98       NA       NA   0.940
```

In the parts where the curve falls (parts 3 and 4), R0 is poorly
determined: a high R0 with many people already immune and a low R0 with
few give the same fall. What shapes the curve is the effective
reproduction number on the first day of each part:

``` r

reff <- sapply(by_method, function(f) round(f$parts$Reff, 2))
rownames(reff) <- paste("part", by_method[[1]]$parts$part)
reff
#>        DeepIMC ABC_SMC ABC_MCMC   DE NELDERMEAD
#> part 1    3.93    3.31     3.30 4.37       1.99
#> part 2    2.31    2.30     2.95 2.20       2.94
#> part 3    0.53    0.59     2.19 0.56       0.67
#> part 4    0.97    0.76     2.67 0.39       3.26
```

In part 3, R0 ranges from 0.85 to 3.65 across the methods, while Reff is
0.53 to 0.67 for all but ABC-MCMC, whose fits are the poorest on this
curve (see the scores below).

The epidemic each method’s fits imply, and how close it comes to the
counts:

``` r

runs_m <- lapply(by_method, recover_curve)
op <- par(mfrow = c(3, 2), mar = c(3, 4, 3, 1))
for (m in names(runs_m)) plot(runs_m[[m]], main = m, cex.main = 0.95)
par(op)
```

![plot of chunk methods-plot](figures/curves-methods-plot-1.png)

``` r

round(t(sapply(runs_m, score_run)), 2)
#>              MAE coverage interval_score
#> DeepIMC     5.33    92.52          40.06
#> ABC_SMC     5.21    99.07          37.68
#> ABC_MCMC   38.53    98.13         300.95
#> DE          4.50    88.79          49.38
#> NELDERMEAD  5.85    72.90          73.62
```

## SEIR or SIR: Utah COVID-19 hospital admissions

The same curve can be calibrated with either model. The Utah COVID-19
admissions of fall and winter 2020 (by day of admission, so no weekly
cycle from reporting):

``` r

u <- subset(covid_admissions_utah, date >= as.Date("2020-09-01") & date <= as.Date("2021-02-28"))
fit_seir <- calibrate_curve(u$admissions, u$date, model = "SEIR", known = known_values("COVID-19", "SEIR"))
fit_sir  <- calibrate_curve(u$admissions, u$date, model = "SIR",  known = known_values("COVID-19", "SIR"))
fit_seir
#> DeepIMC calibration of a 181 day SEIR curve in 3 parts (split by segmented regression) ; smoothing: 7-day moving average 
#>  part       from         to days cases   R0 R0_lower R0_upper  Reff seconds
#>     1 2020-09-01 2020-11-10   71  3140 1.46    1.330     1.62 1.440   0.074
#>     2 2020-11-11 2021-01-13   64  4980 1.17    1.030     1.38 1.110   0.072
#>     3 2021-01-14 2021-02-28   46  2210 1.17    0.575     1.51 0.994   0.069
#> R0 = ptran x crate / recov; Reff = R0 x the share susceptible on the first day of the part.
fit_sir
#> DeepIMC calibration of a 181 day SIR curve in 3 parts (split by segmented regression) ; smoothing: 7-day moving average 
#>  part       from         to days cases   R0 R0_lower R0_upper Reff seconds
#>     1 2020-09-01 2020-11-10   71  3140 1.44    1.340     1.53 1.42   0.166
#>     2 2020-11-11 2021-01-13   64  4980 1.50    1.390     1.63 1.44   0.095
#>     3 2021-01-14 2021-02-28   46  2210 1.27    0.846     1.59 1.09   0.046
#> R0 = ptran x crate / recov; Reff = R0 x the share susceptible on the first day of the part.
```

The two models agree on the rise. They assume different infectious
periods (4 days after a latent period of 5.2 days in the SEIR model, 7.5
days in the SIR model;
[`known_values()`](https://sima-njf.github.io/epiworldRcalibrate/reference/known_values.md)),
so the same curve gives different values of R0 later on.

``` r

utah <- subset(interventions, outbreak == "Utah COVID-19")
op <- par(mfrow = c(2, 1), mar = c(6.5, 4, 3, 1))
plot(recover_curve(fit_seir), interventions = utah, main = "SEIR")
plot(recover_curve(fit_sir), interventions = utah, main = "SIR")
```

![plot of chunk utah-plot](figures/curves-utah-plot-1.png)

``` r

par(op)
```

## Smoothing options

[`smooth_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/smooth_cases.md)
is the smoother behind
[`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md).
Besides the 7-day moving average (`"ma7"`) and the raw counts
(`"none"`), it offers a Gaussian kernel with a bandwidth given as a
fraction of the series (`0.2`), chosen by leave-one-out cross-validation
of the counts (`"cv"`), or chosen by calibrating DeepIMC on held-out
days (`"calibration"`: the counts are smoothed from every other day
only, calibrated and run, and scored against the days left out; it takes
about two minutes per part).

``` r

yb <- flu_baltimore_1918$cases
sm <- list(`7-day average` = smooth_cases(yb, "ma7"), `kernel, 20%` = smooth_cases(yb, 0.2),
           `kernel, cross-validated` = smooth_cases(yb, "cv"),
           `kernel, chosen by calibration` = smooth_cases(yb, "calibration", model = "SEIR", cores = 4,
                                                          known = known_values("influenza", "SEIR")))
sapply(sm, attr, "bandwidth")
#>                 7-day average                   kernel, 20%       kernel, cross-validated 
#>                            NA                          0.20                          0.12 
#> kernel, chosen by calibration 
#>                          0.05
plot(yb, pch = 16, cex = 0.5, xlab = "day", ylab = "daily cases", main = "Baltimore influenza 1918", las = 1, bty = "n")
cols <- c("#52514e", "#2a78d6", "#c0306a", "#eb6834")
for (k in seq_along(sm)) lines(sm[[k]], col = cols[k], lwd = 2)
legend("topright", names(sm), col = cols, lwd = 2, bty = "n", cex = 0.85)
```

![plot of chunk smoothers](figures/curves-smoothers-1.png)

The same options go to `calibrate_curve(smoothing = )`, for example
`smoothing = "calibration"` (with `cores` for the model runs) or
`smoothing = 0.2`.

## Summary of the options

| Argument of [`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md) | Values |
|----|----|
| `model` | `"SEIR"`, `"SIR"` |
| `method` | `"DeepIMC"`, `"ABC_SMC"`, `"ABC_MCMC"`, `"DE"`, `"NELDERMEAD"` |
| `split` | `TRUE` (segmented regression), `FALSE` (one window), or the first days of the parts |
| `smoothing` | `TRUE`/`"ma7"`, `FALSE`/`"none"`, `"cv"`, `"calibration"`, a fraction such as `0.2` |
| `weekday` | `TRUE` for counts by date of report (day-of-week effects in the split) |
| `known`, or `n`, `recov`, `incub` | the known values, for example `known_values("COVID-19", "SEIR")` |
| `crate` | a contact rate known from other data (optional) |

## Versions

``` r

cat(R.version.string, "\n")
#> R version 4.5.2 (2025-10-31)
pk <- c("epiworldRcalibrate", "epiworldR", "reticulate", "DEoptim", "segmented")
data.frame(package = pk, version = vapply(pk, function(p) as.character(packageVersion(p)), ""), row.names = NULL)
#>              package  version
#> 1 epiworldRcalibrate    1.0.0
#> 2          epiworldR 0.14.0.0
#> 3         reticulate   1.44.1
#> 4            DEoptim    2.2.8
#> 5          segmented    2.2.2
```
