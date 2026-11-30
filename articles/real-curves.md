# Real epidemic curves: smoothing, splitting and recovering the curve

The model keeps its parameters the same over the days it is calibrated
on. A real epidemic does not: people change their behaviour, measures
are taken and lifted, and reports have a weekly rhythm. This vignette
shows how
[`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md)
deals with a whole real curve, in three steps:

1.  **Smoothing** (optional): daily counts jump up and down, for example
    because fewer cases are reported at weekends. Smoothing replaces
    each day’s count by an average over nearby days.
2.  **Splitting** (optional): the curve is cut on the days where its
    growth changes, and each part is calibrated on its own, with its own
    R0.
3.  **Recovering the curve**:
    [`recover_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/recover_curve.md)
    runs the model again with each part’s estimates, so you can see
    whether the model’s epidemic matches the counts.

You can switch smoothing and splitting on or off. We use the real data
that come with the package.
[`vignette("calibrating-windows")`](https://sima-njf.github.io/epiworldRcalibrate/articles/calibrating-windows.md)
explains the five calibration methods and the words used here (R0, Reff,
known values);
[`vignette("interventions")`](https://sima-njf.github.io/epiworldRcalibrate/articles/interventions.md)
uses the splits to study measures such as lockdowns.

``` r

library(epiworldRcalibrate)
```

## The data in the package

Each dataset is loaded with
[`data()`](https://rdrr.io/r/utils/data.html), for example
`data(sars_hongkong_2003)`:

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

Most datasets have one row per day, with the date and the number of new
cases:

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

Six of the outbreaks:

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

Besides the counts, a method needs three known values: the population
`n`, the recovery rate `recov` (1 / the days a person stays infectious)
and, for SEIR, the incubation period `incub`.
[`known_values()`](https://sima-njf.github.io/epiworldRcalibrate/reference/known_values.md)
gives them for each disease, from the incubation period and the serial
interval (the days between one person falling ill and the person they
infect falling ill) in `disease_parameters`:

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

So for SARS the model uses an incubation period of 6.4 days and an
infectious period of 4 days (`recov` = 1/4).

**Why n = 10,000?** Hong Kong has millions of people, but SARS reached
only a small group of them. The networks were trained on populations of
5,000 to 10,000. As in the paper, we read every curve as the epidemic of
10,000 people: the people the outbreak could reach (the *effective
population*). A part of a curve with more than 10,000 cases cannot be
calibrated this way, and
[`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md)
skips it with a warning.

## Splitting a curve

[`split_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/split_curve.md)
finds the days on which the growth of the curve changes, the
**breakpoints**. It fits a line to the logarithm of the counts that is
allowed to bend on a few days (a *segmented regression*; Muggeo 2003;
Kuechenhoff et al. 2021). It tries 0 to 5 bends and keeps the number
that describes the curve best without too many bends (by BIC). Every
part has at least 15 days.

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

How to read this: SARS in Hong Kong was split into 4 parts. The **growth
rate** is per day: +0.23 means the counts grew by about 26% a day, and
-0.06 that they fell by about 6% a day. The curve grew fast until 9
March, more slowly until 26 March, and then fell.

[`plot()`](https://rdrr.io/r/graphics/plot.default.html) shows the
counts (dots), their 7-day average (grey line), the fitted line with the
growth rate of each part (blue), and the breakpoints (dashed).
`interventions` adds the known measures as numbered dotted lines, listed
under the plot:

``` r

hk <- subset(interventions, outbreak == "Hong Kong SARS 2003")
knitr::kable(hk[, c("date", "measure", "kind")], row.names = FALSE)
```

| date | measure | kind |
|:---|:---|:---|
| 2003-03-10 | Prince of Wales Hospital closes Ward 8A to admission, discharge and visiting after an outbreak among its staff (sick staff isolated from 11 March) | restriction |
| 2003-03-27 | SARS made a notifiable disease; hospitals stop visits to SARS patients and non-urgent services | restriction |
| 2003-03-29 | Classes suspended in all schools (until 21 April); health declarations at the border | restriction |
| 2003-03-31 | Amoy Gardens Block E isolated; close contacts must stay home and report daily | restriction |
| 2003-04-03 | No visiting in all acute hospital wards; in-patients wear masks | restriction |
| 2003-04-10 | Home quarantine of household contacts of confirmed cases | restriction |
| 2003-04-25 | Home quarantine extended to household contacts of suspected cases | restriction |

``` r

par(mar = c(7, 4, 3, 1))
plot(s, interventions = hk, main = "Hong Kong SARS 2003")
```

![plot of chunk split-plot](figures/curves-split-plot-1.png)

For counts by date of **report**, which have a weekly rhythm, use
`weekday = TRUE`: the split then allows each day of the week its own
level, so a quiet Sunday is not taken for a breakpoint.

## Calibrating a curve: with or without smoothing, with or without splitting

[`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md)
does all three steps. It has two switches:

- `split = TRUE` cuts the curve at the breakpoints; `split = FALSE`
  calibrates the whole curve as one window. You can also give the days
  yourself, for example `split = as.Date("2003-03-26")`.
- `smoothing = TRUE` uses the 7-day average (the average of each day and
  the 3 days on either side); `smoothing = FALSE` uses the counts as
  they are.

Here are the four combinations, all with DeepIMC and the SEIR model:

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

With the split, each part has its own R0 (with its 95% range) and its
own Reff on its first day. R0 is highest in the first part. In the last
two parts Reff is below 1: each infectious person infected fewer than
one other person, so the outbreak was shrinking. In one window there is
just one R0 for the whole outbreak.

## Recovering the curve

Do the estimates make sense?
[`recover_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/recover_curve.md)
checks this. It runs the model 500 times over each part, starting from
the estimated state of the part and using its estimated parameters. The
blue line is the middle run and the shaded area the 95% band. If the
calibration is good, they follow the counts (dots):

``` r

runs <- lapply(fits, recover_curve)
op <- par(mfrow = c(2, 2), mar = c(3, 4, 3, 1))
for (nm in names(runs)) plot(runs[[nm]], main = nm, cex.main = 0.95)
```

![plot of chunk recover](figures/curves-recover-1.png)

``` r

par(op)
```

Three numbers say how close each version comes to the counts:

- `MAE`: the average distance between the middle run and the counts
  (smaller is better);
- `coverage`: the share of days whose count is inside the 95% band
  (about 95% is good);
- `interval_score`: the width of the band plus a penalty for every count
  outside it (smaller is better).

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

Splitting helps a lot here: one R0 cannot describe both the rise and the
fall of the outbreak. Smoothing changes little for this curve, because
SARS cases by date of onset have no weekly rhythm.

With `run_on = TRUE`, each part’s fit also continues over the next part,
as if nothing had changed at the breakpoint (pink). The gap between the
pink band and the counts shows how much the change mattered.
[`vignette("interventions")`](https://sima-njf.github.io/epiworldRcalibrate/articles/interventions.md)
builds on this.

``` r

par(mar = c(7, 4, 3, 1))
plot(recover_curve(fits$`split, smoothed`, run_on = TRUE), interventions = hk,
     main = "Each part run on over the next one")
```

![plot of chunk run-on](figures/curves-run-on-1.png)

## The five methods on the same curve

`method` chooses the calibration method for every part: `"DeepIMC"`,
`"ABC_SMC"`, `"ABC_MCMC"`, `"DE"` or `"NELDERMEAD"`. The standard
methods take minutes per part (see `seconds`); DeepIMC a fraction of a
second.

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

The methods give different values of R0, most of all in part 3, where
the curve falls. That is expected. A falling curve can come from a high
R0 when many people are already immune, or from a low R0 when few are:
the counts look the same. What the counts do show is Reff, R0 times the
share of people who can still be infected:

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

The curve each method’s estimates give, and the three scores:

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

You can calibrate the same curve with either model. Here: COVID-19
hospital admissions in Utah in fall and winter 2020. They are counted by
day of admission, so they have no weekly reporting rhythm.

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
does the smoothing inside
[`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md),
and you can use it on its own. The 7-day average is the usual choice.
The other options use a weighted average over nearby days (a Gaussian
*kernel*), where you choose how wide it is:

- `0.2`: 20% of the length of the curve;
- `"cv"`: the width that best predicts each day from the other days;
- `"calibration"`: the width that gives DeepIMC the best fit on days it
  did not see (slower: about two minutes per part).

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

The same options work in
[`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md),
for example `smoothing = "cv"` or `smoothing = 0.2`.

## Summary of the options

| Argument of [`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md) | What to give |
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
