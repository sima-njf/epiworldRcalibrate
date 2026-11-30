# Interventions: where the curve changed, and the epidemic without the measure

When a restriction is introduced (schools closed, gatherings banned, a
stay-at-home order), the growth of an epidemic curve often changes some
days later. This vignette shows the three steps the package offers to
study such a change, as in the paper:

1.  **Where did the curve change?**
    [`split_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/split_curve.md)
    finds the breakpoints of the growth rate from the counts alone;
    [`find_intervention()`](https://sima-njf.github.io/epiworldRcalibrate/reference/find_intervention.md)
    then checks whether one of them follows a known restriction within
    the incubation period and the growth falls there (the *intervention
    cut*).
2.  **How did transmission change?**
    [`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md)
    calibrates the parts before and after the cut, each with its own R0
    and effective reproduction number.
3.  **What if the measure had not been taken?**
    [`intervention_effect()`](https://sima-njf.github.io/epiworldRcalibrate/reference/intervention_effect.md)
    runs the fit to the part before the cut on over the part after it,
    as if transmission had not changed, and compares the cases it
    expects with the cases observed: the cases averted.

[`vignette("real-curves")`](https://sima-njf.github.io/epiworldRcalibrate/articles/real-curves.md)
explains splitting, smoothing and recovering a curve;
[`vignette("calibrating-windows")`](https://sima-njf.github.io/epiworldRcalibrate/articles/calibrating-windows.md)
the calibration methods.

``` r

library(epiworldRcalibrate)
```

## The data: COVID-19 waves of 2020 and dated measures

`covid_waves_2020` holds the daily COVID-19 cases (by date of report) of
27 waves of 2020 whose restrictions are dated in the Oxford COVID-19
Government Response Tracker; `interventions` holds those restrictions,
and the measures of the other outbreaks in the package.

``` r

data(covid_waves_2020)
data(interventions)
table(covid_waves_2020$wave)
#> 
#>  first wave 2020 second wave 2020  third wave 2020 
#>             2126              153               92
nz <- subset(covid_waves_2020, region == "New Zealand")
nz_measures <- subset(interventions, outbreak == "New Zealand COVID-19")
nz_measures[, c("date", "measure", "kind", "scope")]
#>          date                                                                                    measure
#> 80 2020-03-21                                                  Gatherings of more than 100 people banned
#> 81 2020-03-23 Some workplaces closed; gatherings of more than 10 people banned; stay-at-home requirement
#> 82 2020-03-24                                                                         All schools closed
#> 83 2020-03-25                                                            Non-essential workplaces closed
#>           kind    scope
#> 80 restriction national
#> 81 restriction national
#> 82 restriction national
#> 83 restriction national
```

## 1. Where did the curve change?

Cases by date of report have a weekly cycle, so the split adds
day-of-week effects (`weekday = TRUE`):

``` r

s <- split_curve(nz$cases, nz$date, weekday = TRUE)
s
#> Segmented regression: 1 breakpoint (chosen by BIC), 2 parts
#>  day       date growth_before growth_after
#>   29 2020-03-29         0.295       -0.117
#>  part start end       from         to days cases
#>     1     1  28 2020-03-01 2020-03-28   28   450
#>     2    29  92 2020-03-29 2020-05-31   64  1055
par(mar = c(7.5, 4, 3, 1))
plot(s, interventions = nz_measures, main = "New Zealand, first wave 2020")
```

![plot of chunk split](figures/interventions-split-1.png)

The breakpoints come from the counts alone. Only then are they compared
with the known restrictions: a breakpoint is an intervention cut when it
comes 0 to 14 days after a restriction (14 days is the longest
incubation period of COVID-19) and the growth rate falls there. Of
several, the one with the largest fall is chosen.

``` r

m <- find_intervention(s, interventions, outbreak = "New Zealand COVID-19")
m
#>  breakpoint_day breakpoint growth_before growth_after change measure_date                         measure
#>              29 2020-03-29         0.295       -0.117 -0.412   2020-03-25 Non-essential workplaces closed
#>  lag_days qualifies chosen
#>         4      TRUE   TRUE
#> Intervention cut: 2020-03-29 - 4 days after 2020-03-25 ( Non-essential workplaces closed ); growth +0.295 -> -0.117 per day.
```

`max_lag` changes the 14 days, for a disease with a different incubation
period.

## 2. How did transmission change?

We calibrate every part with DeepIMC and the SEIR model, with the known
values of COVID-19 and an effective population of 10,000 (see
[`vignette("real-curves")`](https://sima-njf.github.io/epiworldRcalibrate/articles/real-curves.md)):

``` r

kv <- known_values("COVID-19", "SEIR")
fit <- calibrate_curve(nz$cases, nz$date, model = "SEIR", method = "DeepIMC", weekday = TRUE, known = kv)
fit
#> DeepIMC calibration of a 92 day SEIR curve in 2 parts (split by segmented regression) ; smoothing: 7-day moving average 
#>  part       from         to days cases   R0 R0_lower R0_upper  Reff seconds
#>     1 2020-03-01 2020-03-28   28   450 4.74     4.49     5.01 4.740   7.060
#>     2 2020-03-29 2020-05-31   64  1060 2.54     1.61     2.94 0.429   0.127
#> R0 = ptran x crate / recov; Reff = R0 x the share susceptible on the first day of the part.
```

R0 describes a population in which everyone is susceptible; `Reff`, R0
times the share still susceptible on the first day of the part, is the
average number of people one infectious person infects at that time.
After the cut the curve falls. A falling curve can come from a lower R0
or from fewer susceptible people, and the counts alone do not tell these
apart well, so R0 after the cut is uncertain (see its 95% range);
`Reff`, which combines the two, is the better-determined number. Here it
fell from 4.74 to 0.43.

``` r

par(mar = c(7.5, 4, 3, 1))
plot(recover_curve(fit), interventions = nz_measures, main = "New Zealand: each part calibrated by DeepIMC")
```

![plot of chunk recover](figures/interventions-recover-1.png)

## 3. The epidemic without the measure

[`intervention_effect()`](https://sima-njf.github.io/epiworldRcalibrate/reference/intervention_effect.md)
finds the cut with
[`find_intervention()`](https://sima-njf.github.io/epiworldRcalibrate/reference/find_intervention.md)
(or takes the one you give with `cut =`), runs the fit to the part
before the cut 500 times over both parts, and compares the runs with the
counts after the cut:

``` r

eff <- intervention_effect(fit, interventions = interventions, outbreak = "New Zealand COVID-19")
eff
#> DeepIMC SEIR - the epidemic without the change at 2020-03-29 
#> Measure: 2020-03-25 Non-essential workplaces closed 
#> R0   before 4.74  after 2.54
#> Reff before 4.74  after 0.43  (R0 x the share susceptible)
#> Cases in the 64 days after the cut: observed 1,055 ; expected without the change 8,654 (95% interval 6,975 to 9,641) 
#> Averted: 7,599 cases, 88% (85% to 89%); over the first 28 days 88%
#> A scenario of the model, not a forecast: it assumes that nothing but the measure changed at the cut.
```

``` r

par(mar = c(5, 4, 4, 1))
plot(eff)
```

![plot of chunk effect-plot](figures/interventions-effect-plot-1.png)

The blue bands are each part’s own fit; the pink band is the part before
the cut carried on as if nothing had changed. The summary is also a data
frame:

``` r

str(eff$summary)
#> 'data.frame':    1 obs. of  21 variables:
#>  $ cut              : Date, format: "2020-03-29"
#>  $ measure_date     : Date, format: "2020-03-25"
#>  $ measure          : chr "Non-essential workplaces closed"
#>  $ days_before      : int 28
#>  $ days_after       : int 64
#>  $ R0_before        : num 4.74
#>  $ R0_after         : num 2.54
#>  $ Reff_before      : num 4.74
#>  $ Reff_after       : num 0.429
#>  $ observed_after   : num 1055
#>  $ expected_without : num 8654
#>  $ expected_lower   : num 6975
#>  $ expected_upper   : num 9641
#>  $ averted          : num 7599
#>  $ averted_pct      : num 87.8
#>  $ averted_pct_lower: num 84.9
#>  $ averted_pct_upper: num 89.1
#>  $ early_days       : int 28
#>  $ observed_early   : num 1019
#>  $ expected_early   : num 8386
#>  $ averted_early_pct: num 87.8
```

## All 27 waves

The same three steps for every wave. As in the paper, only waves with an
intervention cut are calibrated, and a part with more than 10,000 cases
(the effective population) is not calibrated, so the effect cannot be
computed there.

``` r

one_wave <- function(r) {
  w <- subset(covid_waves_2020, region == r)
  sp <- split_curve(w$cases, w$date, weekday = TRUE)
  mt <- find_intervention(sp, interventions, outbreak = w$outbreak[1])
  if (!any(mt$chosen)) return(data.frame(region = r, cut = as.Date(NA), note = "no intervention cut"))
  f <- suppressWarnings(calibrate_curve(w$cases, w$date, model = "SEIR", weekday = TRUE, known = kv))
  e <- tryCatch(intervention_effect(f, interventions = interventions, outbreak = w$outbreak[1]),
                error = function(err) conditionMessage(err))
  if (is.character(e)) return(data.frame(region = r, cut = mt$breakpoint[mt$chosen], note = e))
  x <- e$summary
  data.frame(region = r, cut = x$cut, note = "", measure_date = x$measure_date, lag = as.numeric(x$cut - x$measure_date),
             Reff_before = round(x$Reff_before, 2), Reff_after = round(x$Reff_after, 2),
             observed_after = x$observed_after, expected_without = round(x$expected_without),
             averted_pct = round(x$averted_pct))
}
waves <- lapply(unique(covid_waves_2020$region), one_wave)
cols <- unique(unlist(lapply(waves, names)))
waves <- do.call(rbind, lapply(waves, function(z) {
  for (c in setdiff(cols, names(z))) z[[c]] <- if (c == "measure_date") as.Date(NA) else NA
  z[cols]
}))
done <- waves[!is.na(waves$averted_pct), ]
done[order(-done$averted_pct), setdiff(cols, "note")]
#>              region        cut measure_date lag Reff_before Reff_after observed_after expected_without
#> 7            Cyprus 2020-04-03   2020-03-24  10        2.25       0.54            623             7492
#> 9       New Zealand 2020-03-29   2020-03-25   4        4.74       0.43           1055             8654
#> 15         Slovenia 2020-03-28   2020-03-20   8        1.72       0.54            841             5098
#> 5           Estonia 2020-03-16   2020-03-16   0        4.86       1.26           1698             9758
#> 3           Croatia 2020-03-25   2020-03-20   5        4.39       0.78           1814             9250
#> 21         Slovakia 2020-04-09   2020-04-08   1        1.74       0.95            839             4204
#> 10  New South Wales 2020-03-28   2020-03-26   2        3.71       0.34           1564             7522
#> 23 British Columbia 2020-03-22   2020-03-17   5        4.61       0.93           2149             9388
#> 17         Thailand 2020-03-23   2020-03-18   5        4.77       0.80           2482             9382
#> 14           Greece 2020-03-23   2020-03-23   0        2.64       1.06           2293             8536
#> 6           Hungary 2020-03-24   2020-03-16   8        3.59       2.02           1143             3586
#> 11        Hong Kong 2020-07-28   2020-07-15  13        2.34       0.69           2044             6290
#> 1        Luxembourg 2020-03-21   2020-03-17   4        5.23       1.04           3534             9602
#> 8           Iceland 2020-03-22   2020-03-16   6        3.03       1.09           1013             2536
#> 24          Alberta 2020-03-21   2020-03-17   4        3.89       2.62           3872             8690
#> 22         Bulgaria 2020-04-28   2020-04-15  13        1.50       0.88           1150             1902
#> 16         Malaysia 2020-03-21   2020-03-18   3        4.00       1.12           5842             8844
#> 13          Finland 2020-03-23   2020-03-18   5        3.04       1.47           6151             8776
#> 2           Czechia 2020-03-25   2020-03-23   2        4.14       1.03           6361             8527
#> 4            Norway 2020-03-16   2020-03-12   4        4.77       1.52           7219             9040
#> 26           Israel 2020-03-27   2020-03-20   7        5.36       2.55           9664             6188
#> 18         Victoria 2020-07-14   2020-07-02  12        2.76       2.87           8111             4672
#>    averted_pct
#> 7           92
#> 9           88
#> 15          84
#> 5           83
#> 3           80
#> 21          80
#> 10          79
#> 23          77
#> 17          74
#> 14          73
#> 6           68
#> 11          68
#> 1           63
#> 8           60
#> 24          55
#> 22          40
#> 16          34
#> 13          30
#> 2           25
#> 4           20
#> 26         -56
#> 18         -74
```

The waves without a result, and why:

``` r

rest <- waves[is.na(waves$averted_pct), c("region", "cut", "note")]
for (i in which(rest$note != "no intervention cut")) {
  w <- subset(covid_waves_2020, region == rest$region[i])
  parts <- split_curve(w$cases, w$date, weekday = TRUE)$parts
  j <- match(rest$cut[i], parts$from)
  rest$note[i] <- if (any(parts$cases[c(j - 1, j)] > kv$n)) {
    paste("a part next to the cut has more than", kv$n, "cases, so it is not calibrated")
  } else "the runs of the part before the cut die out (few cases before the cut)"
}
rest
#>         region        cut                                                                      note
#> 12     Denmark       <NA>                                                       no intervention cut
#> 19 South Korea       <NA>                                                       no intervention cut
#> 20   Lithuania 2020-03-23    the runs of the part before the cut die out (few cases before the cut)
#> 25     Austria 2020-03-25 a part next to the cut has more than 10000 cases, so it is not calibrated
#> 27       Japan       <NA>                                                       no intervention cut
```

Over the 22 waves with an intervention cut that could be calibrated on
both sides, a median of 68% of the cases expected without the change did
not occur. Where the counts after the cut come close to the effective
population, the fit after the cut describes an epidemic running out of
susceptible people rather than one changed by the measure, and
[`print()`](https://rdrr.io/r/base/print.html) of the effect says so. In
Victoria and Israel the counts after the cut (8,111 and 9,664) come
close to the effective population of 10,000: the runs of the part before
the cut run out of susceptible people and expect fewer cases than were
observed, so their negative shares “averted” mean only that the
effective population is too small for these curves.

``` r

done <- done[order(done$averted_pct), ]
op <- par(mar = c(4, 9, 1, 1), las = 1)
barplot(done$averted_pct, names.arg = done$region, horiz = TRUE, col = "#2a78d6", border = NA,
        xlab = "cases averted after the cut (%)", cex.names = 0.8)
abline(v = median(done$averted_pct), lty = 2)
```

![plot of chunk averted-plot](figures/interventions-averted-plot-1.png)

``` r

par(op)
```

## Comparing the methods

The cases averted depend on the fit to the part before the cut. With the
standard methods (minutes per part instead of a fraction of a second):

``` r

methods <- c("DeepIMC", "ABC_SMC", "ABC_MCMC", "DE", "NELDERMEAD")
by_method <- lapply(setNames(methods, methods), function(mm) {
  f <- calibrate_curve(nz$cases, nz$date, model = "SEIR", method = mm, weekday = TRUE, known = kv)
  intervention_effect(f, interventions = interventions, outbreak = "New Zealand COVID-19")
})
tab <- do.call(rbind, lapply(names(by_method), function(mm) {
  x <- by_method[[mm]]$summary
  data.frame(method = mm, R0_before = x$R0_before, R0_after = x$R0_after, Reff_before = x$Reff_before,
             Reff_after = x$Reff_after, expected_without = round(x$expected_without),
             expected_lower = round(x$expected_lower), expected_upper = round(x$expected_upper),
             averted_pct = round(x$averted_pct))
}))
tab[, 2:5] <- round(tab[, 2:5], 2)
tab
#>       method R0_before R0_after Reff_before Reff_after expected_without expected_lower expected_upper
#> 1    DeepIMC      4.74     2.54        4.74       0.43             8654           6975           9641
#> 2    ABC_SMC      3.30     1.65        3.29       0.54             8374           5945           9374
#> 3   ABC_MCMC      2.58     1.54        2.52       1.38             3860            272           8573
#> 4         DE      4.41     4.97        4.30       0.57             9150           8171           9535
#> 5 NELDERMEAD      1.56     0.84        1.43       0.75             3334           2829           3820
#>   averted_pct
#> 1          88
#> 2          87
#> 3          73
#> 4          88
#> 5          68
```

DeepIMC, ABC-SMC and differential evolution give nearly the same share
averted (88%, 87%, 88%). ABC-MCMC’s interval for the cases expected
without the change is very wide, and Nelder-Mead’s R0 before the cut
(1.56) is far below the others, so they give smaller shares.

``` r

op <- par(mfrow = c(3, 2), mar = c(3, 4, 4, 1))
for (mm in names(by_method)) plot(by_method[[mm]], main = mm)
par(op)
```

![plot of chunk methods-plot](figures/interventions-methods-plot-1.png)

## Choosing the cut yourself

The cut need not come from the segmented regression. To cut at a date
known without looking at the counts, for example the day of the measure
plus the mean incubation period (5 days for COVID-19), give it as
`split` and `cut`:

``` r

measure_day <- m$measure_date[m$chosen]
own <- measure_day + 5
fit_own <- calibrate_curve(nz$cases, nz$date, model = "SEIR", split = own, known = kv)
fit_own
#> DeepIMC calibration of a 92 day SEIR curve in 2 parts  ; smoothing: 7-day moving average 
#>  part       from         to days cases   R0 R0_lower R0_upper  Reff seconds
#>     1 2020-03-01 2020-03-29   29   513 4.52     4.27     4.79 4.520   0.065
#>     2 2020-03-30 2020-05-31   63   992 2.65     1.71     3.05 0.374   0.078
#> R0 = ptran x crate / recov; Reff = R0 x the share susceptible on the first day of the part.
intervention_effect(fit_own, cut = own, interventions = interventions, outbreak = "New Zealand COVID-19")
#> DeepIMC SEIR - the epidemic without the change at 2020-03-30 
#> Measure: 2020-03-25 Non-essential workplaces closed 
#> R0   before 4.52  after 2.65
#> Reff before 4.52  after 0.37  (R0 x the share susceptible)
#> Cases in the 63 days after the cut: observed 992 ; expected without the change 8,566 (95% interval 6,777 to 9,614) 
#> Averted: 7,574 cases, 88% (85% to 90%); over the first 28 days 88%
#> A scenario of the model, not a forecast: it assumes that nothing but the measure changed at the cut.
```

## Another outbreak: Hong Kong SARS 2003

The functions work for any curve with dated measures. For SARS in Hong
Kong (cases by date of onset, so `weekday = FALSE`), no breakpoint
qualifies as an intervention cut:

``` r

hk <- subset(interventions, outbreak == "Hong Kong SARS 2003")
fit_hk <- calibrate_curve(sars_hongkong_2003$cases, sars_hongkong_2003$date, model = "SEIR",
                          known = known_values("SARS", "SEIR"))
find_intervention(fit_hk, hk)
#>  breakpoint_day breakpoint growth_before growth_after change measure_date measure lag_days qualifies chosen
#>              23 2003-03-09        0.2310       0.0795 -0.151         <NA>    <NA>       NA     FALSE  FALSE
#>              40 2003-03-26        0.0795      -0.0601 -0.140         <NA>    <NA>       NA     FALSE  FALSE
#>              90 2003-05-15       -0.0601      -0.0781 -0.018         <NA>    <NA>       NA     FALSE  FALSE
#> No breakpoint comes 0 to 14 days after a known restriction with a fall in growth.
```

The growth fell on 9 and on 26 March, each time one day *before* a
measure (the closing of a hospital ward on 10 March; on 27 March, SARS
made a notifiable disease and visits stopped, followed by school
closures on 29 March). Counts by date of onset show an infection only
after the incubation period, so these measures cannot have caused falls
that came before them. The change at a breakpoint can still be studied
by giving the cut yourself;
[`intervention_effect()`](https://sima-njf.github.io/epiworldRcalibrate/reference/intervention_effect.md)
then shows the epidemic as if the growth had not changed there:

``` r

eff_hk <- intervention_effect(fit_hk, cut = as.Date("2003-03-26"))
eff_hk
#> DeepIMC SEIR - the epidemic without the change at 2003-03-26 
#> R0   before 2.35  after 1.63
#> Reff before 2.31  after 0.53  (R0 x the share susceptible)
#> Cases in the 50 days after the cut: observed 844 ; expected without the change 7,262 (95% interval 5,412 to 8,182) 
#> Averted: 6,418 cases, 88% (84% to 90%); over the first 28 days 83%
#> A scenario of the model, not a forecast: it assumes that nothing but the measure changed at the cut.
par(mar = c(5, 4, 4, 1))
plot(eff_hk, main = "Hong Kong SARS 2003: the change on 26 March")
```

![plot of chunk sars-effect](figures/interventions-sars-effect-1.png)

## What the numbers mean

- The breakpoints are found from the counts alone, and a measure is
  linked to a breakpoint only by its timing. That a breakpoint follows a
  measure does not prove that the measure caused it: other things change
  at the same time (people’s own behaviour, testing, the weather).
  Comparing with places without the measure (for example a
  difference-in-differences comparison, as the paper does for Utah’s
  2020 mask mandate) is needed for that.
- The epidemic without the measure is a scenario of the model, not a
  forecast: it assumes that nothing but the measure changed at the cut.
- Each part is read as the epidemic of an effective population of `n`
  people. When the counts after the cut approach `n`, the fall after the
  cut can come from fewer susceptible people rather than from the
  measure; when the counts before the cut are few, the runs of the part
  before the cut may die out.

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
