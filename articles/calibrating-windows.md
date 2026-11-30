# Calibrating a window with DeepIMC and the standard methods

**Calibrating** a model means finding the values of its parameters that
make the model’s epidemic look like the observed one. This vignette
shows how to do it for a **window**: the daily counts of some days in a
row, from any part of an epidemic. It uses an epidemic we simulate
ourselves, so we know the right answer and can see how close each method
gets.

The package has five calibration methods. All of them work with the SEIR
and the SIR model of `epiworldR`, and all are called with one function,
[`calibrate_window()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_window.md):

| Method | Write | How it works | Time for one window |
|----|----|----|----|
| DeepIMC | `"DeepIMC"` | a neural network, trained in advance, reads the counts once | less than a second |
| ABC-SMC | `"ABC_SMC"` | runs the model many times and keeps the runs that look like the data | minutes |
| ABC-MCMC | `"ABC_MCMC"` | the same idea, one step at a time | minutes |
| Differential evolution | `"DE"` | searches for the parameters whose run is closest to the data | minutes |
| Nelder-Mead | `"NELDERMEAD"` | a faster, local version of the same search | seconds |

### Words used in this vignette

- **Window**: the counts of 15 to 365 days in a row.
- **R0** (basic reproduction number): how many people one infectious
  person infects on average, when everyone can still be infected.
- **Reff** (effective reproduction number): the same, on a given day,
  when some people are already immune. Reff = R0 x the share of people
  who can still be infected.
- **State on the first day**: the shares of the population that are
  exposed (SEIR only), infectious and recovered on the first day of the
  window. The window does not start at the beginning of the epidemic, so
  the methods estimate this too.
- **95% range** (of R0) and **95% band** (of the curve): where the true
  value or the counts should fall 95 times out of 100.

[`vignette("real-curves")`](https://sima-njf.github.io/epiworldRcalibrate/articles/real-curves.md)
and
[`vignette("interventions")`](https://sima-njf.github.io/epiworldRcalibrate/articles/interventions.md)
use real data.

## Setup

``` r

library(epiworldRcalibrate)
library(epiworldR)
```

DeepIMC runs its neural networks in Python. You do not need to set up
Python yourself: the first time you use DeepIMC, the package installs
what it needs (through `reticulate`). If you already have a Python with
torch and want to use it, tell R where it is before loading the package:

``` r

Sys.setenv(RETICULATE_PYTHON = "/path/to/python")   # optional
```

The other four methods do not use Python. Differential evolution needs
the R package `DEoptim`.

## What you give a method: the counts and the known values

A method needs two things:

1.  **The counts**: the number of new cases (or new hospital admissions)
    on each day of the window.
2.  **The known values**: three numbers about the disease and the
    population that the method does not estimate:

| Known value | Meaning | Example |
|----|----|----|
| `n` | the number of people the epidemic can reach | 10,000 |
| `recov` | 1 / the number of days a person stays infectious | 1/7 = 0.14 for 7 days |
| `incub` | the number of days from infection to becoming infectious (SEIR only) | 5 |

For the diseases of the paper,
[`known_values()`](https://sima-njf.github.io/epiworldRcalibrate/reference/known_values.md)
gives these numbers, so you do not have to look them up. For COVID-19:

``` r

known_values("COVID-19", "SEIR")
#> $n
#> [1] 10000
#> 
#> $recov
#> [1] 0.25
#> 
#> $incub
#> [1] 5.2
known_values("COVID-19", "SIR")
#> $n
#> [1] 10000
#> 
#> $recov
#> [1] 0.1333333
```

They come from the incubation period (5.2 days) and the serial interval
(7.5 days) of COVID-19 in the dataset `disease_parameters`. The
infectious period is the serial interval minus the incubation period,
kept between 4 and 14 days (the range the networks were trained on):
here 4 days, so `recov` = 1/4. The SIR model has no incubation period,
so its infectious period is the whole serial interval (7.5 days). You
can always give your own values instead, for example
`n = 10000, recov = 1/7, incub = 5`.

## A simulated SEIR epidemic

We run the model once with values we choose: 10,000 people, R0 = 2.5, 7
days infectious, 5 days from infection to being infectious, and 8
contacts per day.

``` r

simulate_seir <- function(n, R0, recov, incub, crate, prevalence = 0.002, days = 150, seed = 1) {
  m <- ModelSEIRCONN("simulated", n = n, prevalence = prevalence, contact_rate = crate,
                     transmission_rate = R0 * recov / crate, incubation_days = incub, recovery_rate = recov)
  verbose_off(m)
  run(m, ndays = days, seed = seed)
  tr <- get_hist_transition_matrix(m)
  tr <- tr[tr$state_from == "Exposed" & tr$state_to == "Infected", ]
  new <- tr$counts[match(seq_len(days), tr$date)]
  new[is.na(new)] <- 0
  list(new = new, totals = get_hist_total(m))
}
truth <- list(n = 10000, R0 = 2.5, recov = 1 / 7, incub = 5, crate = 8)
sim <- simulate_seir(truth$n, truth$R0, truth$recov, truth$incub, truth$crate)
```

Our window is days 31 to 90 (blue in the plot). We keep the next 14 days
aside to check later whether the fits continue correctly after the
window. We also keep the true state on the first day of the window, to
compare with the estimates.

``` r

days <- 31:90
y <- sim$new[days]
future <- sim$new[91:104]
state_at <- function(totals, day, n, states) {
  vapply(states, function(s) totals$counts[totals$date == day & totals$state == s] / n, 0)
}
true_state <- state_at(sim$totals, 30, truth$n, c("Exposed", "Infected", "Recovered"))
round(true_state, 4)
#>   Exposed  Infected Recovered 
#>    0.0087    0.0070    0.0104
plot(seq_along(sim$new), sim$new, type = "h", col = "grey60", xlab = "day", ylab = "new infectious per day",
     main = "The simulated epidemic and the window")
lines(days, y, type = "h", col = "#2a78d6", lwd = 2)
legend("topright", c("window to calibrate", "rest of the epidemic"), col = c("#2a78d6", "grey60"), lwd = 2, bty = "n")
```

![plot of chunk window-seir](figures/windows-window-seir-1.png)

On the first day of the window, 0.9% of the people were exposed, 0.7%
infectious and 1% recovered.

## Calibrating with DeepIMC

Give
[`calibrate_window()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_window.md)
the counts, the model, the method and the known values:

``` r

known <- list(n = 10000, recov = 1 / 7, incub = 5)
fit <- calibrate_window(y, model = "SEIR", method = "DeepIMC", known = known)
fit
#> DeepIMC fit of a 60 day SEIR window
#> R0     2.504  (95% range 2.376 to 2.639)
#> ptran  0.03994
#> crate  8.955
#> Only R0 = ptran x crate / recov can be learned from a curve; ptran and crate are not separately identifiable.
#> State on the first day of the window:
#>   exposed_share  infected_share recovered_share 
#>        0.009981        0.007499        0.005984 
#> Reff on the first day of the window: 2.44 (R0 x the share susceptible)
```

How to read this:

- **R0** is 2.5 (the true value is 2.5), with a 95% range from 2.38 to
  2.64. The range comes from how wrong DeepIMC was on the 500 most
  similar of 100,000 test windows.
- **ptran and crate** (the chance of infection per contact, and the
  contacts per day) are printed, but do not trust them on their own. A
  curve shows only their combination, R0 = ptran x crate / recov: many
  contacts with a small chance of infection give the same curve as few
  contacts with a large chance.
- **The state on the first day** is close to the true one above.
- **Reff** on the first day is a little below R0, because a few people
  were already infected.

[`plot()`](https://rdrr.io/r/graphics/plot.default.html) checks the fit
by running the model 200 times from the estimated state and parameters.
The line is the middle run and the shaded area the 95% band; the dots
are the counts. With `ahead = 14` the runs continue for 14 days after
the window, and the open dots are the 14 days we kept aside:

``` r

plot(fit, ahead = 14, future = future)
```

![plot of chunk deepimc-plot](figures/windows-deepimc-plot-1.png)

## All five methods on the same window

Give several methods at once to compare them. The standard methods run
the model thousands of times, so this takes about half an hour on one
computer core. DeepIMC takes a fraction of a second.

``` r

methods <- c("DeepIMC", "ABC_SMC", "ABC_MCMC", "DE", "NELDERMEAD")
fits <- calibrate_window(y, model = "SEIR", method = methods, known = known)
fits
#> 5 fits of a 60 day SEIR window
#>      method   R0 R0_lower R0_upper Reff seconds model_runs
#>     DeepIMC 2.50     2.38     2.64 2.44    0.12          0
#>     ABC-SMC 2.68     2.07     3.45 2.62  273.00       4570
#>    ABC-MCMC 2.88     1.31     4.71 2.81  178.00       2890
#>          DE 2.59       NA       NA 2.53  560.00       8040
#>  NelderMead 2.61       NA       NA 2.53    6.63         93
#> R0 with its 95% range; Reff = R0 x the share susceptible on the first day of the window.
```

[`summary()`](https://rdrr.io/r/base/summary.html) gives this table as a
data frame. We add two errors: how far each R0 is from the true 2.5
(`R0_error`), and how far the estimated state on the first day is from
the true one (`state_error`, in percentage points):

``` r

tab <- summary(fits)
tab$R0_error <- abs(tab$R0 - truth$R0)
tab$state_error <- vapply(fits, function(f) 100 * mean(abs(f$estimate[c("exposed_share", "infected_share",
                                                                         "recovered_share")] - true_state)), 0)
tab[, c("method", "R0", "R0_lower", "R0_upper", "R0_error", "state_error", "seconds", "model_runs")]
#>       method       R0 R0_lower R0_upper    R0_error state_error seconds model_runs
#> 1    DeepIMC 2.503625 2.376302 2.638579 0.003625059   0.2065170   0.120          0
#> 2    ABC-SMC 2.677515 2.073488 3.448779 0.177515442   0.5638935 272.880       4566
#> 3   ABC-MCMC 2.879915 1.309301 4.714566 0.379915454   0.1682088 178.401       2886
#> 4         DE 2.587568       NA       NA 0.087567889   0.3760924 560.059       8040
#> 5 NelderMead 2.609587       NA       NA 0.109586756   0.1763026   6.627         93
```

What this shows:

- All five methods find an R0 between 2.5 and 2.9 (the truth is 2.5).
  DeepIMC is closest here, and it needs no model runs.
- Differential evolution and Nelder-Mead give one best answer, so they
  have no 95% range (`NA`).
- The ABC methods give wide ranges: many values of R0 fit the window
  about equally well for them.

The fits of all methods, each with 14 days after the window:

``` r

plot(fits, ahead = 14, future = future, ncol = 3)
```

![plot of chunk five-seir-plot](figures/windows-five-seir-plot-1.png)

Above each panel: **coverage** is the share of days whose count is
inside the 95% band (95% or more is good), and **IS** (interval score)
is the width of the band plus a penalty for every count outside it
(smaller is better).

## The SIR model

The SIR model has no incubation period, so it needs only `n` and
`recov`. Here the window is the first 45 days of a smaller epidemic:
5,000 people, R0 = 1.8.

``` r

simulate_sir <- function(n, R0, recov, crate, prevalence = 0.002, days = 150, seed = 2) {
  m <- ModelSIRCONN("simulated", n = n, prevalence = prevalence, contact_rate = crate,
                    transmission_rate = R0 * recov / crate, recovery_rate = recov)
  verbose_off(m)
  run(m, ndays = days, seed = seed)
  tr <- get_hist_transition_matrix(m)
  tr <- tr[tr$state_from == "Susceptible" & tr$state_to == "Infected", ]
  new <- tr$counts[match(seq_len(days), tr$date)]
  new[is.na(new)] <- 0
  list(new = new, totals = get_hist_total(m))
}
sir <- simulate_sir(n = 5000, R0 = 1.8, recov = 0.15, crate = 3)
y_sir <- sir$new[1:45]
fits_sir <- calibrate_window(y_sir, model = "SIR", method = methods, n = 5000, recov = 0.15)
fits_sir
#> 5 fits of a 45 day SIR window
#>      method   R0 R0_lower R0_upper Reff seconds model_runs
#>     DeepIMC 1.87     1.77     1.98 1.87   0.192          0
#>     ABC-SMC 2.00     1.56     3.84 1.98  57.000       4200
#>    ABC-MCMC 2.23     1.34     4.47 2.21  37.100       2930
#>          DE 1.85       NA       NA 1.85  82.500       6030
#>  NelderMead 1.90       NA       NA 1.67   1.370         94
#> R0 with its 95% range; Reff = R0 x the share susceptible on the first day of the window.
```

The 21 days after the window are the open dots:

``` r

plot(fits_sir, ahead = 21, future = sir$new[46:66], ncol = 3)
```

![plot of chunk sir-plot](figures/windows-sir-plot-1.png)

## The bands behind the plots

[`predict_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/predict_cases.md)
gives the numbers behind these plots, day by day: the middle run and the
95% band of the new infectious people (`new_*`) and of the people
infectious on that day (`infected_*`).
[`score_band()`](https://sima-njf.github.io/epiworldRcalibrate/reference/score_band.md)
then scores a band against counts:

``` r

band <- predict_cases(fits$DeepIMC, ahead = 14, n = 500)
head(band, 3)
#>   day in_window observed new_median new_lower new_upper infected_median infected_lower infected_upper
#> 1   1      TRUE       20         19        11        30              73         51.000        109.200
#> 2   2      TRUE       21         21        12        30              82         59.475        113.525
#> 3   3      TRUE       25         22        14        33              91         70.000        120.525
score_band(band, y)                                        # the window
#>       coverage          width            MAE interval_score 
#>      98.333333      57.340000       8.566667      65.340000
score_band(band, future, days = length(y) + seq_along(future))   # the 14 days after it
#>       coverage          width            MAE interval_score 
#>     100.000000      48.919643       5.142857      48.919643
```

`coverage` and `interval_score` are as in the plots; `MAE` is the
average distance between the middle run and the counts, and `width` the
average width of the band. By default
[`predict_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/predict_cases.md)
runs the model (`method = "simulation"`); `method = "renewal"` uses a
simpler formula and is about 200 times faster.

## If you know the contact rate

As said above, a curve does not separate the contacts per day (`crate`)
from the chance of infection per contact (`ptran`). The standard methods
therefore fix `crate` at the middle of the range the networks were
trained on (10 contacts per day for SEIR, 3 for SIR). If you know the
contact rate from other data, for example a contact survey, give it as a
known value. Every method then reports the `ptran` that goes with it:

``` r

calibrate_window(y, model = "SEIR", method = "DeepIMC", known = known, crate = 8)
#> DeepIMC fit of a 60 day SEIR window
#> R0     2.504  (95% range 2.376 to 2.639)
#> ptran  0.04471  (95% range 0.04243 to 0.04712)
#> crate  8  (given)
#> ptran = R0 x recov / crate, with the contact rate given.
#> State on the first day of the window:
#>   exposed_share  infected_share recovered_share 
#>        0.009981        0.007499        0.005984 
#> Reff on the first day of the window: 2.44 (R0 x the share susceptible)
```

## Changing the settings of a method

The standard methods use the settings of the paper (see
[`?calibrate_window`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_window.md)).
To change them, give `settings`, one list per method. For example, more
particles for ABC-SMC and fewer generations for differential evolution:

``` r

calibrate_window(y, model = "SEIR", method = c("ABC_SMC", "DE"), known = known,
                 settings = list(ABC_SMC = list(n_particles = 500), DE = list(itermax = 50)))
```

The ABC methods compare the data with a model run through eleven numbers
that describe a curve (its mean, peak, growth at the start and the end,
and so on; see
[`epidemic_summary()`](https://sima-njf.github.io/epiworldRcalibrate/reference/epidemic_summary.md)).
With `abc_distance = "curve"` they compare the whole curves instead.

## For advanced users

[`calibrate_window()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_window.md)
is a shortcut. It builds a **calibrator** (an object that holds a method
and its settings) and passes it to
[`calibrate()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate.md).
You can make calibrators yourself:
[`window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/window_calibrator.md)
for DeepIMC (also with networks you train yourself with
[`simulate_window_data()`](https://sima-njf.github.io/epiworldRcalibrate/reference/simulate_window_data.md)
and
[`train_window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/train_window_calibrator.md))
and
[`window_baselines()`](https://sima-njf.github.io/epiworldRcalibrate/reference/window_baselines.md)
for the standard methods.
[`compare_methods()`](https://sima-njf.github.io/epiworldRcalibrate/reference/compare_methods.md)
runs several calibrators on many windows and scores them;
[`plot_comparison()`](https://sima-njf.github.io/epiworldRcalibrate/reference/plot_comparison.md)
and
[`plot_estimates()`](https://sima-njf.github.io/epiworldRcalibrate/reference/plot_estimates.md)
show the results.

``` r

deep <- window_calibrator("SEIR")
fit <- calibrate(y, deep, n = 10000, recov = 1 / 7, incub = 5)
standard <- window_baselines("SEIR", methods = c("ABC-SMC", "DE"))
fit_de <- calibrate(y, standard$DE, n = 10000, recov = 1 / 7, incub = 5)
```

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
