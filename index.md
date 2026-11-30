# epiworldRcalibrate

**epiworldRcalibrate** finds the parameters of an epidemic model from
the daily number of new cases. It works with the SEIR and SIR
agent-based models of
[epiworldR](https://github.com/UofUEpiBio/epiworldR). Give it the daily
counts (of new infections, cases or hospital admissions) and it
estimates R0 (how many people one case infects) and the state of the
epidemic.

What it can do:

- **Calibrate in under a second with DeepIMC.** DeepIMC is a neural
  network, trained in advance and included in the package. It reads 15
  to 365 days of counts from any part of an epidemic, and gives R0 with
  a 95% range.
- **Compare with four standard methods**: ABC-SMC, ABC-MCMC,
  differential evolution and Nelder-Mead. All five methods are called
  with the same function.
- **Handle whole real curves.** You can smooth the counts or not, and
  cut the curve where its growth changes or not; each part then gets its
  own R0. The package runs the model again to show whether the estimates
  match the counts.
- **Study interventions.** Find where the curve changed after a measure
  such as a lockdown, and estimate how many cases the change averted.
- **Use real data.** The outbreaks of the paper (COVID-19, influenza,
  SARS, Ebola, MERS, smallpox, measles) and the dates of their measures
  are included and load with
  [`data()`](https://rdrr.io/r/utils/data.html).

New here? Start with the guide [Calibrating a
window](https://sima-njf.github.io/epiworldRcalibrate/articles/calibrating-windows.html),
then [Real
curves](https://sima-njf.github.io/epiworldRcalibrate/articles/real-curves.html)
and
[Interventions](https://sima-njf.github.io/epiworldRcalibrate/articles/interventions.html).

## Installation

``` r

# install.packages("remotes")
remotes::install_github("sima-njf/epiworldRcalibrate", ref = "final-version")
```

DeepIMC runs its neural networks in Python. You do not need to set up
Python yourself: the first time you use DeepIMC, the package installs
what it needs (through
[reticulate](https://rstudio.github.io/reticulate/)). To use a Python
you already have, set `RETICULATE_PYTHON` before loading the package.
The four standard methods do not use Python (differential evolution
needs the R package `DEoptim`).

## What a method needs

Besides the counts, every method needs three **known values**, which it
does not estimate:

| Known value | Meaning |
|----|----|
| `n` | the number of people the epidemic can reach (the paper uses 10,000) |
| `recov` | 1 / the number of days a person stays infectious |
| `incub` | the number of days from infection to becoming infectious (SEIR only) |

[`known_values()`](https://sima-njf.github.io/epiworldRcalibrate/reference/known_values.md)
gives them for the diseases of the paper, for example
`known_values("influenza", "SEIR")` gives
`n = 10000, recov = 0.25, incub = 1.4`. You can also give your own:
`n = 10000, recov = 1/7, incub = 5`.

## Calibrate a window with one method or all five

``` r

library(epiworldRcalibrate)

data(flu_baltimore_1918)
y <- flu_baltimore_1918$cases[1:40]

# DeepIMC, SEIR model, with the known values of influenza
fit <- calibrate_window(y, model = "SEIR", method = "DeepIMC", known = known_values("influenza", "SEIR"))
fit
plot(fit, ahead = 14)

# All five methods on the same window (the standard methods take minutes each)
fits <- calibrate_window(y, model = "SIR", method = c("DeepIMC", "ABC_SMC", "ABC_MCMC", "DE", "NELDERMEAD"),
                         known = known_values("influenza", "SIR"))
summary(fits)
plot(fits)
```

The five methods on a simulated SEIR window (dots) and the 14 days after
it (circles): the line is the middle of 200 runs of the calibrated model
and the shaded area their 95% band.

![The fits of the five methods on one
window](reference/figures/readme-methods.png)

The fits of the five methods on one window

## Calibrate a whole curve, with or without smoothing and splitting

``` r

data(sars_hongkong_2003)
kv <- known_values("SARS", "SEIR")

# Split where the growth rate changes, smooth each part (7-day average), calibrate each part
fit <- calibrate_curve(sars_hongkong_2003$cases, sars_hongkong_2003$date, model = "SEIR",
                       split = TRUE, smoothing = TRUE, known = kv)
fit

# The same curve in one window, raw counts, differential evolution
fit_de <- calibrate_curve(sars_hongkong_2003$cases, sars_hongkong_2003$date, model = "SEIR", method = "DE",
                          split = FALSE, smoothing = FALSE, known = kv)

# The epidemic the estimates imply, with the known measures marked
run <- recover_curve(fit)
plot(run, interventions = subset(interventions, outbreak == "Hong Kong SARS 2003"))
```

## Study an intervention

``` r

data(covid_waves_2020)
nz <- subset(covid_waves_2020, region == "New Zealand")
fit <- calibrate_curve(nz$cases, nz$date, model = "SEIR", weekday = TRUE, known = known_values("COVID-19", "SEIR"))

find_intervention(fit, interventions, outbreak = "New Zealand COVID-19")   # the cut after a known restriction
eff <- intervention_effect(fit, interventions = interventions, outbreak = "New Zealand COVID-19")
eff          # R0 and Reff before and after, cases expected without the measure, cases averted
plot(eff)
```

New Zealand, first wave of 2020: the growth fell 4 days after
non-essential workplaces closed. Run on without the change (pink), the
model expects about 8,650 cases after the cut; 1,055 were observed, so
about 88% were averted.

![The epidemic in New Zealand with and without the
change](reference/figures/readme-intervention.png)

The epidemic in New Zealand with and without the change

## The main functions

| Function | What it does |
|----|----|
| [`calibrate_window()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_window.md) | calibrates one window with `"DeepIMC"`, `"ABC_SMC"`, `"ABC_MCMC"`, `"DE"` or `"NELDERMEAD"`, for SEIR or SIR |
| [`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md) | calibrates a whole curve, with or without smoothing (`smoothing =`) and splitting (`split =`) |
| [`recover_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/recover_curve.md) | runs the agent-based model again with the estimates; [`plot()`](https://rdrr.io/r/graphics/plot.default.html) marks the measures |
| [`find_intervention()`](https://sima-njf.github.io/epiworldRcalibrate/reference/find_intervention.md) | finds where the growth rate fell 0 to 14 days after a known restriction |
| [`intervention_effect()`](https://sima-njf.github.io/epiworldRcalibrate/reference/intervention_effect.md) | runs the part before the cut on over the part after it: the cases expected without the measure, and the cases averted |
| [`known_values()`](https://sima-njf.github.io/epiworldRcalibrate/reference/known_values.md) | the known values of a disease, as in the paper |
| [`split_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/split_curve.md) | cuts a curve where its growth rate changes (segmented regression) |
| [`smooth_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/smooth_cases.md) | smooths daily counts (7-day average and other smoothers) |
| [`predict_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/predict_cases.md) | the band of daily cases a fit implies |
| [`coverage()`](https://sima-njf.github.io/epiworldRcalibrate/reference/interval_score.md) | the share of the counts inside the 95% band |
| [`interval_score()`](https://sima-njf.github.io/epiworldRcalibrate/reference/interval_score.md) | the interval score of the band (lower is better) |
| [`compare_methods()`](https://sima-njf.github.io/epiworldRcalibrate/reference/compare_methods.md) | compares the methods on many windows |
| [`window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/window_calibrator.md) | the DeepIMC calibrator itself |
| [`window_baselines()`](https://sima-njf.github.io/epiworldRcalibrate/reference/window_baselines.md) | the four standard methods as calibrators |
| [`simulate_window_data()`](https://sima-njf.github.io/epiworldRcalibrate/reference/simulate_window_data.md) | simulates windows to train new DeepIMC networks |
| [`train_window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/train_window_calibrator.md) | trains new DeepIMC networks |
| [`tune_window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/tune_window_calibrator.md) | tunes the settings of the networks |

## Data

Load any of these with [`data()`](https://rdrr.io/r/utils/data.html),
for example `data(sars_hongkong_2003)`.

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
| `interventions` | the dated measures of these outbreaks | 117 measures |
| `disease_parameters` | the incubation period and serial interval of each disease |  |

## Vignettes

- [`vignette("calibrating-windows")`](https://sima-njf.github.io/epiworldRcalibrate/articles/calibrating-windows.md):
  the five methods on simulated SEIR and SIR windows with known
  parameters.
- [`vignette("real-curves")`](https://sima-njf.github.io/epiworldRcalibrate/articles/real-curves.md):
  the data, smoothing, splitting and recovering real curves, and the
  methods on a real curve.
- [`vignette("interventions")`](https://sima-njf.github.io/epiworldRcalibrate/articles/interventions.md):
  where the curve changed after a known measure, and the epidemic
  without it, for 27 COVID-19 waves.

## Funding

This work was supported by the Centers for Disease Control and
Prevention (award numbers 1U01CK000585 and 75D30121F00003).
