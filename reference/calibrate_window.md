# Calibrate a window of daily counts with DeepIMC or a standard method

One function for the five calibration methods of the package, for the
SEIR and the SIR model. The window is a run of daily new infections (or
cases, or admissions) from any part of an epidemic; the method estimates
R0 and the state on the first day of the window (the shares exposed
(SEIR), infectious and recovered), with a 95% range for R0 where the
method gives one.

## Usage

``` r
calibrate_window(
  cases,
  model = c("SEIR", "SIR"),
  method = "DeepIMC",
  ...,
  known = NULL,
  settings = list(),
  abc_distance = c("summary", "curve"),
  seed = 1L
)
```

## Arguments

- cases:

  Daily counts of the window.

- model:

  `"SEIR"` or `"SIR"`.

- method:

  One method or several: `"DeepIMC"` (default), `"ABC_SMC"`,
  `"ABC_MCMC"`, `"DE"`, `"NELDERMEAD"`.

- ...:

  The known values: `n` (the population, or the effective population the
  counts come from), `recov` (1 / the infectious period in days) and,
  for SEIR, `incub` (the latent period in days); optionally `crate`, a
  contact rate known from other data.

- known:

  The known values as a list instead (for example from
  [`known_values()`](https://sima-njf.github.io/epiworldRcalibrate/reference/known_values.md));
  values in `...` replace those in `known`.

- settings:

  Settings of the method, passed to
  [`DEoptim::DEoptim.control()`](https://rdrr.io/pkg/DEoptim/man/DEoptim.control.html)
  (DE), `stats::optim(control = )` (Nelder-Mead) or
  [`make_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/make_calibrator.md)
  (ABC, for example `list(n_particles = 500)`); with several methods, a
  list by method:
  `list(DE = list(itermax = 50), ABC_SMC = list(n_particles = 100))`.

- abc_distance:

  How the ABC methods compare the counts with a model run: `"summary"`
  (eleven summary statistics of the curve,
  [`epidemic_summary()`](https://sima-njf.github.io/epiworldRcalibrate/reference/epidemic_summary.md),
  each scaled by its spread over simulations from the prior; the
  default, as in the paper) or `"curve"` (the root mean squared
  difference of the whole curves).

- seed:

  Random seed, set before each method.

## Value

For one method, a `window_fit`: `estimate` (R0, ptran, crate and the
starting shares), `intervals` (95% ranges), `draws` (parameter sets for
[`predict_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/predict_cases.md)),
the observed counts, the known values and `diagnostics` (seconds and
model runs). For several methods, a `window_fits` list of them;
[`summary()`](https://rdrr.io/r/base/summary.html) gives a table and
[`plot()`](https://rdrr.io/r/graphics/plot.default.html) the 95% bands
of each method.

## Details

- `"DeepIMC"`:

  The trained any-length BiLSTM shipped with the package
  ([`window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/window_calibrator.md)):
  one pass of five networks, no model runs, well under a second. Windows
  of 15 to 365 days. The 95% R0 range comes from the errors of the 500
  most similar of 100,000 simulated calibration windows.

- `"ABC_SMC"`:

  ABC sequential Monte Carlo (Toni et al. 2009; Beaumont et al. 2009):
  200 particles, 6 generations, each tolerance the median distance of
  the previous generation, at most 30,000 model runs.

- `"ABC_MCMC"`:

  ABC Markov chain Monte Carlo (Marjoram et al. 2003): 3,000 random-walk
  steps (the last 1,500 kept), proposal s.d. 8% of each range, Gaussian
  kernel with its tolerance the 5% quantile of the distances of 200
  simulations from the prior.

- `"DE"`:

  Differential evolution,
  [`DEoptim::DEoptim()`](https://rdrr.io/pkg/DEoptim/man/DEoptim.html)
  with its defaults (population 10 x the number of unknowns, 200
  generations, F = 0.8, CR = 0.5), minimizing the sum of squared
  differences between the counts and one model run with a fixed seed.

- `"NELDERMEAD"`:

  Nelder-Mead, [`stats::optim()`](https://rdrr.io/r/stats/optim.html)
  with its defaults, started at the middle of the ranges; same fit as
  DE.

The spelling of `method` does not matter: `"ABC_SMC"`, `"ABC-SMC"` and
`"abc smc"` are the same method, as are `"NELDERMEAD"`, `"NelderMead"`
and `"Nelder-Mead"`.

All methods search R0 between 0.8 and 5 and the starting shares on the
log10 scale between 0.0001 and 0.4 (0.95 for the recovered share). A
curve alone shows only R0 = ptran x crate / recov, so the standard
methods fix the contact rate at the middle of its training range (10 for
SEIR, 3 for SIR) unless it is given (`crate =`, for example from a
contact survey); DeepIMC reports its own split of R0 into ptran and
crate, which is not reliable on its own.

## See also

[`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md)
to split, smooth and calibrate a whole curve;
[`predict_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/predict_cases.md)
for the bands;
[`known_values()`](https://sima-njf.github.io/epiworldRcalibrate/reference/known_values.md).

## Examples

``` r
if (FALSE) { # \dontrun{
data(flu_baltimore_1918)
y <- flu_baltimore_1918$cases[1:40]
fit <- calibrate_window(y, model = "SEIR", method = "DeepIMC",
                        n = 10000, recov = 0.25, incub = 1.4)
fit
plot(fit)

# The five methods on the same window (about 20 minutes on one core)
fits <- calibrate_window(y, model = "SEIR",
                         method = c("DeepIMC", "ABC_SMC", "ABC_MCMC", "DE", "NELDERMEAD"),
                         known = known_values("influenza", "SEIR"))
summary(fits)
plot(fits)
} # }
```
