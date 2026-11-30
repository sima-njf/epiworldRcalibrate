# Standard calibration methods for windows of daily new infections

ABC-MCMC, ABC-SMC, differential evolution (DE) and Nelder-Mead, set up
the way someone with basic knowledge of these methods would use them,
and with the same unknowns and ranges as
[`window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/window_calibrator.md):
R0 between 0.8 and 5 and the state on the first day of the window (the
shares exposed (SEIR), infectious and recovered, searched on the log10
scale between 0.0001 and 0.4, 0.95 for recovered). By default
(`unknowns = "R0"`) the contact rate is fixed at the middle of its
training range and ptran = R0 x recov / crate, because only R0 = ptran x
crate / recov shapes a curve. With `unknowns = "ptran_crate"` the
methods search ptran (log10 scale, within the range of the training
data: 0.0038 to 0.25 for SEIR, 0.011 to 1 for SIR) and crate (5 to 15
for SEIR, 1 to 5 for SIR) instead, and R0 follows; the ABC methods then
give 95% ranges for ptran and crate, which show that only their product
is learned. A contact rate known from other data (a contact survey) can
be given with the known values (`crate = `); it replaces the middle of
the range, and ptran = R0 x recov / crate.

## Usage

``` r
window_baselines(
  model = c("SEIR", "SIR"),
  methods = c("ABC-MCMC", "ABC-SMC", "DE", "NelderMead"),
  settings = list(),
  unknowns = c("R0", "ptran_crate")
)
```

## Arguments

- model:

  `"SEIR"` or `"SIR"`.

- methods:

  Which methods: any of `"ABC-MCMC"`, `"ABC-SMC"`, `"DE"`,
  `"NelderMead"`, `"ABC-MCMC-summary"` and `"ABC-SMC-summary"`.

- settings:

  Optional named list of settings per method, for example
  `list(DE = list(itermax = 50), NelderMead = list(maxit = 1000))`:
  passed to
  [`DEoptim::DEoptim.control()`](https://rdrr.io/pkg/DEoptim/man/DEoptim.control.html),
  `stats::optim(control = )`, or
  [`make_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/make_calibrator.md)
  (ABC).

- unknowns:

  `"R0"` (search R0, contact rate fixed) or `"ptran_crate"` (search
  ptran and crate).

## Value

A named list of `calibrator` objects;
[`calibrate()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate.md)
returns a `window_fit`.

## Details

Default settings (change them with `settings`):

- ABC-MCMC:

  [`make_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/make_calibrator.md)
  defaults: 3,000 random-walk steps (1,500 burn-in), proposal sd 8% of
  each range, Gaussian kernel with tolerance 0.30 x the root mean square
  of the counts, root mean squared error.

- ABC-SMC:

  [`make_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/make_calibrator.md)
  defaults (200 particles, 6 generations, each tolerance the median
  distance of the previous generation), with its limits raised to 30,000
  model runs and 20,000 attempts per generation so that it finishes.

- DE:

  [`DEoptim::DEoptim()`](https://rdrr.io/pkg/DEoptim/man/DEoptim.html)
  with its defaults: population 10 x the number of unknowns, 200
  generations, F = 0.8, CR = 0.5; it always runs all 200 generations.
  Fit: sum of squared differences between the counts and one model run
  with a fixed seed.

- NelderMead:

  `stats::optim(method = "Nelder-Mead")` with its defaults, started at
  the middle of the ranges (values outside are rejected); it stops when
  its trial points give fits within 1.5e-8 of each other, or after 500
  runs. Same fit as DE.

- ABC-MCMC-summary, ABC-SMC-summary:

  The same ABC methods, comparing summary statistics of the curves
  ([`epidemic_summary()`](https://sima-njf.github.io/epiworldRcalibrate/reference/epidemic_summary.md):
  mean, peak, minimum, peak day, first and last week, the days by which
  25%, 50% and 75% of the cases happened, growth at the start and the
  end) instead of the whole curve, each statistic scaled by its spread
  over simulations from the prior. ABC-MCMC-summary first runs 200 prior
  simulations for the scales and takes as its tolerance the 5% quantile
  of their distances; ABC-SMC-summary takes the scales from its first
  generation. Not in the default `methods`.

## Examples

``` r
if (FALSE) { # \dontrun{
baselines <- window_baselines("SEIR")
fit <- calibrate(cases, baselines$`ABC-SMC`, n = 10000, recov = 1 / 7, incub = 5)
# ptran and crate searched directly:
smc <- window_baselines("SEIR", methods = "ABC-SMC", unknowns = "ptran_crate")
fit2 <- calibrate(cases, smc$`ABC-SMC`, n = 10000, recov = 1 / 7, incub = 5)
fit2$intervals
} # }
```
