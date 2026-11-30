# Changelog

## epiworldRcalibrate 1.0.0

- DeepIMC: trained any-length bidirectional LSTMs for the SEIR and SIR
  models
  ([`window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/window_calibrator.md)),
  for windows of 15 to 365 days from any part of an epidemic, with a 95%
  range for R0 and the state on the first day of the window.
- [`calibrate_window()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_window.md):
  one function for DeepIMC and the four standard methods (`"ABC_SMC"`,
  `"ABC_MCMC"`, `"DE"`, `"NELDERMEAD"`), for SEIR and SIR, one method or
  several at once, with
  [`summary()`](https://rdrr.io/r/base/summary.html) and
  [`plot()`](https://rdrr.io/r/graphics/plot.default.html) methods.
- [`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md):
  whole curves with or without smoothing (7-day moving average by
  default, Gaussian kernels, bandwidth chosen by cross-validation or by
  calibration) and with or without splitting where the growth rate
  changes
  ([`split_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/split_curve.md),
  segmented regression).
- [`recover_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/recover_curve.md)
  (also
  [`run_epidemic()`](https://sima-njf.github.io/epiworldRcalibrate/reference/recover_curve.md)):
  the epidemic the estimates imply, with plots that mark known measures.
- [`find_intervention()`](https://sima-njf.github.io/epiworldRcalibrate/reference/find_intervention.md)
  and
  [`intervention_effect()`](https://sima-njf.github.io/epiworldRcalibrate/reference/intervention_effect.md):
  the breakpoint that follows a known restriction, and the cases
  expected without it and averted.
- New datasets: `covid_admissions_utah`, `sars_hongkong_2003`,
  `ebola_sierraleone_2014`, `sars_toronto_2003`, `mers_korea_2015`,
  `smallpox_kosovo_1972`, `flu_pennsylvania_2009`,
  `measles_hagelloch_1861`, `ebola_kikwit_1995`, `covid_waves_2020`,
  `interventions`, `disease_parameters`;
  [`known_values()`](https://sima-njf.github.io/epiworldRcalibrate/reference/known_values.md).
- Three vignettes: calibrating windows, real curves, and interventions.
- The functions of version 0.1 (`calibrate_sir()`,
  `estimate_sir_parameters()`, `init_bilstm_model()`, …) are replaced by
  `calibrate_window(model = "SIR")`; the original 61-day SIR network is
  still available through
  [`pretrained_sir_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/pretrained_sir_calibrator.md).

## epiworldRcalibrate 0.1.0

- First version
