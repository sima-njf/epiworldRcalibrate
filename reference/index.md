# Package index

## Calibrate a window

DeepIMC and the four standard methods, for the SEIR and SIR models.

- [`calibrate_window()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_window.md)
  : Calibrate a window of daily counts with DeepIMC or a standard method
- [`plot(`*`<window_fit>`*`)`](https://sima-njf.github.io/epiworldRcalibrate/reference/plot.window_fit.md)
  [`plot(`*`<window_fits>`*`)`](https://sima-njf.github.io/epiworldRcalibrate/reference/plot.window_fit.md)
  : Plot the fit of a window
- [`known_values()`](https://sima-njf.github.io/epiworldRcalibrate/reference/known_values.md)
  : The known values of a disease
- [`window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/window_calibrator.md)
  : DeepIMC: the trained calibrator for windows of daily new infections
- [`window_baselines()`](https://sima-njf.github.io/epiworldRcalibrate/reference/window_baselines.md)
  : Standard calibration methods for windows of daily new infections
- [`calibrate()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate.md)
  : Calibrate observed data
- [`calibration_estimate()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibration_estimate.md)
  : Extract a point estimate from a calibration result

## Whole curves: smoothing, splitting, recovering

Calibrate a whole real curve, with or without smoothing and splitting,
and check the result.

- [`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md)
  : Calibrate a whole epidemic curve, with or without smoothing and
  splitting
- [`split_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/split_curve.md)
  [`plot(`*`<curve_split>`*`)`](https://sima-njf.github.io/epiworldRcalibrate/reference/split_curve.md)
  : Split an epidemic curve where its growth rate changes
- [`smooth_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/smooth_cases.md)
  : Smooth daily counts
- [`recover_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/recover_curve.md)
  [`run_epidemic()`](https://sima-njf.github.io/epiworldRcalibrate/reference/recover_curve.md)
  [`plot(`*`<curve_run>`*`)`](https://sima-njf.github.io/epiworldRcalibrate/reference/recover_curve.md)
  : Recover the epidemic curve from a calibration, and show it

## Interventions

Where the curve changed after a known measure, and the epidemic without
it.

- [`find_intervention()`](https://sima-njf.github.io/epiworldRcalibrate/reference/find_intervention.md)
  : Find the breakpoint of a curve that follows a known measure
- [`intervention_effect()`](https://sima-njf.github.io/epiworldRcalibrate/reference/intervention_effect.md)
  : The epidemic without a measure: cases expected and averted
- [`plot(`*`<intervention_effect>`*`)`](https://sima-njf.github.io/epiworldRcalibrate/reference/plot.intervention_effect.md)
  : Plot the epidemic without a measure

## Predictions and scores

Bands of daily cases from a fit, how well they match the counts, and
comparisons of methods.

- [`predict_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/predict_cases.md)
  : Predict daily cases from a window fit
- [`score_band()`](https://sima-njf.github.io/epiworldRcalibrate/reference/score_band.md)
  : Score a band from predict_cases()
- [`interval_score()`](https://sima-njf.github.io/epiworldRcalibrate/reference/interval_score.md)
  [`coverage()`](https://sima-njf.github.io/epiworldRcalibrate/reference/interval_score.md)
  : Coverage and interval score of a band
- [`compare_methods()`](https://sima-njf.github.io/epiworldRcalibrate/reference/compare_methods.md)
  : Compare calibration methods on windows of daily new infections
- [`plot_bands()`](https://sima-njf.github.io/epiworldRcalibrate/reference/plot_bands.md)
  : Plot the 95% bands of several methods
- [`plot_comparison()`](https://sima-njf.github.io/epiworldRcalibrate/reference/plot_comparison.md)
  : Compare methods: errors, coverage, interval score and time
- [`plot_estimates()`](https://sima-njf.github.io/epiworldRcalibrate/reference/plot_estimates.md)
  : Estimates with 95% ranges, by window and method
- [`plot_ptran_crate()`](https://sima-njf.github.io/epiworldRcalibrate/reference/plot_ptran_crate.md)
  : The draws of fits in the ptran-crate plane

## Data

Real epidemic curves and the dates of their measures; load them with
data().

- [`outbreak_data`](https://sima-njf.github.io/epiworldRcalibrate/reference/outbreak_data.md)
  [`covid_admissions_utah`](https://sima-njf.github.io/epiworldRcalibrate/reference/outbreak_data.md)
  [`sars_hongkong_2003`](https://sima-njf.github.io/epiworldRcalibrate/reference/outbreak_data.md)
  [`ebola_sierraleone_2014`](https://sima-njf.github.io/epiworldRcalibrate/reference/outbreak_data.md)
  [`sars_toronto_2003`](https://sima-njf.github.io/epiworldRcalibrate/reference/outbreak_data.md)
  [`mers_korea_2015`](https://sima-njf.github.io/epiworldRcalibrate/reference/outbreak_data.md)
  [`smallpox_kosovo_1972`](https://sima-njf.github.io/epiworldRcalibrate/reference/outbreak_data.md)
  [`flu_pennsylvania_2009`](https://sima-njf.github.io/epiworldRcalibrate/reference/outbreak_data.md)
  [`measles_hagelloch_1861`](https://sima-njf.github.io/epiworldRcalibrate/reference/outbreak_data.md)
  [`ebola_kikwit_1995`](https://sima-njf.github.io/epiworldRcalibrate/reference/outbreak_data.md)
  : Daily counts of outbreaks used in the paper
- [`covid_waves_2020`](https://sima-njf.github.io/epiworldRcalibrate/reference/covid_waves_2020.md)
  : COVID-19 waves of 2020 with dated restrictions
- [`interventions`](https://sima-njf.github.io/epiworldRcalibrate/reference/interventions.md)
  : Dated measures of the outbreaks
- [`disease_parameters`](https://sima-njf.github.io/epiworldRcalibrate/reference/disease_parameters.md)
  : Incubation period and serial interval of the diseases of the paper
- [`flu_baltimore_1918`](https://sima-njf.github.io/epiworldRcalibrate/reference/flu_baltimore_1918.md)
  : Daily influenza cases in Baltimore, 1918
- [`covid_utah`](https://sima-njf.github.io/epiworldRcalibrate/reference/covid_utah.md)
  : Daily COVID-19 cases in Utah
- [`admissions_utah`](https://sima-njf.github.io/epiworldRcalibrate/reference/admissions_utah.md)
  : Daily hospital admissions for influenza and COVID-19 in Utah
- [`covid_us_states`](https://sima-njf.github.io/epiworldRcalibrate/reference/covid_us_states.md)
  : Daily COVID-19 cases in US states
- [`real_data_waves`](https://sima-njf.github.io/epiworldRcalibrate/reference/real_data_waves.md)
  : The real-data waves of the report
- [`wave_data()`](https://sima-njf.github.io/epiworldRcalibrate/reference/wave_data.md)
  : The daily counts of a real-data wave
- [`real_data_windows()`](https://sima-njf.github.io/epiworldRcalibrate/reference/real_data_windows.md)
  : Windows of real data for calibrate() and compare_methods()

## Train your own DeepIMC networks

Simulate training data and train or tune networks for other ranges or
models.

- [`simulate_window_data()`](https://sima-njf.github.io/epiworldRcalibrate/reference/simulate_window_data.md)
  : Simulate training data for an any-length BiLSTM
- [`train_window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/train_window_calibrator.md)
  : Train an any-length BiLSTM for windows of daily new infections
- [`tune_window_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/tune_window_calibrator.md)
  : Tune the settings of an any-length BiLSTM

## General interface for other models and methods

Simulators, training data, calibrators and comparisons for any model.

- [`new_simulator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/new_simulator.md)
  : Create a simulator object
- [`sir_simulator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/sir_simulator.md)
  : Create the current epiworldR SIR simulator
- [`seir_simulator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/seir_simulator.md)
  : Create the current epiworldR SEIR simulator
- [`simulate_training_data()`](https://sima-njf.github.io/epiworldRcalibrate/reference/simulate_training_data.md)
  : Generate a generic simulation bank
- [`simulate_from_parameters()`](https://sima-njf.github.io/epiworldRcalibrate/reference/simulate_from_parameters.md)
  : Simulate one curve from a simulator
- [`generate_sir_training_data()`](https://sima-njf.github.io/epiworldRcalibrate/reference/generate_sir_training_data.md)
  : Generate the built-in SIR training bank
- [`generate_seir_training_data()`](https://sima-njf.github.io/epiworldRcalibrate/reference/generate_seir_training_data.md)
  : Generate the built-in SEIR training bank
- [`new_training_data()`](https://sima-njf.github.io/epiworldRcalibrate/reference/new_training_data.md)
  : Create a generic training-data object
- [`read_training_data()`](https://sima-njf.github.io/epiworldRcalibrate/reference/read_training_data.md)
  : Read externally generated training data
- [`save_training_data()`](https://sima-njf.github.io/epiworldRcalibrate/reference/save_training_data.md)
  : Save a training bank
- [`bilstm_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/bilstm_calibrator.md)
  : Create a BiLSTM calibrator from a saved model directory
- [`train_bilstm_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/train_bilstm_calibrator.md)
  : Train the generic BiLSTM calibrator
- [`pretrained_sir_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/pretrained_sir_calibrator.md)
  : Create the original pretrained SIR BiLSTM calibrator
- [`make_calibrator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/make_calibrator.md)
  : Build a calibration method by name
- [`baseline_calibrators()`](https://sima-njf.github.io/epiworldRcalibrate/reference/baseline_calibrators.md)
  : Create the standard comparison baselines
- [`compare_calibrators()`](https://sima-njf.github.io/epiworldRcalibrate/reference/compare_calibrators.md)
  : Compare calibration methods on the same observation
- [`epidemic_summary()`](https://sima-njf.github.io/epiworldRcalibrate/reference/epidemic_summary.md)
  : Summary statistics of an epidemic curve
