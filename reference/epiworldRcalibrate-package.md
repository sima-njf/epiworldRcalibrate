# epiworldRcalibrate: calibrate agent-based epidemic models in seconds

The package calibrates the SEIR and SIR agent-based models of epiworldR
from daily counts, with DeepIMC (a trained bidirectional LSTM) or four
standard methods, and works with whole curves and interventions.

## Details

The main functions:

- [`calibrate_window()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_window.md):
  one window of daily counts, with `"DeepIMC"`, `"ABC_SMC"`,
  `"ABC_MCMC"`, `"DE"` or `"NELDERMEAD"`, for SEIR or SIR.

- [`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md):
  a whole curve, with or without smoothing and with or without splitting
  it where its growth rate changes
  ([`split_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/split_curve.md),
  [`smooth_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/smooth_cases.md)).

- [`recover_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/recover_curve.md):
  the epidemic the estimates imply, run again with the agent-based
  model, and its plot (with the known measures marked).

- [`find_intervention()`](https://sima-njf.github.io/epiworldRcalibrate/reference/find_intervention.md)
  and
  [`intervention_effect()`](https://sima-njf.github.io/epiworldRcalibrate/reference/intervention_effect.md):
  the breakpoint that follows a known measure, and the cases expected
  without it.

- [`predict_cases()`](https://sima-njf.github.io/epiworldRcalibrate/reference/predict_cases.md),
  [`coverage()`](https://sima-njf.github.io/epiworldRcalibrate/reference/interval_score.md),
  [`interval_score()`](https://sima-njf.github.io/epiworldRcalibrate/reference/interval_score.md):
  bands and scores.

- Data:
  [outbreak_data](https://sima-njf.github.io/epiworldRcalibrate/reference/outbreak_data.md),
  [covid_waves_2020](https://sima-njf.github.io/epiworldRcalibrate/reference/covid_waves_2020.md),
  [interventions](https://sima-njf.github.io/epiworldRcalibrate/reference/interventions.md),
  [flu_baltimore_1918](https://sima-njf.github.io/epiworldRcalibrate/reference/flu_baltimore_1918.md),
  [covid_utah](https://sima-njf.github.io/epiworldRcalibrate/reference/covid_utah.md),
  [admissions_utah](https://sima-njf.github.io/epiworldRcalibrate/reference/admissions_utah.md),
  [covid_us_states](https://sima-njf.github.io/epiworldRcalibrate/reference/covid_us_states.md),
  [disease_parameters](https://sima-njf.github.io/epiworldRcalibrate/reference/disease_parameters.md)
  and
  [`known_values()`](https://sima-njf.github.io/epiworldRcalibrate/reference/known_values.md).

See the vignettes:
[`vignette("calibrating-windows")`](https://sima-njf.github.io/epiworldRcalibrate/articles/calibrating-windows.md),
[`vignette("real-curves")`](https://sima-njf.github.io/epiworldRcalibrate/articles/real-curves.md)
and
[`vignette("interventions")`](https://sima-njf.github.io/epiworldRcalibrate/articles/interventions.md).

## How to cite

If you use epiworldRcalibrate in published work, please cite it. Run
`citation("epiworldRcalibrate")` in R for the full entry.

## See also

Useful links:

- <https://sima-njf.github.io/epiworldRcalibrate/>

- <https://github.com/sima-njf/epiworldRcalibrate>

- Report bugs at <https://github.com/sima-njf/epiworldRcalibrate/issues>

## Author

**Maintainer**: Sima Najafzadehkhoei <sima.njf@utah.edu>
([ORCID](https://orcid.org/0009-0002-6253-2910))

Authors:

- George Vega Yon <g.vegayon@gmail.com>
  ([ORCID](https://orcid.org/0000-0002-3171-0844))

- Jake Wagoner <jakew@sci.utah.edu>

- Bernardo Modenesi <bmodenesi@gmail.com>

Other contributors:

- Centers for Disease Control and Prevention (Award number 1U01CK000585;
  75D30121F00003) \[funder\]
