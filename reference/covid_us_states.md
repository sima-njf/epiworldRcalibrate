# Daily COVID-19 cases in US states

Daily new COVID-19 cases in the 50 US states and Washington, DC, from 22
January 2020 to 9 March 2023: the daily differences of the cumulative
county counts added up per state (negative corrections set to 0).

## Usage

``` r
covid_us_states
```

## Format

A data frame with 58,293 rows:

- state:

  State name.

- date:

  Date of report.

- cases:

  Daily new cases.

- population:

  State population (sum of the county populations in the source).

## Source

COVID-19 Data Repository by the Center for Systems Science and
Engineering (CSSE) at Johns Hopkins University,
<https://github.com/CSSEGISandData/COVID-19> (CC BY 4.0). Dong E, Du H,
Gardner L (2020). An interactive web-based dashboard to track COVID-19
in real time. The Lancet Infectious Diseases 20(5), 533-534.

## See also

[real_data_waves](https://sima-njf.github.io/epiworldRcalibrate/reference/real_data_waves.md),
[`real_data_windows()`](https://sima-njf.github.io/epiworldRcalibrate/reference/real_data_windows.md)
