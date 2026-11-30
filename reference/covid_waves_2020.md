# COVID-19 waves of 2020 with dated restrictions

Daily COVID-19 cases (by date of report) of 27 waves of 2020 in
countries, Australian states, Canadian provinces and Hong Kong, chosen
because their restrictions are dated in the Oxford COVID-19 Government
Response Tracker (OxCGRT); the restrictions are in
[interventions](https://sima-njf.github.io/epiworldRcalibrate/reference/interventions.md).
Negative corrections are set to 0.

## Usage

``` r
covid_waves_2020
```

## Format

A data frame with 2,371 rows:

- region:

  Country, state, province or territory.

- wave:

  For example `"first wave 2020"`.

- outbreak:

  The name in
  [interventions](https://sima-njf.github.io/epiworldRcalibrate/reference/interventions.md)`$outbreak`,
  for example `"New Zealand COVID-19"`.

- date:

  Date of report.

- cases:

  Daily new cases.

## Source

COVID-19 Data Repository by the Center for Systems Science and
Engineering (CSSE) at Johns Hopkins University,
<https://github.com/CSSEGISandData/COVID-19> (CC BY 4.0).

## See also

[interventions](https://sima-njf.github.io/epiworldRcalibrate/reference/interventions.md),
[`find_intervention()`](https://sima-njf.github.io/epiworldRcalibrate/reference/find_intervention.md),
[`intervention_effect()`](https://sima-njf.github.io/epiworldRcalibrate/reference/intervention_effect.md)

## Examples

``` r
data(covid_waves_2020)
unique(covid_waves_2020$region)
#>  [1] "Luxembourg"       "Czechia"          "Croatia"          "Norway"          
#>  [5] "Estonia"          "Hungary"          "Cyprus"           "Iceland"         
#>  [9] "New Zealand"      "New South Wales"  "Hong Kong"        "Denmark"         
#> [13] "Finland"          "Greece"           "Slovenia"         "Malaysia"        
#> [17] "Thailand"         "Victoria"         "South Korea"      "Lithuania"       
#> [21] "Slovakia"         "Bulgaria"         "British Columbia" "Alberta"         
#> [25] "Austria"          "Israel"           "Japan"           
nz <- subset(covid_waves_2020, region == "New Zealand")
plot(nz$date, nz$cases, type = "h")
```
