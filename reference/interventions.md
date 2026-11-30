# Dated measures of the outbreaks

Restrictions and relaxations with their dates, for the outbreaks in
[outbreak_data](https://sima-njf.github.io/epiworldRcalibrate/reference/outbreak_data.md),
[flu_baltimore_1918](https://sima-njf.github.io/epiworldRcalibrate/reference/flu_baltimore_1918.md),
Utah COVID-19 and the waves of
[covid_waves_2020](https://sima-njf.github.io/epiworldRcalibrate/reference/covid_waves_2020.md).
The measures of the COVID-19 waves are the days, from 30 days before the
wave to its end, on which OxCGRT raises school closing to some or all
schools, workplace closing to some or all non-essential workplaces,
restrictions on gatherings to at most 100 or 10 people, or a
stay-at-home requirement; the measures of the same day are joined. The
other measures come from news reports and the literature (the `source`
of each).

## Usage

``` r
interventions
```

## Format

A data frame with 117 rows:

- outbreak:

  The outbreak, for example `"Utah COVID-19"`, `"Hong Kong SARS 2003"`,
  `"New Zealand COVID-19"`.

- date:

  Date of the measure.

- measure:

  What was done.

- kind:

  `"restriction"`, `"relaxation"` or `"event"` (for example the first
  case diagnosed).
  [`find_intervention()`](https://sima-njf.github.io/epiworldRcalibrate/reference/find_intervention.md)
  uses the restrictions.

- scope:

  `"national"`, `"state"`, `"county"`, ...

- source:

  A link or reference.

## Source

Hale T et al. (2021), A global panel database of pandemic policies
(Oxford COVID-19 Government Response Tracker), Nature Human Behaviour 5,
529-538, <https://github.com/OxCGRT/covid-policy-dataset> (CC BY 4.0);
and the sources in the `source` column.

## See also

[`find_intervention()`](https://sima-njf.github.io/epiworldRcalibrate/reference/find_intervention.md),
[`intervention_effect()`](https://sima-njf.github.io/epiworldRcalibrate/reference/intervention_effect.md)

## Examples

``` r
data(interventions)
subset(interventions, outbreak == "Utah COVID-19")
#>          outbreak       date
#> 110 Utah COVID-19 2020-03-27
#> 111 Utah COVID-19 2020-06-27
#> 112 Utah COVID-19 2020-11-09
#> 113 Utah COVID-19 2021-04-10
#> 114 Utah COVID-19 2022-01-08
#>                                                                                       measure
#> 110                                                            Stay Safe, Stay Home directive
#> 111                                            Mask mandates in Salt Lake and Summit counties
#> 112 Statewide mask mandate and state of emergency; social gatherings limited to the household
#> 113                                                               Statewide mask mandate ends
#> 114                                                   30-day mask mandate in Salt Lake County
#>            kind  scope
#> 110 restriction  state
#> 111 restriction county
#> 112 restriction  state
#> 113  relaxation  state
#> 114 restriction county
#>                                                                                                                                                        source
#> 110                                                                https://www.kpcw.org/local-news/2020-03-27/gov-herbert-urges-utahns-to-stay-safe-stay-home
#> 111                                                          https://www.ksl.com/article/50008141/salt-lake-countys-mask-mandate-extended-through-end-of-2020
#> 112 https://www.npr.org/sections/coronavirus-live-updates/2020/11/09/933055781/utah-gov-announces-statewide-mask-mandate-citing-steep-spike-in-covid-19-cases
#> 113              https://www.kuer.org/health-science-environment/2021-03-08/utahs-mask-mandate-set-to-expire-april-10-will-salt-lake-county-institute-its-own
#> 114                                                                https://www.ksl.com/article/50324185/salt-lake-county-mask-mandate-to-take-effect-saturday
```
