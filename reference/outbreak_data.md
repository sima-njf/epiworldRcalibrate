# Daily counts of outbreaks used in the paper

Daily new cases (by date of symptom onset) or hospital admissions of the
outbreaks of the paper's real-data analysis. Each is a data frame with
`date` and `cases` (`covid_admissions_utah`: `date` and `admissions`).
The name in
[interventions](https://sima-njf.github.io/epiworldRcalibrate/reference/interventions.md)`$outbreak`
is given for each, so that the dated measures of an outbreak can be
found with `subset(interventions, outbreak == "Hong Kong SARS 2003")`.

## Format

Data frames with `date` (class `Date`) and `cases` (integer).

## Source

See each dataset above; built by `data-raw/paper_data.R`. Donnelly CA et
al. (2003), Epidemiological determinants of spread of causal agent of
severe acute respiratory syndrome in Hong Kong, The Lancet 361,
1761-1766. Jombart T et al. (2020), outbreaks: a compilation of disease
outbreak data (R package). Cori A et al. (2013), American Journal of
Epidemiology 178, 1505-1512 (EpiEstim).

## Details

- covid_admissions_utah:

  COVID-19 hospital admissions in Utah by day of admission, 6 March 2020
  to 2025 (Utah Department of Health and Human Services). The paper uses
  four waves: spring 2020 (6 March to 30 June), fall-winter 2020 (1
  September 2020 to 28 February 2021), Delta 2021 (15 June to 30
  November) and Omicron 2021-22 (1 December 2021 to 31 March 2022).
  Outbreak: `"Utah COVID-19"`.

- sars_hongkong_2003:

  SARS in Hong Kong, 2003, 107 days (Donnelly et al. 2003). Outbreak:
  `"Hong Kong SARS 2003"`.

- ebola_sierraleone_2014:

  Ebola in Sierra Leone, 2014-15, 483 days (WHO Ebola Response Team).
  Outbreak: `"Sierra Leone Ebola 2014-15"`.

- sars_toronto_2003:

  SARS in Toronto, 2003, 110 days (R package `outbreaks`,
  `sars_canada_2003`, all four sources of infection added). Outbreak:
  `"Toronto SARS 2003"`.

- mers_korea_2015:

  MERS in South Korea, 2015, 36 days (`outbreaks`, `mers_korea_2015`,
  cases by date of onset). Outbreak: `"South Korea MERS 2015"`.

- smallpox_kosovo_1972:

  Smallpox in Kosovo, 1972, 57 days (R package `EpiEstim`,
  `Smallpox1972`). Outbreak: `"Kosovo smallpox 1972"`.

- flu_pennsylvania_2009:

  Pandemic influenza in a Pennsylvania school, 2009, 32 days
  (`EpiEstim`, `Flu2009`). Outbreak:
  `"Pennsylvania school influenza 2009"`.

- measles_hagelloch_1861:

  Measles in Hagelloch, Germany, 1861, 87 days (`outbreaks`,
  `measles_hagelloch_1861`, by date of prodrome). No dated measures.

- ebola_kikwit_1995:

  Ebola in Kikwit, Democratic Republic of the Congo, 1995, 192 days
  (`outbreaks`, `ebola_kikwit_1995`). Outbreak: `"Kikwit Ebola 1995"`.

The paper also uses
[flu_baltimore_1918](https://sima-njf.github.io/epiworldRcalibrate/reference/flu_baltimore_1918.md)
(outbreak `"Baltimore influenza 1918"`), the influenza admissions of
[admissions_utah](https://sima-njf.github.io/epiworldRcalibrate/reference/admissions_utah.md),
the Utah cases of
[covid_utah](https://sima-njf.github.io/epiworldRcalibrate/reference/covid_utah.md)
and the COVID-19 waves of
[covid_waves_2020](https://sima-njf.github.io/epiworldRcalibrate/reference/covid_waves_2020.md).

## See also

[interventions](https://sima-njf.github.io/epiworldRcalibrate/reference/interventions.md),
[`known_values()`](https://sima-njf.github.io/epiworldRcalibrate/reference/known_values.md),
[`calibrate_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/calibrate_curve.md)

## Examples

``` r
data(sars_hongkong_2003)
plot(sars_hongkong_2003$date, sars_hongkong_2003$cases, type = "h")
```
