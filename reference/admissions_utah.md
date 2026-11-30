# Daily hospital admissions for influenza and COVID-19 in Utah

Confirmed influenza and COVID-19 (adult plus pediatric) hospital
admissions in Utah. The source reports the admissions of the previous
day; `date` is the day of admission.

## Usage

``` r
admissions_utah
```

## Format

A data frame with 1,500 rows (13 March 2020 to 26 April 2024; one gap of
6 days in March 2020):

- date:

  Day of admission.

- influenza:

  Confirmed influenza admissions (`NA`: not reported).

- covid:

  Confirmed COVID-19 admissions (`NA`: not reported).

## Source

U.S. Department of Health and Human Services, COVID-19 Reported Patient
Impact and Hospital Capacity by State Timeseries,
<https://healthdata.gov/Hospital/COVID-19-Reported-Patient-Impact-and-Hospital-Capa/g62h-syeh>.

## See also

[real_data_waves](https://sima-njf.github.io/epiworldRcalibrate/reference/real_data_waves.md),
[`real_data_windows()`](https://sima-njf.github.io/epiworldRcalibrate/reference/real_data_windows.md)
