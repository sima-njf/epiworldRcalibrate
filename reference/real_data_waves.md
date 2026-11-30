# The real-data waves of the report

The 35 waves used to compare the methods on real data: COVID-19 in 10 US
states that reported every day (fall 2020, Delta 2021 and Omicron
2021-22), Utah COVID-19 cases (the last 365 days of the data and the
summer 2023 wave), Utah influenza admissions (2022-23 and 2023-24
seasons) and Baltimore 1918. A season is the part with the peak, between
the last week without cases before the peak and the first one after it.

## Usage

``` r
real_data_waves
```

## Format

A data frame with one row per wave:

- wave:

  Name of the wave.

- group:

  `"US states"` or `"Utah and Baltimore"`.

- dataset, region, column:

  Where the counts are: the dataset, the state (or `"Utah"`,
  `"Baltimore"`) and the column.

- start, end:

  First and last day of the wave (`NA`: the whole series).

- n:

  Population size given to the models.

- recov, incub:

  Known recovery rate and incubation period (days): 1/7 and 5 for
  COVID-19, 0.25 and 2 for influenza.

- disease:

  `"COVID-19"` or `"influenza"`.

- per_10000:

  `TRUE` when the counts are scaled to cases per 10,000 people (US
  states, with `n` = 10,000).

## See also

[`wave_data()`](https://sima-njf.github.io/epiworldRcalibrate/reference/wave_data.md),
[`real_data_windows()`](https://sima-njf.github.io/epiworldRcalibrate/reference/real_data_windows.md)
