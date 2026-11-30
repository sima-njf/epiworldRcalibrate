# The daily counts of a real-data wave

The daily counts of a real-data wave

## Usage

``` r
wave_data(wave)
```

## Arguments

- wave:

  A name from `real_data_waves$wave`, for example
  `"New York Omicron 2021-22"`.

## Value

A data frame with `time` (date, or day for Baltimore 1918) and `count`
(daily new cases or admissions; cases per 10,000 people for US states),
with the known values `n`, `recov` and `incub` as attributes.

## Examples

``` r
w <- wave_data("Utah flu 2022-23")
plot(w$time, w$count, type = "h")
```
