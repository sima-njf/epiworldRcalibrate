# Incubation period and serial interval of the diseases of the paper

Used by
[`known_values()`](https://sima-njf.github.io/epiworldRcalibrate/reference/known_values.md)
to give the known values of the models.

## Usage

``` r
disease_parameters
```

## Format

A data frame with one row per disease:

- disease:

  `"COVID-19"`, `"influenza"`, `"SARS"`, `"Ebola"`, `"MERS"`,
  `"smallpox"`, `"measles"`.

- incubation:

  Mean incubation period (days).

- serial_interval, serial_interval_sd:

  Mean and standard deviation of the serial interval (days).

- source:

  References.

## Source

See the `source` column.

## Examples

``` r
data(disease_parameters)
disease_parameters[, 1:4]
#>     disease incubation serial_interval serial_interval_sd
#> 1  COVID-19        5.2             7.5                3.4
#> 2 influenza        1.4             2.6                1.5
#> 3      SARS        6.4             8.4                3.8
#> 4     Ebola       11.4            15.3                9.3
#> 5      MERS        6.7            12.6                2.8
#> 6  smallpox       12.0            22.4                6.1
#> 7   measles       12.5            14.9                3.9
```
