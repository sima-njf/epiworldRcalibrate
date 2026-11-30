# The known values of a disease

The values the models need besides the counts, as in the paper, from the
incubation period and serial interval in
[disease_parameters](https://sima-njf.github.io/epiworldRcalibrate/reference/disease_parameters.md):
for SEIR, `incub` = the incubation period and `recov` = 1 / (serial
interval minus incubation period, at least 4 days); for SIR, `recov` = 1
/ the serial interval (between 4 and 14 days).

## Usage

``` r
known_values(disease, model = c("SEIR", "SIR"), n = 10000)
```

## Arguments

- disease:

  One of `disease_parameters$disease`: `"COVID-19"`, `"influenza"`,
  `"SARS"`, `"Ebola"`, `"MERS"`, `"smallpox"`, `"measles"`.

- model:

  `"SEIR"` or `"SIR"`.

- n:

  The (effective) population the counts come from. The shipped networks
  were trained on populations of 5,000 to 10,000; the paper uses 10,000
  for every curve.

## Value

A list with `n`, `recov` and, for SEIR, `incub`.

## Examples

``` r
known_values("COVID-19", "SEIR")
#> $n
#> [1] 10000
#> 
#> $recov
#> [1] 0.25
#> 
#> $incub
#> [1] 5.2
#> 
known_values("influenza", "SIR")
#> $n
#> [1] 10000
#> 
#> $recov
#> [1] 0.25
#> 
```
