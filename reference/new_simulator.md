# Create a simulator object

Create a simulator object

## Usage

``` r
new_simulator(sample_parameters, run, type = "generic", name = NULL)
```

## Arguments

- sample_parameters:

  Function with argument `n_sims` that returns a data frame with one row
  per simulated parameter set.

- run:

  Function with arguments `parameters` and `seed`. `parameters` is a
  named list containing one row of the sampled parameter table. The
  function must return one numeric epidemic curve.

- type:

  Label for the epidemiological model, e.g. "SIR", "SEIR", "SIRH".

- name:

  Human-readable simulator name.

## Value

An object of class `simulator`.
