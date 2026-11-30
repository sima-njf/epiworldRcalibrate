# Generate a generic simulation bank

This function is model-agnostic. It samples parameter rows from the
supplied simulator and calls the simulator once for each row.

## Usage

``` r
simulate_training_data(simulator, n_sims, seed = 122)
```

## Arguments

- simulator:

  A `simulator` object created with
  [`new_simulator()`](https://sima-njf.github.io/epiworldRcalibrate/reference/new_simulator.md).

- n_sims:

  Number of simulations.

- seed:

  Master seed used for parameter sampling and per-simulation seeds.

## Value

A list with `theta` (parameter table) and `observations` (curve matrix).
