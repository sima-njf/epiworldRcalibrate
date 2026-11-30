# Create a generic training-data object

Use this when the package cannot simulate the user's epidemiological
model. The user supplies one parameter row and one observed time series
per simulation. `observations` can represent cases, hospitalizations,
deaths, prevalence, or any other numeric series used by the calibrator.

## Usage

``` r
new_training_data(parameters, observations, type = "generic", source = "user")
```

## Arguments

- parameters:

  Data frame with one row per simulation and named columns.

- observations:

  Numeric matrix/data.frame with one row per simulation.

- type:

  Optional epidemiological model label.

- source:

  Optional description of where the training data came from.

## Value

An object of class `training_data`.
