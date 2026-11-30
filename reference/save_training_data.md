# Save a training bank

The Python trainer only needs a parameter table and an observed-curve
matrix. `name` can be "sir", "seir", "sirh", or any future model label.

## Usage

``` r
save_training_data(x, name, output_dir = tempdir())
```

## Arguments

- x:

  A `training_data` object (with `theta`, a data frame of parameters,
  and `observations`, one curve per row).

- name:

  Model label used in the file names.

- output_dir:

  Directory to write the two CSV files to.

## Value

Invisibly, the paths of the files written.
