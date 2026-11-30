# The draws of fits in the ptran-crate plane

Shows why only R0 = ptran x crate / recov is learned: the draws of a
method that searches ptran and crate (for example ABC-SMC from
`window_baselines(unknowns = "ptran_crate")`) spread along the curve of
constant R0 instead of around one point.

## Usage

``` r
plot_ptran_crate(fits, truth = NULL, ncol = min(3, length(fits)))
```

## Arguments

- fits:

  A `window_fit` or a named list of them.

- truth:

  Optional true values, `c(ptran = , crate = )`; its R0 curve is drawn
  in orange.

- ncol:

  Number of panel columns.

## Value

Invisibly, `NULL`.
