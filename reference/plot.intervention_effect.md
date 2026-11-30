# Plot the epidemic without a measure

The observed counts around the cut, the band of each part's own fit
(blue), the band of the part before the cut run on over the part after
it (pink: the epidemic without the change), the cut (dashed) and the
measure (dotted).

## Usage

``` r
# S3 method for class 'intervention_effect'
plot(x, main = NULL, xlab = "", ylab = "Daily count", ...)
```

## Arguments

- x:

  An `intervention_effect`.

- main, xlab, ylab:

  Title and axis labels.

- ...:

  Passed to [`plot()`](https://rdrr.io/r/graphics/plot.default.html).

## Value

`x`, invisibly.
