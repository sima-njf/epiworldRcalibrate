# Split an epidemic curve where its growth rate changes

Segmented (breakpoint) regression (Muggeo, 2003; R package `segmented`),
as Kuechenhoff et al. (2021) used it for the first COVID-19 wave in
Germany: a negative binomial regression of the daily counts on time
whose slope, the growth rate of log counts per day, changes at K
breakpoints, with day-of-week effects if `weekday = TRUE` (for counts by
date of report). K = 0 to `max_breakpoints` is chosen by BIC among the
fits whose parts all have at least `min_days` days. For each K the
breakpoints are estimated by
[`segmented::segmented()`](https://rdrr.io/pkg/segmented/man/segmented.html)
(20 bootstrap restarts), alternating with the negative binomial size.

## Usage

``` r
split_curve(
  cases,
  dates = NULL,
  weekday = FALSE,
  max_breakpoints = 5L,
  min_days = 15L
)

# S3 method for class 'curve_split'
plot(
  x,
  interventions = NULL,
  main = "Segmented regression",
  xlab = "",
  ylab = "Daily count",
  ...
)
```

## Arguments

- cases:

  Daily counts.

- dates:

  Optional dates of the counts (class `Date`); by default the days are
  numbered 1, 2, ...

- weekday:

  Add day-of-week effects (needs `dates`).

- max_breakpoints:

  The largest number of breakpoints tried.

- min_days:

  The shortest part allowed (15, the shortest window of the shipped
  networks).

- x:

  A `curve_split`.

- interventions:

  Known measures to mark (see
  [`recover_curve()`](https://sima-njf.github.io/epiworldRcalibrate/reference/recover_curve.md)).

- main, xlab, ylab:

  Title and axis labels.

- ...:

  Passed to [`plot()`](https://rdrr.io/r/graphics/plot.default.html).

## Value

A `curve_split`: `breakpoints` (the first day of each new part, its
date, and the growth rate per day before and after it), `parts` (first
and last day, dates, days and cases of each part), the `bic` of each K,
and `fitted` (the expected counts of the chosen regression).
[`plot()`](https://rdrr.io/r/graphics/plot.default.html) shows the
counts, the regression and the breakpoints.

## Examples

``` r
data(sars_hongkong_2003)
s <- split_curve(sars_hongkong_2003$cases, sars_hongkong_2003$date)
s
#> Segmented regression: 3 breakpoints (chosen by BIC), 4 parts
#>  day       date growth_before growth_after
#>   23 2003-03-09         0.231        0.080
#>   40 2003-03-26         0.080       -0.060
#>   90 2003-05-15        -0.060       -0.078
#>  part start end       from         to days cases
#>     1     1  22 2003-02-15 2003-03-08   22    58
#>     2    23  39 2003-03-09 2003-03-25   17   539
#>     3    40  89 2003-03-26 2003-05-14   50   844
#>     4    90 107 2003-05-15 2003-06-01   18    26
plot(s)
```
