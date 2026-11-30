# Summary statistics of an epidemic curve

The statistics the ABC methods compare when `distance = "summary"`
(instead of the whole curve): for a run of daily counts, the mean, the
peak and the minimum (all as log(1 + count)), the day of the peak of the
7-day average, the mean of the first and of the last week (log scale),
the days by which 25%, 50% and 75% of the cases of the run have
happened, and the growth rate (slope of log(1 + count) per day) over the
first and the last two weeks.

## Usage

``` r
epidemic_summary(x)
```

## Arguments

- x:

  Daily counts.

## Value

A named numeric vector of 11 statistics.

## Details

The ABC methods divide each statistic by its spread (median absolute
deviation) over simulations from the prior, so that statistics in
different units count alike, and use the root mean square of the scaled
differences as the distance.

## Examples

``` r
epidemic_summary(c(1, 3, 8, 20, 41, 60, 52, 33, 20, 9, 4, 2, 1, 0))
#>       log_mean       log_peak        log_min       peak_day log_first_week 
#>      2.9519297      4.1108739      0.0000000      7.0000000      3.3115852 
#>  log_last_week         day_25         day_50         day_75   growth_start 
#>      2.3848232      5.0000000      6.0000000      8.0000000     -0.1041473 
#>     growth_end 
#>     -0.1041473 
```
