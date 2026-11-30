# Coverage and interval score of a band

`coverage()`: the share of days on which the value is inside the band
(%). `interval_score()`: the mean over days of the band width plus
`2 / alpha` times how far the value falls outside the band (Gneiting and
Raftery, 2007): \$\$IS = \frac{1}{T}\sum_t (u_t - l_t) +
\frac{2}{\alpha}(l_t - y_t)1(y_t \< l_t) + \frac{2}{\alpha}(y_t -
u_t)1(y_t \> u_t).\$\$ With a 95% band (`alpha = 0.05`) a miss costs 40
times its distance. Lower is better; a band cannot score well just by
being wide.

## Usage

``` r
interval_score(y, lower, upper, alpha = 0.05)

coverage(y, lower, upper)
```

## Arguments

- y:

  Values (observed or true counts).

- lower, upper:

  The band.

- alpha:

  1 minus the level of the band.

## Value

A number.
