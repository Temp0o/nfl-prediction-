# Frozen ratings vs Elo at the rating level (confirm window 2016-2021, final cutoff)

Config hash 7ae015e3863c. Objective: walk-forward margin RMSE of `margin ~ edge`; one feature at a time; 1622 games common to all four models. No classifier is involved and nothing was tuned on these seasons.

Frozen specifications (chosen on 2009-2015 only):

- `pass_epa`: half-life 180 d, season carry 1.0, lambda 150  [EPA instrument lookahead possible, see docs/EPA_MEASUREMENT.md]
- `rush_epa`: half-life 730 d, season carry 0.6, lambda 150  [EPA instrument lookahead possible, see docs/EPA_MEASUREMENT.md]
- `score_margin`: half-life 180 d, season carry 1.0, lambda 2

## RMSE by model

| model | RMSE | 95% CI | bias |
|---|---|---|---|
| elo | 13.328 | [12.852, 13.812] | +0.993 |
| pass_epa | 13.357 | [12.853, 13.864] | +0.318 |
| rush_epa | 13.886 | [13.385, 14.373] | +0.334 |
| score_margin | 13.218 | [12.732, 13.707] | +0.080 |

## Paired difference in squared error vs Elo (negative = better than Elo)

Simultaneous intervals cover all three comparisons at once; `naive` intervals are shown for contrast only. The `passes` column applies the tune-window screening rule (simultaneous upper bound < 0 and at least 70% of seasons better) for display. Keep decisions are taken in step 5 on the feature groups, with the confirm-window rule, not on this rating-level table.

| model | mean diff | simultaneous 95% CI | naive 95% CI | Holm p | max-T p | seasons better than Elo | passes |
|---|---|---|---|---|---|---|---|
| pass_epa | +0.76 | [-3.23, +4.76] | [-2.55, +4.05] | 1.000 | 0.825 | 17% | no |
| rush_epa | +15.19 | [+8.31, +22.06] | [+9.40, +20.98] | 1.000 | 1.000 | 0% | no |
| score_margin | -2.91 | [-5.89, +0.07] | [-5.46, -0.41] | 0.039 | 0.029 | 100% | no |

## Era persistence: RMSE by season (tune seasons are in-sample for the hyper-parameters; confirm seasons are not)

`pass-score` and `rush-score` are the RMSE of the EPA rating minus the RMSE of the score-based rating: positive = the score-based rating is better. A pattern of EPA doing better in later seasons than earlier ones would be consistent with the instrument-lookahead concern in docs/EPA_MEASUREMENT.md; a persistent gap in one direction would not.

| season | window | n | Elo | score | pass EPA | rush EPA | pass-score | rush-score |
|---|---|---|---|---|---|---|---|---|
| 2009 | tune | 267 | 14.714 | 14.655 | 14.885 | 15.582 | +0.231 | +0.927 |
| 2010 | tune | 267 | 14.190 | 14.092 | 14.235 | 14.543 | +0.143 | +0.450 |
| 2011 | tune | 267 | 13.969 | 13.801 | 14.113 | 14.466 | +0.312 | +0.665 |
| 2012 | tune | 267 | 14.186 | 14.172 | 14.387 | 15.026 | +0.216 | +0.854 |
| 2013 | tune | 267 | 12.991 | 12.997 | 13.085 | 14.215 | +0.088 | +1.218 |
| 2014 | tune | 267 | 14.513 | 14.519 | 14.805 | 15.286 | +0.286 | +0.767 |
| 2015 | tune | 267 | 13.016 | 13.117 | 13.252 | 13.586 | +0.135 | +0.469 |
| 2016 | confirm | 267 | 11.991 | 11.961 | 12.104 | 12.730 | +0.144 | +0.770 |
| 2017 | confirm | 267 | 13.828 | 13.702 | 13.684 | 14.449 | -0.019 | +0.747 |
| 2018 | confirm | 267 | 13.446 | 13.273 | 13.458 | 13.725 | +0.185 | +0.452 |
| 2019 | confirm | 267 | 13.529 | 13.290 | 13.573 | 13.924 | +0.283 | +0.634 |
| 2020 | confirm | 269 | 12.979 | 12.974 | 13.039 | 13.691 | +0.065 | +0.717 |
| 2021 | confirm | 285 | 14.045 | 13.966 | 14.137 | 14.660 | +0.171 | +0.694 |

Mean tune pass-score gap +0.202, rush-score gap +0.764.

Mean confirm pass-score gap +0.138, rush-score gap +0.669.
