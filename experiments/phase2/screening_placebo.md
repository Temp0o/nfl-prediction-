# Phase 2 screening of the declared family (K = 10) - PLACEBO RUN, outcomes shuffled within season

Base B0 = v0 schedule context + Elo difference (no quarterback term). Each group is added alone to B0. Primary metric: per-game log loss, lower is better; differences are candidate - B0 (negative = better). Frame hash a3491247bf20102e; config hash 7ae015e3863c. Cumulative variants logged so far: None.

Screening pass (tune window 2009-2015): simultaneous 95% max-t interval upper bound < 0 AND >= 70% of seasons improved. Keep (confirm window 2016-2021): negative point estimate AND Holm-adjusted p < 0.05 over the groups that passed screening.

## Tune window: 1866 games, B0 log loss 0.6840

| comparison | tag | diff | ci_ind_low | ci_ind_high | ci_sim_low | ci_sim_high | p_raw | p_holm | p_maxt | season_share | pass | naive_pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1_score_ridge | - | 0.0001 | -0.0001 | 0.0002 | -0.0001 | 0.0003 | 0.8200 | 1.0000 | 0.9905 | 0.4286 | False | False |
| F2_epa_ratings | instrument_lookahead_possible | -0.0003 | -0.0016 | 0.0010 | -0.0021 | 0.0015 | 0.3357 | 1.0000 | 0.9508 | 0.4286 | False | False |
| F3_early_down | instrument_lookahead_possible | -0.0003 | -0.0014 | 0.0006 | -0.0017 | 0.0011 | 0.2489 | 1.0000 | 0.8865 | 0.8571 | False | False |
| F4_explosive_rates | - | -0.0005 | -0.0015 | 0.0006 | -0.0020 | 0.0010 | 0.2034 | 1.0000 | 0.8398 | 0.7143 | False | False |
| F5_sack_rates | - | 0.0003 | -0.0006 | 0.0012 | -0.0010 | 0.0016 | 0.7516 | 1.0000 | 0.9905 | 0.4286 | False | False |
| F6_turnover_penalty_rates | - | 0.0000 | -0.0006 | 0.0006 | -0.0008 | 0.0009 | 0.5291 | 1.0000 | 0.9513 | 0.5714 | False | False |
| F7_cpoe_air_yards | instrument_lookahead_possible | -0.0001 | -0.0015 | 0.0012 | -0.0020 | 0.0018 | 0.4339 | 1.0000 | 0.9508 | 0.4286 | False | False |
| F8_context_additions | - | -0.0002 | -0.0022 | 0.0018 | -0.0031 | 0.0027 | 0.4251 | 1.0000 | 0.9508 | 0.4286 | False | False |
| F9_qb_expected_value | - | -0.0002 | -0.0013 | 0.0009 | -0.0017 | 0.0013 | 0.3492 | 1.0000 | 0.9508 | 0.4286 | False | False |
| F10_qb_uncertainty | - | 0.0038 | -0.0006 | 0.0084 | -0.0027 | 0.0103 | 0.9480 | 1.0000 | 0.9905 | 0.4286 | False | False |

Simultaneous critical value 2.774 (a naive per-experiment interval uses about 1.96). `naive_pass` shows what the individual intervals would have claimed and is never used to decide.

Per-season change in log loss (tune):

|  | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 |
|---|---|---|---|---|---|---|---|
| F1_score_ridge | 0.0001 | -0.0000 | 0.0001 | -0.0002 | 0.0007 | 0.0000 | -0.0001 |
| F2_epa_ratings | 0.0022 | -0.0029 | 0.0009 | -0.0035 | -0.0006 | 0.0016 | 0.0002 |
| F3_early_down | 0.0020 | -0.0019 | -0.0001 | -0.0017 | -0.0003 | -0.0000 | -0.0004 |
| F4_explosive_rates | 0.0036 | -0.0009 | -0.0009 | -0.0022 | -0.0005 | -0.0023 | 0.0000 |
| F5_sack_rates | -0.0011 | 0.0004 | 0.0001 | 0.0041 | 0.0001 | -0.0004 | -0.0009 |
| F6_turnover_penalty_rates | 0.0013 | -0.0007 | -0.0001 | -0.0006 | 0.0003 | 0.0010 | -0.0011 |
| F7_cpoe_air_yards | 0.0022 | -0.0007 | 0.0004 | -0.0015 | 0.0002 | 0.0008 | -0.0022 |
| F8_context_additions | -0.0016 | 0.0015 | 0.0013 | -0.0017 | 0.0008 | -0.0053 | 0.0034 |
| F9_qb_expected_value | 0.0006 | -0.0005 | 0.0002 | 0.0005 | -0.0011 | -0.0013 | 0.0001 |
| F10_qb_uncertainty | -0.0049 | 0.0197 | -0.0074 | 0.0098 | 0.0078 | -0.0016 | 0.0032 |

Groups that passed screening: none.

## Decision: kept = none

| group | decision | note |
|---|---|---|
| F1_score_ridge | not demonstrated |  |
| F2_epa_ratings | not demonstrated |  |
| F3_early_down | not demonstrated |  |
| F4_explosive_rates | not demonstrated |  |
| F5_sack_rates | not demonstrated |  |
| F6_turnover_penalty_rates | not demonstrated |  |
| F7_cpoe_air_yards | not demonstrated |  |
| F8_context_additions | not demonstrated |  |
| F9_qb_expected_value | not demonstrated |  |
| F10_qb_uncertainty | not demonstrated |  |

## Missing values among the evaluated tune games (imputed with an indicator, never zero-filled)

|  | n | share_any_missing |
|---|---|---|
| F1_score_ridge | 1866.0000 | 0.0000 |
| F2_epa_ratings | 1866.0000 | 0.0000 |
| F3_early_down | 1866.0000 | 0.0000 |
| F4_explosive_rates | 1866.0000 | 0.0000 |
| F5_sack_rates | 1866.0000 | 0.0000 |
| F6_turnover_penalty_rates | 1866.0000 | 0.0000 |
| F7_cpoe_air_yards | 1866.0000 | 0.0000 |
| F8_context_additions | 1866.0000 | 0.0000 |
| F9_qb_expected_value | 1866.0000 | 0.0000 |
| F10_qb_uncertainty | 1866.0000 | 0.0000 |

## Secondary (never used to decide)

Margin RMSE and change in squared error vs B0, tune window (unadjusted intervals):

| model | rmse | sq_err_diff | ci_low | ci_high |
|---|---|---|---|---|
| B0 | 15.1611 | 0.0000 | 0.0000 | 0.0000 |
| F1_score_ridge | 15.1623 | 0.0342 | -0.0044 | 0.0773 |
| F2_epa_ratings | 15.1649 | 0.1133 | -0.2976 | 0.5268 |
| F3_early_down | 15.1609 | -0.0062 | -0.5242 | 0.5016 |
| F4_explosive_rates | 15.1656 | 0.1350 | -0.3300 | 0.6212 |
| F5_sack_rates | 15.1590 | -0.0644 | -0.5388 | 0.4342 |
| F6_turnover_penalty_rates | 15.1669 | 0.1737 | -0.1398 | 0.4921 |
| F7_cpoe_air_yards | 15.1706 | 0.2868 | -0.0394 | 0.6149 |
| F8_context_additions | 15.1730 | 0.3583 | -1.1203 | 2.0137 |
| F9_qb_expected_value | 15.1608 | -0.0112 | -0.2429 | 0.2039 |
| F10_qb_uncertainty | 15.2913 | 3.9622 | 1.5123 | 6.6826 |

Calibration of the win probabilities, tune window (slope 1 / intercept 0 = calibrated):

|  | logloss | ece | slope | intercept |
|---|---|---|---|---|
| B0 | 0.6840 | 0.0084 | 0.2108 | 0.2183 |
| F1_score_ridge | 0.6840 | 0.0090 | 0.1769 | 0.2283 |
| F2_epa_ratings | 0.6837 | 0.0078 | 0.4188 | 0.1543 |
| F3_early_down | 0.6836 | 0.0084 | 0.4156 | 0.1590 |
| F4_explosive_rates | 0.6835 | 0.0045 | 0.4692 | 0.1437 |
| F5_sack_rates | 0.6843 | 0.0087 | 0.0925 | 0.2531 |
| F6_turnover_penalty_rates | 0.6840 | 0.0071 | 0.2181 | 0.2174 |
| F7_cpoe_air_yards | 0.6839 | 0.0102 | 0.3402 | 0.1929 |
| F8_context_additions | 0.6837 | 0.0114 | 0.4207 | 0.1560 |
| F9_qb_expected_value | 0.6838 | 0.0089 | 0.3546 | 0.1774 |
| F10_qb_uncertainty | 0.6878 | 0.0199 | 0.0996 | 0.2532 |

### Reference benchmarks, tune window (v0 uses the ACTUAL starter and is therefore an oracle ceiling)

|  | n | logloss | minus_B0 | ci_low | ci_high | accuracy |
|---|---|---|---|---|---|---|
| base_rate | 1866.0000 | 0.6835 | -0.0005 | -0.0025 | 0.0016 | 0.5697 |
| v0_elo (flags use ACTUAL starter) | 1866.0000 | 0.6842 | 0.0003 | -0.0007 | 0.0013 | 0.5675 |
| v0_elo+qb (ACTUAL starter: oracle ceiling) | 1866.0000 | 0.6826 | -0.0014 | -0.0033 | 0.0005 | 0.5691 |
| v0-honest elo+qb (carry-forward starter) | 1866.0000 | 0.6834 | -0.0006 | -0.0031 | 0.0018 | 0.5675 |
| B0 (point-in-time) | 1866.0000 | 0.6840 | 0.0000 | 0.0000 | 0.0000 | 0.5659 |

### Early cutoff (Tuesday 09:00 ET) minus final cutoff (kickoff - 90 min), same games, tune window

|  | logloss_final | logloss_early | early_minus_final | ci_low | ci_high |
|---|---|---|---|---|---|
| B0 | 0.6840 | 0.6842 | 0.0002 | -0.0001 | 0.0005 |
| F1_score_ridge | 0.6840 | 0.6842 | 0.0002 | -0.0002 | 0.0006 |
| F2_epa_ratings | 0.6837 | 0.6838 | 0.0002 | -0.0002 | 0.0007 |
| F3_early_down | 0.6836 | 0.6838 | 0.0002 | -0.0001 | 0.0006 |
| F4_explosive_rates | 0.6835 | 0.6837 | 0.0002 | -0.0001 | 0.0007 |
| F5_sack_rates | 0.6843 | 0.6845 | 0.0002 | -0.0000 | 0.0006 |
| F6_turnover_penalty_rates | 0.6840 | 0.6844 | 0.0004 | -0.0000 | 0.0010 |
| F7_cpoe_air_yards | 0.6839 | 0.6839 | 0.0001 | -0.0003 | 0.0005 |
| F8_context_additions | 0.6837 | 0.6839 | 0.0002 | -0.0001 | 0.0005 |
| F9_qb_expected_value | 0.6838 | 0.6839 | 0.0001 | -0.0003 | 0.0006 |
| F10_qb_uncertainty | 0.6878 | 0.6845 | -0.0033 | -0.0074 | 0.0006 |

### Era persistence of instrument-tagged groups next to the score-based group (per-season log-loss change vs B0)

|  | window | group | tagged | season | logloss_change | f1_change |
|---|---|---|---|---|---|---|
| 0 | tune | F1_score_ridge | False | 2009 | 0.0001 | 0.0001 |
| 1 | tune | F1_score_ridge | False | 2010 | -0.0000 | -0.0000 |
| 2 | tune | F1_score_ridge | False | 2011 | 0.0001 | 0.0001 |
| 3 | tune | F1_score_ridge | False | 2012 | -0.0002 | -0.0002 |
| 4 | tune | F1_score_ridge | False | 2013 | 0.0007 | 0.0007 |
| 5 | tune | F1_score_ridge | False | 2014 | 0.0000 | 0.0000 |
| 6 | tune | F1_score_ridge | False | 2015 | -0.0001 | -0.0001 |
| 7 | tune | F2_epa_ratings | True | 2009 | 0.0022 | 0.0001 |
| 8 | tune | F2_epa_ratings | True | 2010 | -0.0029 | -0.0000 |
| 9 | tune | F2_epa_ratings | True | 2011 | 0.0009 | 0.0001 |
| 10 | tune | F2_epa_ratings | True | 2012 | -0.0035 | -0.0002 |
| 11 | tune | F2_epa_ratings | True | 2013 | -0.0006 | 0.0007 |
| 12 | tune | F2_epa_ratings | True | 2014 | 0.0016 | 0.0000 |
| 13 | tune | F2_epa_ratings | True | 2015 | 0.0002 | -0.0001 |
| 14 | tune | F3_early_down | True | 2009 | 0.0020 | 0.0001 |
| 15 | tune | F3_early_down | True | 2010 | -0.0019 | -0.0000 |
| 16 | tune | F3_early_down | True | 2011 | -0.0001 | 0.0001 |
| 17 | tune | F3_early_down | True | 2012 | -0.0017 | -0.0002 |
| 18 | tune | F3_early_down | True | 2013 | -0.0003 | 0.0007 |
| 19 | tune | F3_early_down | True | 2014 | -0.0000 | 0.0000 |
| 20 | tune | F3_early_down | True | 2015 | -0.0004 | -0.0001 |
| 21 | tune | F7_cpoe_air_yards | True | 2009 | 0.0022 | 0.0001 |
| 22 | tune | F7_cpoe_air_yards | True | 2010 | -0.0007 | -0.0000 |
| 23 | tune | F7_cpoe_air_yards | True | 2011 | 0.0004 | 0.0001 |
| 24 | tune | F7_cpoe_air_yards | True | 2012 | -0.0015 | -0.0002 |
| 25 | tune | F7_cpoe_air_yards | True | 2013 | 0.0002 | 0.0007 |
| 26 | tune | F7_cpoe_air_yards | True | 2014 | 0.0008 | 0.0000 |
| 27 | tune | F7_cpoe_air_yards | True | 2015 | -0.0022 | -0.0001 |

