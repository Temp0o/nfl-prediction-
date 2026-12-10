# Phase 2 screening of the declared family (K = 10)

Base B0 = v0 schedule context + Elo difference (no quarterback term). Each group is added alone to B0. Primary metric: per-game log loss, lower is better; differences are candidate - B0 (negative = better). Frame hash 4b8a814d51a060bf; config hash 7ae015e3863c. Cumulative variants logged so far: 86.

Screening pass (tune window 2009-2015): simultaneous 95% max-t interval upper bound < 0 AND >= 70% of seasons improved. Keep (confirm window 2016-2021): negative point estimate AND Holm-adjusted p < 0.05 over the groups that passed screening.

## Tune window: 1866 games, B0 log loss 0.6213

| comparison | tag | diff | ci_ind_low | ci_ind_high | ci_sim_low | ci_sim_high | p_raw | p_holm | p_maxt | season_share | pass | naive_pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1_score_ridge | - | -0.0028 | -0.0050 | -0.0007 | -0.0058 | 0.0002 | 0.0062 | 0.0625 | 0.0427 | 0.8571 | False | True |
| F2_epa_ratings | instrument_lookahead_possible | -0.0008 | -0.0027 | 0.0012 | -0.0035 | 0.0020 | 0.2312 | 1.0000 | 0.8268 | 0.7143 | False | False |
| F3_early_down | instrument_lookahead_possible | -0.0003 | -0.0025 | 0.0019 | -0.0034 | 0.0028 | 0.4009 | 1.0000 | 0.9653 | 0.5714 | False | False |
| F4_explosive_rates | - | 0.0003 | -0.0021 | 0.0029 | -0.0032 | 0.0039 | 0.6163 | 1.0000 | 0.9943 | 0.5714 | False | False |
| F5_sack_rates | - | 0.0012 | -0.0005 | 0.0031 | -0.0013 | 0.0037 | 0.9158 | 1.0000 | 0.9993 | 0.4286 | False | False |
| F6_turnover_penalty_rates | - | 0.0012 | -0.0001 | 0.0027 | -0.0007 | 0.0032 | 0.9605 | 1.0000 | 0.9993 | 0.2857 | False | False |
| F7_cpoe_air_yards | instrument_lookahead_possible | 0.0000 | -0.0020 | 0.0020 | -0.0028 | 0.0029 | 0.5054 | 1.0000 | 0.9895 | 0.4286 | False | False |
| F8_context_additions | - | 0.0016 | -0.0000 | 0.0033 | -0.0008 | 0.0039 | 0.9725 | 1.0000 | 0.9993 | 0.2857 | False | False |
| F9_qb_expected_value | - | -0.0018 | -0.0034 | -0.0003 | -0.0040 | 0.0004 | 0.0097 | 0.0877 | 0.0742 | 0.8571 | False | True |
| F10_qb_uncertainty | - | 0.0007 | -0.0025 | 0.0038 | -0.0038 | 0.0051 | 0.6638 | 1.0000 | 0.9943 | 0.2857 | False | False |

Simultaneous critical value 2.770 (a naive per-experiment interval uses about 1.96). `naive_pass` shows what the individual intervals would have claimed and is never used to decide.

Per-season change in log loss (tune):

|  | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 |
|---|---|---|---|---|---|---|---|
| F1_score_ridge | -0.0014 | -0.0038 | -0.0050 | -0.0029 | -0.0034 | -0.0034 | 0.0001 |
| F2_epa_ratings | -0.0006 | -0.0027 | -0.0005 | -0.0028 | 0.0023 | 0.0008 | -0.0020 |
| F3_early_down | -0.0013 | -0.0012 | -0.0006 | -0.0053 | 0.0045 | 0.0014 | 0.0003 |
| F4_explosive_rates | -0.0021 | 0.0063 | -0.0023 | -0.0033 | -0.0013 | 0.0028 | 0.0022 |
| F5_sack_rates | -0.0010 | -0.0004 | 0.0036 | 0.0002 | 0.0055 | 0.0010 | -0.0002 |
| F6_turnover_penalty_rates | -0.0002 | 0.0012 | 0.0009 | 0.0062 | 0.0006 | -0.0006 | 0.0007 |
| F7_cpoe_air_yards | 0.0013 | 0.0023 | 0.0001 | -0.0021 | -0.0016 | 0.0041 | -0.0037 |
| F8_context_additions | 0.0020 | 0.0015 | 0.0069 | 0.0039 | 0.0009 | -0.0016 | -0.0024 |
| F9_qb_expected_value | -0.0010 | -0.0007 | -0.0041 | -0.0007 | -0.0012 | -0.0051 | 0.0001 |
| F10_qb_uncertainty | 0.0013 | 0.0029 | -0.0016 | -0.0043 | 0.0032 | 0.0009 | 0.0024 |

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
| B0 | 13.9502 | 0.0000 | 0.0000 | 0.0000 |
| F1_score_ridge | 13.9011 | -1.3668 | -2.7523 | -0.0158 |
| F2_epa_ratings | 13.9238 | -0.7340 | -1.8781 | 0.3736 |
| F3_early_down | 13.9360 | -0.3947 | -1.4910 | 0.6999 |
| F4_explosive_rates | 13.9431 | -0.1964 | -1.2098 | 0.8478 |
| F5_sack_rates | 13.9637 | 0.3776 | -0.0931 | 0.8664 |
| F6_turnover_penalty_rates | 13.9650 | 0.4130 | -0.0591 | 0.8916 |
| F7_cpoe_air_yards | 13.9606 | 0.2918 | -0.0624 | 0.6590 |
| F8_context_additions | 13.9863 | 1.0090 | 0.2211 | 1.8080 |
| F9_qb_expected_value | 13.9178 | -0.9029 | -1.5925 | -0.2361 |
| F10_qb_uncertainty | 14.2053 | 7.1834 | 2.1670 | 12.9329 |

Calibration of the win probabilities, tune window (slope 1 / intercept 0 = calibrated):

|  | logloss | ece | slope | intercept |
|---|---|---|---|---|
| B0 | 0.6213 | 0.0184 | 1.0595 | -0.0340 |
| F1_score_ridge | 0.6184 | 0.0120 | 1.0760 | -0.0424 |
| F2_epa_ratings | 0.6205 | 0.0134 | 1.0759 | -0.0389 |
| F3_early_down | 0.6209 | 0.0095 | 1.0652 | -0.0382 |
| F4_explosive_rates | 0.6216 | 0.0137 | 1.0388 | -0.0368 |
| F5_sack_rates | 0.6225 | 0.0193 | 1.0712 | -0.0375 |
| F6_turnover_penalty_rates | 0.6225 | 0.0175 | 1.0424 | -0.0225 |
| F7_cpoe_air_yards | 0.6213 | 0.0132 | 1.0573 | 0.0223 |
| F8_context_additions | 0.6228 | 0.0185 | 1.0387 | -0.0182 |
| F9_qb_expected_value | 0.6194 | 0.0152 | 1.0604 | -0.0214 |
| F10_qb_uncertainty | 0.6219 | 0.0160 | 1.0112 | -0.0078 |

### Reference benchmarks, tune window (v0 uses the ACTUAL starter and is therefore an oracle ceiling)

|  | n | logloss | minus_B0 | ci_low | ci_high | accuracy |
|---|---|---|---|---|---|---|
| base_rate | 1866.0000 | 0.6835 | 0.0622 | 0.0481 | 0.0761 | 0.5697 |
| v0_elo (flags use ACTUAL starter) | 1866.0000 | 0.6211 | -0.0001 | -0.0034 | 0.0032 | 0.6635 |
| v0_elo+qb (ACTUAL starter: oracle ceiling) | 1866.0000 | 0.6179 | -0.0033 | -0.0080 | 0.0014 | 0.6624 |
| v0-honest elo+qb (carry-forward starter) | 1866.0000 | 0.6194 | -0.0018 | -0.0051 | 0.0013 | 0.6592 |
| B0 (point-in-time) | 1866.0000 | 0.6213 | 0.0000 | 0.0000 | 0.0000 | 0.6586 |

### Early cutoff (Tuesday 09:00 ET) minus final cutoff (kickoff - 90 min), same games, tune window

|  | logloss_final | logloss_early | early_minus_final | ci_low | ci_high |
|---|---|---|---|---|---|
| B0 | 0.6213 | 0.6230 | 0.0017 | 0.0007 | 0.0026 |
| F1_score_ridge | 0.6184 | 0.6205 | 0.0020 | 0.0010 | 0.0030 |
| F2_epa_ratings | 0.6205 | 0.6222 | 0.0017 | 0.0008 | 0.0026 |
| F3_early_down | 0.6209 | 0.6227 | 0.0017 | 0.0008 | 0.0026 |
| F4_explosive_rates | 0.6216 | 0.6232 | 0.0016 | 0.0006 | 0.0025 |
| F5_sack_rates | 0.6225 | 0.6242 | 0.0017 | 0.0006 | 0.0026 |
| F6_turnover_penalty_rates | 0.6225 | 0.6242 | 0.0017 | 0.0007 | 0.0026 |
| F7_cpoe_air_yards | 0.6213 | 0.6224 | 0.0011 | -0.0001 | 0.0023 |
| F8_context_additions | 0.6228 | 0.6246 | 0.0017 | 0.0007 | 0.0027 |
| F9_qb_expected_value | 0.6194 | 0.6215 | 0.0021 | 0.0009 | 0.0033 |
| F10_qb_uncertainty | 0.6219 | 0.6234 | 0.0015 | -0.0016 | 0.0046 |

### Score-availability sensitivity at the early cutoff (only the score tier moves; stats tier keeps the Phase 1 rule)

| score_rule | model | logloss | minus_phase1_rule | ci_low | ci_high |
|---|---|---|---|---|---|
| phase1 | B0 | 0.6230 | 0.0000 | 0.0000 | 0.0000 |
| phase1 | F1_score_ridge | 0.6205 | 0.0000 | 0.0000 | 0.0000 |
| game_end_plus_0h | B0 | 0.6216 | -0.0014 | -0.0023 | -0.0004 |
| game_end_plus_0h | F1_score_ridge | 0.6189 | -0.0016 | -0.0025 | -0.0006 |
| game_end_plus_6h | B0 | 0.6216 | -0.0014 | -0.0023 | -0.0004 |
| game_end_plus_6h | F1_score_ridge | 0.6189 | -0.0016 | -0.0025 | -0.0006 |
| game_end_plus_12h | B0 | 0.6221 | -0.0009 | -0.0017 | -0.0000 |
| game_end_plus_12h | F1_score_ridge | 0.6195 | -0.0010 | -0.0018 | -0.0002 |

### Era persistence of instrument-tagged groups next to the score-based group (per-season log-loss change vs B0)

|  | window | group | tagged | season | logloss_change | f1_change |
|---|---|---|---|---|---|---|
| 0 | tune | F1_score_ridge | False | 2009 | -0.0014 | -0.0014 |
| 1 | tune | F1_score_ridge | False | 2010 | -0.0038 | -0.0038 |
| 2 | tune | F1_score_ridge | False | 2011 | -0.0050 | -0.0050 |
| 3 | tune | F1_score_ridge | False | 2012 | -0.0029 | -0.0029 |
| 4 | tune | F1_score_ridge | False | 2013 | -0.0034 | -0.0034 |
| 5 | tune | F1_score_ridge | False | 2014 | -0.0034 | -0.0034 |
| 6 | tune | F1_score_ridge | False | 2015 | 0.0001 | 0.0001 |
| 7 | tune | F2_epa_ratings | True | 2009 | -0.0006 | -0.0014 |
| 8 | tune | F2_epa_ratings | True | 2010 | -0.0027 | -0.0038 |
| 9 | tune | F2_epa_ratings | True | 2011 | -0.0005 | -0.0050 |
| 10 | tune | F2_epa_ratings | True | 2012 | -0.0028 | -0.0029 |
| 11 | tune | F2_epa_ratings | True | 2013 | 0.0023 | -0.0034 |
| 12 | tune | F2_epa_ratings | True | 2014 | 0.0008 | -0.0034 |
| 13 | tune | F2_epa_ratings | True | 2015 | -0.0020 | 0.0001 |
| 14 | tune | F3_early_down | True | 2009 | -0.0013 | -0.0014 |
| 15 | tune | F3_early_down | True | 2010 | -0.0012 | -0.0038 |
| 16 | tune | F3_early_down | True | 2011 | -0.0006 | -0.0050 |
| 17 | tune | F3_early_down | True | 2012 | -0.0053 | -0.0029 |
| 18 | tune | F3_early_down | True | 2013 | 0.0045 | -0.0034 |
| 19 | tune | F3_early_down | True | 2014 | 0.0014 | -0.0034 |
| 20 | tune | F3_early_down | True | 2015 | 0.0003 | 0.0001 |
| 21 | tune | F7_cpoe_air_yards | True | 2009 | 0.0013 | -0.0014 |
| 22 | tune | F7_cpoe_air_yards | True | 2010 | 0.0023 | -0.0038 |
| 23 | tune | F7_cpoe_air_yards | True | 2011 | 0.0001 | -0.0050 |
| 24 | tune | F7_cpoe_air_yards | True | 2012 | -0.0021 | -0.0029 |
| 25 | tune | F7_cpoe_air_yards | True | 2013 | -0.0016 | -0.0034 |
| 26 | tune | F7_cpoe_air_yards | True | 2014 | 0.0041 | -0.0034 |
| 27 | tune | F7_cpoe_air_yards | True | 2015 | -0.0037 | 0.0001 |

