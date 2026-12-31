# Round 6: rules written before the run (2026-12-31)

Committed before any figure below was computed on real results. The runners were only rehearsed: the football one with results shuffled within each season, the market one with invented lines and invented results.

**Authority.** The owner's mission of 2026-12-31 asks for several model families in three separate tracks. Under `docs/research/SEASON_POLICY_2026-12-31.md`, 2009-2021 are development seasons from now on: all have been looked at before. Nothing here is a clean test; that is left to 2022-2023 (once, frozen models) and to 2027.

**Sample.** Walk-forward: every season is forecast by models fitted on earlier seasons only. Inputs as known at the final cutoff. Ties left out, as always.

## Part 1. Football only (Track A). Registered as `R6_football_2009_2021`

Reference: **N1h**, the live model without its depth-chart step. About 3,480 games, 13 seasons.

**Primary: `qb_value_2`.** Same model, better quarterback value: scrambles count, each game is judged against what that defence usually allows, half-life one year, prior 150 dropbacks. These settings were chosen among 96 on 1999-2008 (training seasons), by how well the value before a start predicts the offence's efficiency in it (share explained 8.6% against 7.8%); no game result was read (`experiments/phase3/round6/qb_screen.py`). The grid was widened once because the first best sat on its edge; the choice did not change. The new terms correlate 0.97 and 0.95 with the old, so a large effect is not possible.

**Secondary (16, fixed settings, nothing tuned in the round):**

| id | what |
|---|---|
| success_rate | plus pass and run success-rate ratings |
| close_game_epa | plus efficiency ratings from plays while the game was close |
| snap_injuries | plus playing time lost to players ruled Out or Doubtful (snap counts from 2013) |
| last_10_seasons | trained on the last ten seasons only |
| xgb_added, lgb_added, cat_added | XGBoost, LightGBM, CatBoost on top of N1h's own forecast |
| xgb_alone, lgb_alone, cat_alone | the same three from nothing |
| neural_net | one hidden layer of 8, strong weight decay, 10 fits averaged |
| bayes_logit | Bayesian logistic regression: forecasts widened by the uncertainty of the coefficients |
| platt, isotonic | N1h recalibrated on its own earlier forecasts |
| average | mean of N1h, its margin version, the three `added` and the neural net |
| stack | regression on the forecasts of N1h, its margin version, lgb_alone and the neural net, from 2011 |

Dropped before the run: separate offence and defence ratings from points. The rehearsal showed that they give the same forecasts as the margin rating, which follows from the algebra (points for minus points against is the margin).

**Rules.**
1. Measure: log loss, paired with N1h on the same games, resampling whole weeks. Accuracy, Brier score and calibration are shown beside it and decide nothing.
2. The primary is adopted if its one-sided 95% upper bound is below 0 **and** it is better in at least 9 of 13 seasons.
3. A secondary is adopted if its upper bound, corrected for all 16 at once, is below 0 **and** it is better in at least 9 of 13 seasons.
4. If two or more are adopted, one combination of them is run; it replaces the single best only if its log loss is lower. It counts as one more variant.
5. Otherwise the live football model stays as it is. A lower average that misses the rule is reported as "not shown", not as an improvement.
6. The report also shows what would have happened by picking, each season, whatever had done best so far.

## Part 2. Market-informed (Track B) and ensembles (Track C). Registered as `R6_market_2009_2021`

Reference: **`market`**, the two moneylines with the bookmaker's margin removed proportionally; where a moneyline is missing, the spread through a normal curve with the published 13.86 points. All variants are compared on 2011-2021, because the fitted ones need earlier seasons.

- Track B: spread_only; recalibrated; power_margin (margin removed by a common exponent); lines_average.
- Track C: blend_10 and blend_25 (fixed 10% and 25% football model); fitted_blend; football_correction (one fitted weight between 0 and 1). The football model is N1h, whatever Part 1 finds, so Part 2 does not depend on it.

**Rules.** A variant is adopted if its upper bound, corrected for all 8, is below 0 and it is better in at least 8 of 11 seasons. Otherwise Track B is the plain `market`. If no Track C variant is adopted, **no ensemble is published as a product**: a blend that does not beat the betting line would only look like progress.

**Limits known in advance.** The lines are the last listed ones, near kickoff, from an unnamed bookmaker whose margin changed over the years. Forecasts published earlier in the week use earlier, weaker lines. The time-stamped line history that could measure this is outside what this session may read, so the cost of an early line is **not measured**; the forward record will show it, because every saved forecast now keeps the lines it saw and when they were fetched.

## Count

17 + 8 = 25 variants, added to the 160 already recorded on 2009-2015. Every result is published, including failures.
