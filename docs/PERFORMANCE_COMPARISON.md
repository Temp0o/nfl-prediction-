# Performance before and after: legacy model, frozen B0, latest candidates, Vegas

Written 2026-12-15 by the lead.
- Numbers come from `experiments/phase3/benchmarks/model_comparison_tune.json` (run `d36eb63ad5c3`; script beside it), `experiments/phase2/screening.md` and `tests/golden/baseline_v0.json`.
- **All of these are development or historical numbers.** None is an out-of-sample result on unseen games, and none is evidence for the 65% target (`docs/EVALUATION_65_DESIGN.md`).

## 00. Update of 2026-12-31: tests on 2016-2023

The first results of this model on seasons that never tuned it (one part of it, the margin rating, had been checked against Elo on 2016-2021 before). N1h is QB2 without its depth-chart starter. Sources: `research/RESULTS_N1_2016_2021_2026-12-31.md`, `research/FINAL_TEST_2022_2023_2026-12-31.md`.

| 2016-2023, same 2,181 games | winners | log loss | N1h minus it, winners | N1h minus it, log loss |
|---|---|---|---|---|
| betting line | 66.1% | 0.6114 | -1.5 (-3.0, 0.0) | +0.0191 (+0.0121, +0.0263) |
| **N1h, football only** | **64.6%** | **0.6305** | | |
| original Elo (knew the actual starters) | 64.0% | 0.6342 | +0.6 (-0.7, +2.0) | -0.0038 (-0.0089, +0.0014) |
| B0 | 62.4% | 0.6382 | **+2.2 (+1.0, +3.3)** | **-0.0078 (-0.0124, -0.0032)** |

In 2022-2023 alone (567 games): N1h 63.5%, B0 61.6%, original Elo 62.6%, betting line 66.8%.

## 0. Update of 2026-12-30: QB2 (N1) against the original and the baseline

Same 1,866 games as section 1. **N1** is QB2 without its depth-chart starter, which cannot be tested on 2009-2015. Files: `experiments/qb2/track_record.json`, `experiments/phase3/round4/round5.json`.

| model, 2009-2015 | accuracy (exact 95% CI) | log loss | Brier | log loss vs B0 | accuracy vs B0 |
|---|---|---|---|---|---|
| Original Elo model (its flags used the actual starter) | 66.4% | 0.6211 | n/a | -0.0001 | +0.5 pts |
| B0, frozen baseline | 65.9% (63.7-68.0) | 0.6213 | 0.2164 | 0 | 0 |
| **N1 / QB2** | **66.1% (63.9-68.3)** | **0.6153** | **0.2138** | **-0.0060 (-0.0095 to -0.0025)** | +0.3 pts (-0.7 to +1.3) |
| Market favorite | 66.7% (64.5-68.8) | 0.6074 (1,852 games) | 0.2101 | | |
| Always home | 57.0% | | | | |

| season | N1 | B0 | market |
|---|---|---|---|
| 2009 | 68.2 | 70.0 | 68.9 |
| 2010 | 63.3 | 61.4 | 65.9 |
| 2011 | 67.4 | 64.4 | 66.3 |
| 2012 | 62.4 | 63.2 | 64.7 |
| 2013 | 67.7 | 66.5 | 70.7 |
| 2014 | 68.8 | 68.8 | 67.3 |
| 2015 | 65.2 | 66.7 | 62.9 |
| 2024 (QB2, contaminated) | 69.8 | 66.7 | 70.8 |
| 2025 (QB2, contaminated) | 64.1 | 64.4 | 66.1 |

- **What is supported:** better probabilities than B0 on 2009-2015. The interval does not correct for the 160 variants tried on these seasons, so the true gain is probably smaller. 2024-2025 shows a
  gain of the same size and direction, -0.0056 (-0.0169 to +0.0054), which is not conclusive by itself.
- **What is not:** a higher share of winners, any edge over the market, or 65% on unseen games.

## 1. One comparable sample: tune 2009-2015, 1,866 non-tie games, every model walk-forward

Accuracy is straight-up winner accuracy. Log loss and Brier are for the home-win probability; lower is better. "vs B0" columns are paired differences on the same games, with a 95% cluster bootstrap over (season, week).

| model | accuracy (exact 95% CI) | log loss | Brier | accuracy vs B0 | log loss vs B0 |
|---|---|---|---|---|---|
| Always home (probability = the training seasons' home-win rate, walk-forward) | 57.0% | 0.6835 | n/a | -8.9 pts | +0.0622 |
| Legacy v0 Elo (original model's Elo spec; its flags used the ACTUAL starter) | 66.4% | 0.6211 | n/a | +0.5 pts (no paired CI) | -0.0001 (-0.0034 to +0.0032) |
| Legacy v0 Elo+QB (ACTUAL starter: an oracle no pregame model can have) | 66.2% | 0.6179 | n/a | +0.4 pts | -0.0033 (-0.0080 to +0.0014) |
| Legacy v0-honest Elo+QB (carry-forward starter) | 65.9% | 0.6194 | n/a | +0.1 pts | -0.0018 (-0.0051 to +0.0013) |
| **B0 classifier (frozen baseline)** | **65.9% (63.7-68.0)** | **0.6213** | 0.2164 | 0 | 0 |
| Phase 3 joint model, margin head (pick = sign of the margin mean) | 66.0% (63.8-68.2) | 0.6216 (approximate) | 0.2165 | +0.2 pts (-0.3 to +0.6) | +0.0003 (-0.0009 to +0.0015) |
| B0+F9 QB expected value (Phase 2 candidate, not kept) | 66.0% (63.8-68.2) | 0.6194 | 0.2155 | +0.2 pts (-0.6 to +0.9) | -0.0018 (-0.0034 to -0.0002) |
| **B0+F1 score-margin ridge (the frozen shadow candidate)** | 65.6% (63.4-67.8) | **0.6184** | 0.2151 | -0.3 pts (-1.1 to +0.5) | **-0.0028 (-0.0050 to -0.0007)** |
| R1 C1: B0+F1+F9 joint fit (pre-registered 2026-12-15; did NOT meet its rule) | 66.0% | 0.6172 | 0.2146 | +0.2 pts | -0.0040 (-0.0068 to -0.0013) |
| R2 C: B0+F1+non-QB injury burden (pre-registered 2026-12-15; did NOT meet its rule) | 65.9% | 0.6173 | 0.2147 | +0.1 pts | -0.0039 (-0.0082 to +0.0005) |
| **Market favourite (Vegas; benchmark only, closing line probably)** | **66.7%** | **0.6074** (1,852 games with a moneyline; B0 0.6209 on the same games) | 0.2101 | +0.8 pts (B0 minus market -0.8, CI -2.5 to +0.9; McNemar p 0.40) | about -0.0136 (same 1,852 games) |

Notes:
- Two B0 accuracy figures appear in the project's documents for the same 1,866 games: 65.9% (1,229 right) is the B0 **classifier** (logistic regression, the frozen baseline); 66.0% (1,232 right) is the Phase 3 joint model's **margin head** pick (sign of the margin mean, built on B0's features). Both are exact. This table's B0 row is the classifier.
- An independent QA pass (round 3, agent A6) recomputed 224 of 234 numeric claims in this document, the README, the progress log, the R1 and R2 results and the G3 headline from the saved per-game files and matched them to the printed precision. It corrected two printed values here (the margin head's upper interval end, +0.7 to +0.6; the market difference, -0.0135 to -0.0136). The always-home log loss (0.6835) and every market and legacy figure exist only as saved summaries (JSON or the Phase 2 screening table), with no per-game file.
- The legacy rows are Phase 2's walk-forward re-implementation of the original model's Elo specifications on the same games (`experiments/phase2/screening.md`, "Reference benchmarks"). Their per-game files were not kept, so they have no paired accuracy interval.
- The margin head's log loss is approximate: its probability comes from a normal approximation.
- F1 and F9 are only individually significant in log loss. With the ten Phase 2 comparisons accounted for, neither passed the pre-declared screen (simultaneous upper bounds +0.0002 and +0.0004).

Accuracy by season (tune):

| season | B0 | F1 candidate | margin head | market |
|---|---|---|---|---|
| 2009 | 70.0 | 68.9 | 70.0 | 68.9 |
| 2010 | 61.4 | 61.4 | 62.5 | 65.9 |
| 2011 | 64.4 | 65.9 | 64.8 | 66.3 |
| 2012 | 63.2 | 62.4 | 63.5 | 64.7 |
| 2013 | 66.5 | 66.9 | 66.5 | 70.7 |
| 2014 | 68.8 | 67.3 | 68.0 | 67.3 |
| 2015 | 66.7 | 66.3 | 66.7 | 62.9 |

Season-to-season swings (61-70%) are about ten times larger than any difference between models.

## 2. The original legacy model as it was first reported (different samples, not comparable)

From the original `src/backtest.py`, captured before any change (`tests/golden/baseline_v0.json`; `baseline verify` reproduces all 28 configurations bit for bit):

| window | model | games | accuracy | log loss |
|---|---|---|---|---|
| legacy dev 2010-2019 | "all" logistic (includes the betting spread) | 2,662 | 65.2% | 0.6169 |
| legacy dev 2010-2019 | Elo only, logistic | 2,662 | 65.2% | 0.6262 |
| legacy holdout 2020-2026 | "all" logistic (includes the betting spread) | 1,880 | 66.8% | 0.6128 |
| legacy holdout 2020-2026 | Elo+QB logistic (ACTUAL starters) | 1,880 | 64.8% | 0.6283 |
| legacy holdout 2020-2026 | Elo only, logistic | 1,880 | 64.3% | 0.6325 |
| legacy holdout 2020-2026 | Vegas spread favourite (rule) | 1,880 | 66.7% | n/a |

These numbers cannot be compared with section 1, for four reasons:
- The legacy headline model used the betting spread as an input, so it was not an independent model.
- Its QB features used the actual starter, which is not known before the game.
- Its "holdout" was chosen after development and overlaps windows that are now protected (2022-2023 validation, 2024-2025 contaminated).
- It covers different seasons.

The legacy Elo-only model, the honest comparison point, was 64.3% on 2020-2026, while the market favourite was 66.7% on the same games.

## 3. How much has the model improved since the beginning?

**In accuracy and log loss on comparable games: essentially not at all, and that is the honest finding.**
- B0 (65.9%, 0.6213) and the legacy Elo model (66.4%, 0.6211) cannot be told apart on the same 1,866 games.
- The work since then made the number trustworthy, not larger. What changed:
  - the legacy model's leaks were removed: B0 uses no actual starter and no market input;
  - every input has a point-in-time availability rule;
  - every evaluation is walk-forward and pre-declared, with multiplicity control and protected windows;
  - the model now publishes a calibrated margin and total distribution, not only a win probability (Phase 3).

| claim | status |
|---|---|
| B0 is not distinguishable from the legacy Elo model on the same games, and has none of its leaks | **Verified** (paired log loss -0.0001, CI -0.0034 to +0.0032; accuracy 65.9% vs 66.4%, no paired interval kept) |
| B0 beats always-home | **Verified** (+8.9 pts, CI +6.5 to +11.4) |
| B0's straight-up accuracy is not distinguishable from the market's | **Verified on development data** (-0.8 pts, CI -2.5 to +0.9; McNemar p 0.40). The interval also allows B0 to be up to 2.5 points worse. |
| The market's probabilities are better than B0's (log loss 0.6074 vs 0.6209) | **Verified on development data** |
| F1 score-margin ridge improves log loss by about 0.003 | **Experimental**: individually significant on tune, not after the 10-comparison correction; frozen as the shadow model and judged only on post-freeze games |
| F9 QB expected value improves log loss by about 0.002 | **Experimental**, same status; not carried forward |
| F1 and F9 together (R1 C1) improve log loss by 0.004 over B0 | **Experimental, failed its pre-registered rule** against the frozen F1: -0.0012 (-0.0024 to +0.0000), Holm p 0.056, 6 of 7 seasons (`docs/research/PREREG_R1_COMBINED_2026-12-15.md`) |
| Non-QB injury reports add to F1 (R2) | **Noise, failed its pre-registered rule**: -0.0011 (-0.0049 to +0.0026) against the frozen F1, one-sided p 0.29; 4 of 5 informative seasons. Even the small point gain could not be credited to injury information alone, because the missing-data indicators were fitted alongside it (`docs/research/PREREG_R2_INJURY_BURDEN_2026-12-15.md`) |
| Any model above beats B0 in accuracy | **Noise**: every accuracy difference is within ±1 point, and every interval contains 0 |
| Any model reaches 65% on unseen games | **Not established**: no unseen sample has been scored |

## 4. Why accuracy is hard to move

- The whole log-loss gap to the market (0.0135) is worth about 1.4 accuracy points (statistical advisor, `docs/EVALUATION_65_DESIGN.md` section 4).
- Detecting a 1-point accuracy gain needs about 3,000 to 9,000 games.
- The information the market has and B0 lacks is mainly timely quarterback and injury news. Historically that exists only as the injury reports' own timestamps (2010-2024); from 2025 it is our own capture (design decision 10).
- Additional free public data sources were assessed on 2026-12-15 (`docs/research/DATA_SOURCES_ASSESSMENT_2026-12-15.md`). None offers new information with trustworthy historical timestamps for the tune seasons, so none is likely to move accuracy.
