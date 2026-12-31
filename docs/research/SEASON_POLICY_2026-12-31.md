# Which seasons may be used for what (2026-12-31)

Written and committed **before** any model was scored on 2016-2023 under this policy.

**Authority.** The owner's mission of 2026-12-31 says: "Investigate all available seasons, including the missing 2016-2023 period. Before using seasons previously reserved for evaluation, document their earlier exposure during development. Do not describe previously examined seasons as perfectly untouched. Where possible, reserve a genuinely unseen future evaluation period." This settles owner decision H1 (open 2016-2021) and D1 (use 2022-2023). It replaces the older wording "never score 2016-2023". All other safeguards stay.

## Why testing stopped at 2015

It was a choice, not missing data. Every season from 1999 to 2026 has been in the data since the first download. The project used 2009-2015 to choose models and kept later seasons closed, so that an honest test would still be possible.

## Use of each period

| seasons | use | rule |
|---|---|---|
| 1999-2008 | training only | never scored |
| 2009-2015 | development | used up: 160 recorded variants |
| **2016-2021** | **step 1:** one registered test of the frozen model N1 against B0, the original Elo model and the betting favorite. **Step 2:** from then on, development seasons, together with 2009-2015 | step 1 once. In step 2 every registered round is a declared comparison in `config/phase3.toml`, run once, each variant counted |
| **2022-2023** | final retrospective test: **one frozen candidate per track** (football only, market-informed, ensemble), all scored in one run | opened only after the candidates' code and settings are frozen and registered; never used to choose anything afterwards |
| 2024-2025 | description only, contaminated | looked at before any safeguard existed; supports no claim |
| 2026 | forward record, informational | forecasts saved before kickoff; weeks 14-16 inspired one feature, so only week 17 on counts for it |
| **2027 on** | the only genuinely unseen test | forecasts saved and pushed before kickoff |

## Earlier exposure

"Exposed" means that someone, or some script whose output was read, has already seen model results on those seasons.

| seasons | what was seen | when |
|---|---|---|
| 2016-2021 | the original project tuned and scored its Elo, quarterback and betting-line models on 2009-2021 pooled (W3; 3,481 games, `experiments/runs/*official_dev*`) | 2026-12-09 and before |
| 2016-2021 | three rating specifications against Elo on point margins (W1, `experiments/phase2/rating_confirm.md`). One of them became F1, which is part of N1 | 2026-12-10 |
| 2016-2021 | calibration of the starting-quarterback chances, no game results (W2, `experiments/phase2/qb_calibration.md`) | 2026-12-10 |
| 2016-2019 | the original author chose the first Elo settings on these seasons ("v0 design window") | before this project |
| 2022-2023 | the original project's models once (`experiments/runs/*official_validation*`), and its "legacy holdout" 2022-2025 | 2026-12-09 and before |
| 2024-2025 | the same, plus the D6 report on QB2 (`experiments/phase3/recent/`) | 2026-12-30 |

So 2016-2023 are **not untouched**. What is true: no quarterback-change feature, no N1, no QB2 and no choice between them has used a result from 2016-2023. Because F1 is part of N1 and was checked there on margins, the step 1 test is slightly favorable to N1.

## What each window can show

- 2016-2021, about 1,620 games: a log-loss gain of 0.006 over B0 (the size seen on 2009-2015) would be confirmed about nine times in ten; a gain of 0.003 only about half the time. An accuracy is known to about 2.4 points either way.
- 2022-2023, about 570 games: an accuracy is known to about 4 points either way. It can catch a broken model. It **cannot** confirm a small gain, and will not be described as if it could.
- No retrospective figure is a promise of future accuracy.

## Consequences accepted in advance

- The six older comparisons on 2016-2021 (family K3 of `docs/PHASE3_PLAN.md`) were never run. After step 1 those seasons are development data, so a later run of them is development evidence too.
- `g3_cleared` becomes true for step 1. The one-use-per-declared-comparison lock and the public log stay on.

## Status, end of 2026-12-31

| window | used for | result |
|---|---|---|
| 2016-2021, step 1 | registered test of N1, once | confirmed against B0 (`RESULTS_N1_2016_2021`) |
| 2009-2021, step 2 | round 6: 25 variants, each once | nothing adopted (`ROUND6`) |
| 2022-2023 | final test, one frozen model for each of tracks A and B; there was no track C candidate | `FINAL_TEST_2022_2023`. **Used up** |
| 2024-2025 | nothing new | unchanged |

No past season is left for a clean test.
