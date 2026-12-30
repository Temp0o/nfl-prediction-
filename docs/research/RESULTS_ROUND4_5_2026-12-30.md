# Results of rounds 4 and 5, the QB2 freeze and the 2024-2025 report (2026-12-30)

Registered before running: `PREREG_ROUND4_2026-12-30.md` (32 variants) and `PREREG_ROUND5_2026-12-30.md` (5 variants). Files: `experiments/phase3/round4/`, `experiments/phase3/recent/`, `experiments/qb2/`.
Everything on 2009-2015 is **development on a reused window**: those seven seasons have now been used for 160 recorded variants, so the best result found there is somewhat flattering.

## In one paragraph

One of 37 new ideas met the adoption rule: `qb_change_diff`, the difference between the expected quarterback and the quarterbacks who earned the team's rating. On these seasons its log loss is about 0.002 lower than the best earlier model's (C1) and, with everything else in the model, 0.006 lower than the frozen baseline's (B0). It does **not** measurably raise the share of winners picked (66.1% against 65.9%). **Nothing is demonstrated under the registered rule 3:** after correcting for the 32 ideas tried, the last step has a p value of about 0.30, and one survivor in 32 is no more than chance would give. The 0.006 is not corrected for having chosen the model on these seasons; the true gain is probably smaller. More complicated learners (boosting, random forests) were worse than plain logistic regression.

## Round 4: 32 variants added to C1, 1,866 games, 2009-2015

Reference = C1. Rows starting with "DIAG" are diagnostics that could never be adopted. `C1_round4`, B0 and similar rows are references.

| variant | accuracy | log loss | Brier | log loss minus reference (95% CI) | seasons better of 7 | one-sided p |
|---|---|---|---|---|---|---|
| qb_change | 66.1% | 0.6153 | 0.2138 | -0.0020 (-0.0037, -0.0001) | 6 | 0.018 |
| form10 | 66.3% | 0.6157 | 0.2139 | -0.0015 (-0.0039, +0.0011) | 4 | 0.120 |
| form8 | 66.2% | 0.6169 | 0.2145 | -0.0003 (-0.0024, +0.0020) | 4 | 0.398 |
| margin_head | 66.0% | 0.6170 | 0.2145 | -0.0003 (-0.0015, +0.0010) | 5 | 0.338 |
| avg_heads | 65.9% | 0.6170 | 0.2145 | -0.0002 (-0.0009, +0.0004) | 5 | 0.216 |
| kalman | 66.2% | 0.6171 | 0.2144 | -0.0002 (-0.0010, +0.0006) | 2 | 0.323 |
| form3 | 65.4% | 0.6171 | 0.2145 | -0.0001 (-0.0020, +0.0018) | 4 | 0.447 |
| C1 | 66.0% | 0.6172 | 0.2146 | +0.0000 (+0.0000, +0.0000) | 0 | n/a |
| epa | 66.0% | 0.6172 | 0.2146 | +0.0000 (-0.0017, +0.0018) | 4 | 0.508 |
| special_teams | 66.1% | 0.6173 | 0.2146 | +0.0000 (-0.0002, +0.0002) | 2 | 0.607 |
| recency_intercept | 66.0% | 0.6173 | 0.2146 | +0.0000 (-0.0001, +0.0002) | 2 | 0.677 |
| hl6 | 65.8% | 0.6173 | 0.2146 | +0.0000 (-0.0010, +0.0011) | 6 | 0.531 |
| h2h | 66.0% | 0.6173 | 0.2146 | +0.0001 (-0.0001, +0.0002) | 3 | 0.717 |
| DIAG observed_weather | 65.4% | 0.6173 | 0.2146 | +0.0001 (-0.0020, +0.0022) | 6 | 0.550 |
| late_down | 66.1% | 0.6173 | 0.2146 | +0.0001 (-0.0003, +0.0005) | 3 | 0.694 |
| form5 | 66.0% | 0.6174 | 0.2146 | +0.0001 (-0.0017, +0.0020) | 4 | 0.555 |
| red_zone | 66.1% | 0.6174 | 0.2146 | +0.0002 (-0.0002, +0.0006) | 2 | 0.783 |
| clean_margin | 65.8% | 0.6174 | 0.2147 | +0.0002 (-0.0003, +0.0007) | 2 | 0.799 |
| DIAG noise | 66.0% | 0.6175 | 0.2147 | +0.0003 (-0.0003, +0.0008) | 3 | 0.821 |
| last5 | 66.0% | 0.6176 | 0.2147 | +0.0003 (-0.0021, +0.0027) | 4 | 0.594 |
| coaching | 66.4% | 0.6176 | 0.2147 | +0.0004 (-0.0006, +0.0014) | 4 | 0.754 |
| venue_split | 66.3% | 0.6176 | 0.2147 | +0.0004 (-0.0000, +0.0008) | 2 | 0.969 |
| hl3 | 65.9% | 0.6177 | 0.2147 | +0.0004 (-0.0015, +0.0023) | 6 | 0.665 |
| travel | 65.8% | 0.6178 | 0.2148 | +0.0005 (-0.0023, +0.0033) | 3 | 0.640 |
| luck_margin | 65.3% | 0.6179 | 0.2148 | +0.0006 (-0.0009, +0.0021) | 2 | 0.786 |
| vs_strength | 66.1% | 0.6179 | 0.2150 | +0.0006 (-0.0015, +0.0028) | 2 | 0.728 |
| late_season | 65.9% | 0.6180 | 0.2149 | +0.0007 (+0.0000, +0.0014) | 2 | 0.982 |
| pressure | 66.2% | 0.6181 | 0.2149 | +0.0009 (-0.0008, +0.0026) | 1 | 0.840 |
| B0+F1 | 65.6% | 0.6184 | 0.2151 | +0.0012 (-0.0000, +0.0025) | 1 | 0.975 |
| avg_ratings | 66.6% | 0.6194 | 0.2155 | +0.0021 (+0.0003, +0.0040) | 1 | 0.988 |
| B0+F9 | 66.0% | 0.6194 | 0.2155 | +0.0022 (-0.0000, +0.0044) | 1 | 0.974 |
| avg_learners | 66.1% | 0.6197 | 0.2156 | +0.0025 (-0.0004, +0.0054) | 2 | 0.955 |
| hgb_c1 | 66.5% | 0.6209 | 0.2162 | +0.0037 (+0.0003, +0.0072) | 1 | 0.984 |
| B0 | 65.9% | 0.6213 | 0.2164 | +0.0040 (+0.0011, +0.0068) | 1 | 0.997 |
| rf_wide | 66.1% | 0.6220 | 0.2166 | +0.0048 (+0.0003, +0.0092) | 1 | 0.983 |
| wide_logit | 66.1% | 0.6220 | 0.2165 | +0.0048 (-0.0013, +0.0108) | 1 | 0.935 |
| rf_c1 | 66.1% | 0.6223 | 0.2168 | +0.0051 (+0.0019, +0.0083) | 0 | 0.999 |
| hgb_wide | 64.6% | 0.6249 | 0.2180 | +0.0077 (+0.0027, +0.0127) | 1 | 0.998 |

- **Survivor (rule 2):** `qb_change` only. **Demonstrated after correcting for 32 tries (rule 3):** none; the corrected upper bound for `qb_change` is +0.0009.
- **Season-forward check of the whole procedure (rule 6), 2011-2015, 1332 games:** -0.0006 (-0.0035, +0.0024) log loss against C1. The sign agrees, so rule 5 adopts C1 + `qb_change` ("N1"). The interval includes zero.

## Round 5: 5 variants added to N1

Reference = N1 (stored under the name C1 in the file).

| variant | accuracy | log loss | Brier | log loss minus reference (95% CI) | seasons better of 7 | one-sided p |
|---|---|---|---|---|---|---|
| DIAG oracle_starter | 65.8% | 0.6134 | 0.2129 | -0.0018 (-0.0042, +0.0005) | 6 | 0.065 |
| n1_form10 | 66.1% | 0.6147 | 0.2135 | -0.0006 (-0.0025, +0.0015) | 3 | 0.287 |
| n1_avg_heads | 66.0% | 0.6151 | 0.2137 | -0.0002 (-0.0008, +0.0004) | 5 | 0.249 |
| n1_margin_head | 66.1% | 0.6151 | 0.2137 | -0.0002 (-0.0014, +0.0011) | 4 | 0.390 |
| C1 | 66.1% | 0.6153 | 0.2138 | +0.0000 (+0.0000, +0.0000) | 0 | n/a |
| n1_experience | 66.1% | 0.6154 | 0.2138 | +0.0001 (-0.0001, +0.0003) | 2 | 0.856 |
| qb_neutral | 65.5% | 0.6169 | 0.2144 | +0.0016 (+0.0002, +0.0030) | 1 | 0.985 |
| C1_round4 | 66.0% | 0.6172 | 0.2146 | +0.0020 (+0.0001, +0.0037) | 1 | 0.983 |
| B0 | 65.9% | 0.6213 | 0.2164 | +0.0060 (+0.0025, +0.0095) | 1 | 1.000 |

- No survivor. Always picking the best variant so far did not beat N1 (+0.0003 (-0.0015, +0.0022)).
- The diagnostic `oracle_starter` gives the model the quarterback who really started. Even that perfect knowledge improves log loss by only 0.0018 and accuracy not at all. **Better quarterback news alone cannot lift accuracy much for this model.**
- As registered, the search on 2009-2015 stops here.

One slip to record: round 5 was run while one new test was failing. The failing half was a flaw in the test (it did not scramble pass attempts); the no-leak half passed. The test was fixed and passes; the results did not change.

## The one 2024-2025 report (decision D6)

569 games, contaminated (these seasons had been looked at before any safeguard existed), run once after the freeze, committed script first (`3f7131f`).

| model | accuracy (95% CI) | 2024 | 2025 | log loss | Brier |
|---|---|---|---|---|---|
| market favourite (567) | 68.4% (64.4-72.2) | 70.8% | 66.1% | 0.5978 | 0.2058 |
| **QB2** (569) | 67.0% (62.9-70.8) | 69.8% | 64.1% | 0.6230 | 0.2167 |
| N1 (569) | 66.6% (62.6-70.5) | 70.2% | 63.0% | 0.6252 | 0.2178 |
| B0 (569) | 65.6% (61.5-69.5) | 66.7% | 64.4% | 0.6286 | 0.2196 |
| C1 (569) | 65.6% (61.5-69.5) | 67.7% | 63.4% | 0.6294 | 0.2197 |
| B0+F1 (569) | 64.1% (60.1-68.1) | 65.3% | 63.0% | 0.6318 | 0.2209 |
| always home (569) | 54.1% | | | | |

- QB2 minus B0: log loss -0.0056 (-0.0169, +0.0054); accuracy +1.4 points (-0.8 to +3.5). Same direction and size as 2009-2015, not conclusive on its own.
- QB2 minus the market: log loss +0.0253 (+0.0119, +0.0389): the market's probabilities are **clearly better**. Accuracy -1.4 points (-4.2 to +1.5).
- C1 (without the new factor) did no better than B0 here, which is a reminder of how unsteady these small gains are.

## Who starts? The depth chart against the last game (names only, no results; `experiments/qb2/chart_check.json`)

Over 1,050 team-games in 2025 and 2026, the depth-chart rule named the real starter 92% to 94% of the time, against 87% to 88% for "same as last game". When the two disagreed (127 times) the chart was right 90 times, the last starter 31 times and neither 6 times. The model gives the chart's quarterback a 90% chance in such cases, **which is too sure**; about 70% would match the record. A registered correction was tried and not adopted: better on average, but not provably so on 47 cases (`PREREG_STARTER_CHANCE_2026-12-30.md`). In week 17 of 2026 the chart names Drake Maye (NE) and Tyler Shough (NO) although news reports say neither will play. The page marks such games and shows both cases. See `NFL_NEXT_STEPS.md` for the next step.

## What the other two studies said

- `RECENT_GAMES_2026-12-30.md`: 8 of B0's 18 misses in weeks 14-16 had a missing or changed quarterback on the picked side. That suggested `qb_change`; eighteen games prove nothing by themselves, and because the idea came from weeks 14-16 of 2026, those weeks can never count as evidence for QB2.
- `COMPETITORS_2026-12-30.md`: no source shows a model without betting lines beating the closing line. Self-reported walk-forward results of similar public models are 64% to 65%, with the closing line at 66% to 67%.

## Limits of the live inputs

- **Injury reports.** The source gives no usable time stamps for 2025 (0% of team-games known) and almost none for 2026 (about 1%). So in 2025-2026 the step "first quarterback ruled out, take the second" almost never fires, and the 2025 half of the report above ran without injuries. The 2009-2015 test had them.
- **Starter chance when chart and last game agree:** the model says about 89%, and 95% to 97% started. It is a little too unsure there.
- The 2024-2025 entry in the window log has no commit id, unlike the 2009-2015 entries. The script and the freeze were committed 28 seconds before it (`3f7131f`), and the log cannot be edited.

## Independent reviews of this work (2026-12-30, two Sonnet agents that wrote none of it)

- **Methodology** (at `abfff52`): no critical problem. Scrambling scores, player statistics and starters after a date changed no earlier row; changing a game's own score and starter changed nothing in its own row. All seven seasons of N1 and B0, and 2024-2025, were refitted and matched to 5e-9. All accuracy, log-loss and interval figures were recomputed from the per-game files. Its estimate of the gain of `qb_change` after allowing for selection: about 0.001. **Not checked:** the market and always-home figures of 2009-2015, the margin error, whether the source's own time stamps are true, and unlogged runs.
- **Web page** (at `abfff52`): no wrong pick or number; 20 display and wording problems. **Not checked:** final scores against raw data, browsers other than Chromium, screen readers, real phones.
- **Fixed after the reviews:** forecasts from out-of-date data are refused; each saved file now holds the model's inputs and a fingerprint of the code; all 20 page points; the wording above. The fixes were tested but not reviewed again.
