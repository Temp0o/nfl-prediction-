# Round 4: pre-registered experiment list (2026-12-30)

Written and committed before any round 4 result was computed.

**Authority and amendment.** The tune window 2009-2015 was recorded as spent for selection after R2 (2026-12-15). The owner's mission of 2026-12-30 asks for a new round of experiments ("test different configurations and retain the ones that demonstrate measurable improvements... keep records of unsuccessful experiments too"). This reopens **only** 2009-2015. Everything found here is labelled **"development, reused window"**. Seasons 2016-2023 are not loaded: the frames stop at 2015. 2024-2025 is looked at once, after a candidate is frozen (decision D6). 2026 is informational and selects nothing.

**Sample.** 1,866 non-tie games, 2009-2015, walk-forward by season (train on all earlier seasons from 1999), final cutoff, every input known before kickoff.

**Comparators.** B0 (frozen baseline) and C1 = B0 + F1 score-margin rating + F9 expected-quarterback value, the best model on file (R1). The runner must first reproduce the saved B0, B0+F1 and B0+F9 predictions to 1e-9; otherwise the run is void.

## The family (K = 32, fixed settings, no tuning inside the round)

| id | change to C1 | question |
|---|---|---|
| form3, form5, form8, form10 | last-k mean of margin beyond expectation, and of net EPA per play | does recent form add to ratings that already decay? |
| venue_split | the home team's own home record and the away team's own road record, beyond expectation | team-specific home advantage |
| vs_strength | recent margin beyond expectation against above- and below-average opponents | who the wins came against |
| h2h | shrunken past meetings of the pair | head-to-head history |
| coaching | tenure of the coach, first season with the team | coaching change |
| travel | miles, time zones, early body clock, second straight road game | travel |
| late_season | ratings x calendar and playoffs | do ratings count more late? |
| late_down | third and fourth down conversion ratings | situational efficiency |
| red_zone | red-zone touchdown ratings | situational efficiency |
| pressure | sack-or-hit rate ratings | lines |
| special_teams | special-teams EPA rating | special teams |
| epa | F2 pass and rush EPA ratings | efficiency on top of points |
| wide_logit | all of the above edges (form5 only) plus F3-F8, stronger penalty (C = 0.005) | many weak signals together |
| kalman | F1 replaced by the Bayesian state-space rating with uncertainty (Spec A) | uncertainty early in the season |
| clean_margin | F1 refitted with backup-quarterback games adjusted by 2.262 points (Spec B) | cleaner ratings |
| luck_margin | F1 refitted with 2.4 points removed from past margins per net turnover (coefficient from a published regression found by the competitor research; not tuned here) | turnover luck in the rating |
| qb_change | expected quarterback's value minus the value of the quarterbacks who started the games behind the rating | a change of quarterback the rating has not absorbed |
| hgb_c1, hgb_wide | gradient boosting (lr 0.03, 150 trees, 4 leaves, 100 per leaf, L2 10) on C1's / wide columns | interactions |
| rf_c1, rf_wide | random forest (500 trees, 40 per leaf, sqrt features) | interactions |
| last5, hl3, hl6 | C1 trained on the last 5 seasons, or with season weights halving every 3 / 6 seasons | training window |
| recency_intercept | C1 with QB+'s intercept refit (half-life 4 seasons) | falling home advantage |
| margin_head | C1's columns, linear margin model turned into a probability | learn from margins, not only wins |
| avg_ratings | mean logit of B0, B0+F1, B0+F9 | ensemble |
| avg_learners | mean logit of C1, hgb_wide, rf_wide | ensemble |
| avg_heads | mean logit of C1 and margin_head | ensemble |

LightGBM and XGBoost are the same algorithm family as scikit-learn's histogram boosting, so they are not added as dependencies.

**Diagnostics, never candidates:** a pure-noise column added to C1 (shows how far chance moves a result), and the weather **observed at the game** (wind, cold), which is not known before kickoff and is only an upper bound.

`luck_margin` and `qb_change` came from the two research reports of the same day (2026 weeks 14-16 and competing models) and were added before the first commit of this list and before any real result was computed. Until then the runner had only been executed on results shuffled within seasons.

## Rules, fixed now

1. **Primary metric:** paired log loss against C1 on the same games. Accuracy, Brier and calibration are reported beside it. Intervals: cluster bootstrap over (season, week), 4,000 draws.
2. **Survivor:** lower mean log loss than C1, better in at least 5 of 7 seasons, and one-sided p < 0.10 before correction.
3. **Demonstrated:** simultaneous (max-t over K = 32) 95% upper bound below 0. Only this may be called an improvement.
4. **Round 4b:** if two or more survive, ONE combination: surviving columns added jointly to C1; a surviving training scheme applied to it; surviving learners or averages averaged with it at equal weight. It counts as K + 1.
5. **Freeze:** the combination (or the single survivor) becomes the new candidate only if it beats C1 on log loss in at least 5 of 7 seasons AND rule 6 agrees. Otherwise the candidate stays QB+ (C1 + depth-chart starter + recency intercept, built 2026-12-23).
6. **Season-forward check of the whole procedure:** for each of 2011-2015, pick whichever of the 32 (or C1) had the lowest log loss on the earlier tune seasons only, and score that pick. If the picks do not beat C1, selecting among these variants does not generalise and nothing is adopted.
7. Every variant is added to the variants log, and every result is published, including failures.
