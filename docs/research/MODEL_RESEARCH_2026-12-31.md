> **Agent output, 2026-12-31.** No accuracy, log loss or feature-to-result relation was computed. No third-party model code was run.

# Model research (2026-12-31): what is new after rounds 1 to 5

Tags (all 2026-12-31): **[code]** read; **[page]** opened; **[snip]** search summary only; **[notes]** earlier files here. "Estimate" means my judgement.

## Findings that should change what we build

1. **Our quarterback value omits three things 538/nfeloqb include:** rushing, opposing-defence adjustment, and draft position for unknown passers (`nflpred/features/qb.py` [code]). Best untried idea.
2. **nfelo's history is not a pregame, market-free benchmark.** nfeloqb uses the actual starter for played games, and 538's file before 2023; nfelo's update reads the closing line.
3. **Learn from their formulas, do not copy code.** nfelo's licence forbids running or porting; nfeloqb and nfelohfa have no licence file.
4. **Do not build boosting, neural nets or TabPFN now.** No NFL evidence of a gain; our tests went the other way; current TabPFN weights are non-commercial and need a token.
5. **A booster, if ever, only as a correction on the N1 score.** The libraries handle that score differently at prediction time (tested below).
6. **Test first what needs no game results** (who started, next-game QB efficiency). The 2009-2015 search is closed; 2016-2023 is protected.
7. **No item below is likely to be provable.** The detection floor is about 0.002 to 0.005 log loss [notes: stats memo Q1]. Every estimate below is under it.

## 1. The eight questions

| question | answer | evidence |
|---|---|---|
| What strong systems share | A team rating updated from margin or efficiency, shrunk between seasons; an explicit quarterback term; home field; offseason information; the strongest published ones also use betting lines | nfelo [code]; 538 [code, notes]; FPI [snip]; [ELWAY][r27] [snip] |
| Consistently useful features | Rating difference from margins; quarterback value and change; home field; (market line, if allowed). Small or unstable: rest, travel, surface, penalties, turnovers | our rounds [notes]; [nfelohfa README][r1]: lift over a flat home field is "minimal" [code] |
| Quarterback changes | 538/nfeloqb: QB value minus the team's rolling QB value, times 3.3 Elo, added to the difference. FPI: starter-minus-backup gap times chance of playing. Ours: expected value plus `qb_change_diff` | [nfeloqb][r2] [code]; [FPI guide][r3] [snip] |
| Player availability | Rarely documented. nfelo: no non-QB injury term. TeamRankings: none. SportsLine: undisclosed. Our injury-burden test did not earn adoption | nfelo [code]; [notes] |
| Team strength | Elo (538, nfelo); least squares on margins (Massey, our F1); EPA per play by unit (FPI); state space (Glickman-Stern, our `kalman`); Sagarin's formula is not published in full | [code, notes, snip] |
| Probabilities | Logistic of rating difference (538: divisor 400; nfelo: 401.62); margin model turned into probability; simulation (FPI, SportsLine, ELWAY) for season outcomes | [code, snip, notes] |
| Leakage control | Walk-forward order; seasonal scale factors from earlier seasons only (nfelo priors). Weak point: constants optimised on the whole history, and actual starters in backtests | [nfelo priors README][r4] [code] |
| Known weaknesses | Early season; injuries other than QB; hindsight-tuned constants; vendor self-reporting; no market-free system shown to beat the closing line | [notes: COMPETITORS] |

## 2. Machine-learning methods

### Evidence on NFL or similar small samples

| method | evidence | honest size |
|---|---|---|
| Boosting, forest | Ours: worse than logistic on 1,866 games (+0.004 to +0.008 log loss). Public walk-forward repos: mixed [notes]. A review reports XGBoost 58.5% validation accuracy on NFL 2016-21 [snip][r5] | no gain |
| CatBoost | Best in a soccer challenge with rating inputs [snip][r6] (soccer, far more matches) | not transferable |
| Neural net | NFL paper found models season win percentage, not games [snip][r7] | none for our task |
| Bayesian state space | Our `kalman`: -0.0002 (not a survivor); tuned weekly drift near zero [notes] | tried |
| TabPFN | A newsletter says off-the-shelf TabPFN "slightly" beat tuned XGBoost on football data, KU Leuven authors, metric not seen [snip][r8]. No NFL study found | unknown |

TabPFN facts [page: [README][r9]]: default 3.5; weights from 2.5 on are non-commercial; TabPFN-2 weights are Apache 2.0 plus attribution; first use needs an account and token; CPU sample cap 1,000 rows for older versions (too small for us), 5,000 for version 3 and later. Weights come from Hugging Face (not tried). [TabICL][r10] [page]: "permissive" licence, pretrained on 300 to 48K rows.

### Fixed configurations to register (my recommendation, not a published standard)

Shared: target = home win. Inputs = N1's nine. Base = N1's logit, produced **season-forward** for training rows (season s scored by a model fitted before s). Trees fixed, no early stopping on the scored season. Monotone +1 on `elo_diff`, `score_margin_edge`, `qb_exp_value_diff`, `qb_change_diff`, `rest_diff`; 0 elsewhere. Average 5 seeds.

| library | configuration |
|---|---|
| XGBoost | `binary:logistic, tree_method=hist, max_depth=2, eta=0.01, rounds=200, min_child_weight=50, reg_lambda=10, gamma=0, subsample=0.8, colsample_bytree=0.8`, `base_margin` |
| LightGBM | `binary, max_depth=2, num_leaves=4, learning_rate=0.01, rounds=200, min_data_in_leaf=200, lambda_l2=10, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, monotone_constraints_method=advanced, deterministic=true`, `init_score` |
| CatBoost | `Logloss, depth=2, learning_rate=0.01, iterations=200, l2_leaf_reg=30, bootstrap_type=Bernoulli, subsample=0.8, boosting_type=Ordered, has_time=True`, `baseline` |

Offset behaviour, tested on random synthetic data with XGBoost 3.5.0, LightGBM 4.7.0, CatBoost 1.2.10 (`/tmp/claude-0/s/645351307691/scratchpad/model-research/t/off.py`):

| library | at prediction time |
|---|---|
| XGBoost | pass `base_margin` again; without it the intercept is used instead |
| LightGBM | `init_score` is **not** applied; add the base logit to `predict(raw_score=True)` by hand |
| CatBoost | put `baseline` in the prediction `Pool`; it warns that model shrinkage is off with a baseline |

Monotone constraints bind only the added trees, not "linear plus trees". For N1's signs to hold overall, the linear coefficients must also have those signs. All three rows also ran on synthetic data with monotone constraints (`t/cfg.py`, same folder). 

Others, if ever registered: **TabPFN** 3.5 defaults on N1's nine inputs, no tuning (a 2027 fit of about 7,500 rows exceeds the 5,000 CPU cap). **Neural net:** one hidden layer of 8, weight decay 0.1 on standardised inputs, N1 logit as fixed offset, 10 seeds averaged. **Bayesian:** round 3's Spec A, already tested.

## 3. nfelo, from the last public source

Source commit [`d939be1`][r11] (2026-11-11, config `nfelo_v4.3.1`); the next commit removed the code. Licence: read and analyse only. Below is a description, nothing was run.

| component | formula | file | free of betting lines? |
|---|---|---|---|
| Game difference | home Elo - away Elo + HFA + (home QB adj - away QB adj); playoffs x1.1 | [Model/Nfelo.py][r12] | the formula yes; the ratings no |
| Win probability | base: 1/(1+10^(-d/401.62)); after market regression the default divisor 400 is used; spread via a season-specific library | [Nfelo.py][r12], [spread_translation.py][r28] | yes |
| Rating update | three results: score margin (.738), weighted EPA (.151), PFF film margin (.111). For each: error e against the model's expected margin; shift = 9.114 x log_9.999(max(e,1)+1), sign of the surprise (zero if e=0) | [Utilities/elo_shift.py][r13] | formula yes; PFF is paid |
| Market resistance | if the closing line was nearer than the model (and e ≥ 1), K is multiplied by 1 + (model error - market error)/1.504 | same | **no** |
| Offseason | recentre on the league median; internal = 52.6% to 1505. New = (1-0.994) internal + .364 DVOA projection + .450 win-total rating + .181 nfelounits, each z-scored x 81.2 + 1505 | [offseason_regression.py][r14], [config.json][r15] | **no** (win totals); DVOA paid |
| Market regression (open) | move from model toward opening line by f(gap): near 1 for small gaps, floor .400, f=.5 at 47.5 Elo; cap 63.5 Elo from the line | [regress_open.py][r16], [s_curve.py][r17] | **no** |
| Market regression (close) | the open factor p becomes p r^3.554/(p r^3.554 + 1 - p), r = closing gap / opening gap | [regress_close.py][r18] | **no** |

**Free of betting lines:** nfeloqb's QB values, adjustments and plain `elo`, and the home-field formulas (their fitted weights are lightly market-informed); not `qbelo` (66% win-total ratings each offseason), nfelo's update, offseason step or regressed outputs.

**Home field, bye, travel** ([nfelohfa][r19], HEAD 2026-12-29; may differ from the version nfelo last used). Base in points: smoothed trailing trend (276 game-weeks, span 3, start 2.45). Each feature scales the base: home off bye +0.408, away off bye -1.000, time-zone advantage +0.173 per hour (distance from each team's 2 pm body-clock optimum), surface mismatch +0.345, division game -0.405, week 1 -0.635. Same-sign effects saturate (ceilings 2.0 up, 1.0 down). Neutral site drops the base. 25 Elo per point. **No travel-distance term.** The team-strength control is `qbelo`, which blends win totals, so the estimates are lightly market-informed.

**Quarterback adjustment** ([nfeloqb][r20]: [qb_model.py][r21], [QB.py][r22], [model_config.json][r23]). No betting lines in these.
- Game VALUE (538's): -2.2 att + 3.7 cmp + yds/5 + 11.3 pass TD - 14.1 INT - 8 sacks - 1.1 rushes + 0.6 rush yds + 15.9 rush TD, adjusted for the defence faced and for wind/temperature, with extreme surprises damped.
- QB rating: moving average, weight .089 per start. Offseason: pulled toward his own slow career average (more with more starts) and toward the league (less with more starts).
- Team QB baseline: weight .035; offseason 62% toward the week-1 starter. Defence: weight .037; offseason 36% toward zero.
- Rookie: min(9.872 - 4.619 ln(pick) + 0.797 x (.18 team + .82 league), 0.797 x league); undrafted = pick 300.
- Adjustment = QB rating - team baseline; x3.3 for Elo.
- Leak: historical rows use the actual starter ([data_loader.py][r24], `iso_top_passer`); constants were optimised over history, partly to match 538.

## 4. Community ideas

Reddit cannot be fetched. Search found no thread with a tested finding (one claimed 75% using the spread and was questioned [snip]).

[Open Source Football][r25] post sources [code]. None has an independent check, so all are **unverified**:

| idea | post folder | note |
|---|---|---|
| Window that keeps at least 10 games and grows within the season | `2020-12-29-exploring-rolling-averages-of-epa` | close to rejected form windows |
| Opponent-adjusting *defensive* EPA slightly lowered its predictive power; offence is more predictive | same | supports experiment 3 |
| For defences, count "penalty-free" EPA; keep offensive pre-snap penalties | `2021-01-21-exploring-stability-and-predictive-power-of-penalties-in-the-nfl` | author says the search was informal |
| Heavy-tailed (Student-t) likelihood for EPA team ability | `2021-06-27-estimating-team-ability-from-epa` | same idea as damping big surprises |

Also [snip]: teams resting starters late in the season went 13-23 straight up over 13 years ([VSiN][r26]); not independently checked.

## 5. Experiments, ranked

All compare with N1/QB2, not B0. Gains are **estimates** in log loss. "Gate" = first compute how far predictions move, without results; the memo asks for a spread of about 0.08 before spending a test slot.

| # | definition | why / evidence | data | gain | main leak risk | how to evaluate |
|---|---|---|---|---|---|---|
| 1 | **QB value v2**, on our current scale (adjusted yards per play, shrunk). Add rushing and scrambles; subtract the opposing pass defence's rolling allowance; replace the single unknown-passer value with a draft-pick curve. Fit the curve and defence shrinkage ourselves on 1999-2008 | finding 1; nfeloqb | `qb_game` has passing and scrambles; designed runs must come from `pbp`; `dim_player.draft_pick` | 0 to 0.0015 | defence adjustment using the same week | score old and new values on one fixed target (next game's yards per play incl. rushing), no game results; then gate |
| 2 | **Late-season rest flag in the starter model.** Final two weeks, team's seed locked or eliminated (from results already known) changes P(usual starter) | stars resting late is a known pattern (VSiN, above); not in the starter model | schedule, scores; clinch logic must be written | 0 overall; large on a few games | using final standings instead of standings at the cutoff | score who started, 2009-2015; no results of the predicted game |
| 3 | **Split margin rating.** Separate points-scored and points-allowed ratings; defence shrunk twice as hard | offence more persistent (OSF, unverified) | `games` | 0 to 0.001 | choosing the shrinkage on reused games | gate; needs a new registration or 2027 shadow |
| 4 | **Home-field context:** surface mismatch and week-1 flags, coefficients fitted by us | nfelohfa; not in our tried list | `games.surface` | 0 to 0.0005 | nfelohfa's signs were chosen on years that include protected ones | 2027 shadow only |
| 5 | **Residual booster** on N1's logit, XGBoost row above | only untried learner form | yes | -0.001 (worse) to +0.0005 | in-sample base scores; drop rows without a season-forward score | owner-authorised registration only; lowest priority |

Fewer than eight on purpose. A practice-sequence starter feature was dropped: the file holds one row per player-week for 2010-2024 (79,861 keys, 1.000 rows each), so it needs live capture first. There is one shadow slot [notes], so survivors of 1, 3 and 4 must be combined into one 2027 challenger.

The perfect-starter diagnostic gained only 0.0018 [notes: round 5]. That bounds better *news* (experiment 2), not a better *value measure* (experiment 1).

## Not verified

- Anything tagged [snip]. FPI, ELWAY, TeamRankings, SportsLine and Sagarin internals.
- arxiv.org did not resolve, so no paper was read. Other blocked hosts in earlier notes were not retried.
- Which nfelohfa and nfeloqb versions produced nfelo's published numbers.
- Whether TabPFN or TabICL weights can be obtained here; their speed on 4 cores.
- The effect of any configuration above on real NFL data. None was run.

## Links

[r1]: https://github.com/greerreNFL/nfelohfa
[r2]: https://github.com/greerreNFL/nfeloqb
[r3]: https://africa.espn.com/blog/statsinfo/post/_/id/123048/a-guide-to-nfl-fpi
[r4]: https://github.com/greerreNFL/nfelo/blob/d939be169e17e51774d0e63b87ac93f654a068a1/nfelo/Utilities/Priors/README.md
[r5]: https://arxiv.org/pdf/2410.21484
[r6]: https://arxiv.org/abs/2309.14807v1
[r7]: https://www.frontiersin.org/articles/10.3389/fspor.2025.1638446/full
[r8]: https://kubeia.io/sports_analytics_weekly/2026-22.html
[r9]: https://github.com/PriorLabs/TabPFN
[r10]: https://github.com/soda-inria/tabicl
[r11]: https://github.com/greerreNFL/nfelo/tree/d939be169e17e51774d0e63b87ac93f654a068a1
[r12]: https://github.com/greerreNFL/nfelo/blob/d939be169e17e51774d0e63b87ac93f654a068a1/nfelo/Model/Nfelo.py
[r13]: https://github.com/greerreNFL/nfelo/blob/d939be169e17e51774d0e63b87ac93f654a068a1/nfelo/Utilities/elo_shift.py
[r14]: https://github.com/greerreNFL/nfelo/blob/d939be169e17e51774d0e63b87ac93f654a068a1/nfelo/Utilities/offseason_regression.py
[r15]: https://github.com/greerreNFL/nfelo/blob/d939be169e17e51774d0e63b87ac93f654a068a1/config.json
[r16]: https://github.com/greerreNFL/nfelo/blob/d939be169e17e51774d0e63b87ac93f654a068a1/nfelo/Utilities/MarketRegression/regress_open.py
[r17]: https://github.com/greerreNFL/nfelo/blob/d939be169e17e51774d0e63b87ac93f654a068a1/nfelo/Utilities/MarketRegression/s_curve.py
[r18]: https://github.com/greerreNFL/nfelo/blob/d939be169e17e51774d0e63b87ac93f654a068a1/nfelo/Utilities/MarketRegression/regress_close.py
[r19]: https://github.com/greerreNFL/nfelohfa/tree/fbcb667b94a854546fbca02c1d2941eac4b65056
[r20]: https://github.com/greerreNFL/nfeloqb/tree/ddeb9bbe684ff715eb84d468bcc28ff412b826cd
[r21]: https://github.com/greerreNFL/nfeloqb/blob/ddeb9bbe684ff715eb84d468bcc28ff412b826cd/nfeloqb/Resources/qb_model.py
[r22]: https://github.com/greerreNFL/nfeloqb/blob/ddeb9bbe684ff715eb84d468bcc28ff412b826cd/nfeloqb/DataModels/QB.py
[r23]: https://github.com/greerreNFL/nfeloqb/blob/ddeb9bbe684ff715eb84d468bcc28ff412b826cd/model_config.json
[r24]: https://github.com/greerreNFL/nfeloqb/blob/ddeb9bbe684ff715eb84d468bcc28ff412b826cd/nfeloqb/Resources/data_loader.py
[r25]: https://github.com/mrcaseb/open-source-football/tree/master/_posts
[r26]: https://vsin.com/nfl/how-to-bet-nfl-games-when-teams-rest-starters/
[r27]: https://www.natesilver.net/p/how-our-elway-forecasts-work-methodology
[r28]: https://github.com/greerreNFL/nfelo/blob/d939be169e17e51774d0e63b87ac93f654a068a1/nfelo/Utilities/spread_translation.py
