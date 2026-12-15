<!-- Lead's note (2026-12-15). Provenance auditor output (workstream D), kept as written. Its scope was read-only, plus its own checks on seasons 2015 and earlier.
Integrated:
- M7: the import-closure test it suggested is tests/test_b0_t1_import_closure.py.
- M4: B0's constants come from the legacy v0, whose dev window was 2010-2019. This goes into the 65% evaluation design as an exposure fact.
Not integrated:
- M8: a measured-availability check in the walk-forward classifier would change nflpred/evaluation/walkforward.py, a frozen Phase 2 module. It holds by construction (it trains on whole earlier seasons), so it stays disclosed only.
- M1-M3, M5, M6: disclosures; the plan already states M3. -->

# Point-in-time audit: frozen B0 and Phase 3 T1 (read-only)

Repo /home/user/nfl-prediction- at HEAD edf7016 (working tree had unrelated doc edits; not touched).
Auditor: independent; nothing edited, no predict/phase2/phase3 scoring command run, experiments/ledger and window_use.jsonl untouched.

## 1. Findings, ranked

**CRITICAL: none.** No path was found by which a result, starter, injury status or market value that is unavailable at a game's cutoff reaches B0 or T1.

**MAJOR: none.**

**MINOR**
- M1. Estimated availability (rule_kickoff_plus_fallback) is a point estimate, not the D12 upper bound, in all historical/walk-forward work.
  D12 (upper bound strictly before as_of, otherwise withhold) is enforced only on the live path (features/provenance.py:73-90, 131-160; tests/test_phase3_estimated.py).
  In dim_game data through 2015: 1595 of 4515 games use the fallback basis (1999-2004 about 260/season; 2005: 17, 2006: 2, 2011: 1). Only 1 of them is in the TUNE window 2009-2015.
  They are training / burn-in / pool rows. Impact is nil in practice: measured slack between the previous game's availability and the next final cutoff is >= 44.5 h for every team-game 2009-2015, which exceeds any plausible end-time error. Disclose; not a leak.
- M2. Provenance lists only the immediate Elo source game (provenance.py:131-160, `max_input_known_at`). The Elo value also depends transitively on the opponent chain and earlier games.
  Brute-force replay (section 4) shows no dependence on any unavailable result, and the monotonicity guard (pit.py:131) covers per-team chains. The transitive dependence is just not enumerated in the extract.
- M3. Schedule fields (kickoff_utc, home_rest/away_rest, neutral_site, stadium_id, div_game) are final-state values.
  A flexed game's final kickoff defines its cutoff, and rest uses the final schedule. The plan states this as a limitation (PHASE3_PLAN.md P5). Historical evaluation cannot witness it.
  Verified: home_rest/away_rest equal days since the previous scheduled game within a season in 3514/3514 rows (2009-2015); the first game of a season is the source default 7 for both teams. The feature is pure schedule.
- M4. Hyper-parameter provenance of B0 constants is not recorded. Elo K=20, home 55, revert 0.33 (features/elo.py:27-30, copied from legacy src/features.py:25), logistic C=0.05 (game_model.py:49-53; src/backtest.py:38) and ridge alpha=10 (regression.py:120) are inherited from the legacy v0 (initial commits, 2026-12-09).
  The repo holds no tuning record. The legacy backtest "dev" window was 2010-2019 (src/backtest.py:86), overlapping the Phase 2 confirm window 2016-2021. PHASE3_PLAN.md 8.1 W3 discloses pooled v0 official_dev runs over 2009-2021 were inspected.
  No leakage shown, but B0's constants cannot be proven blind to 2016-2021.
- M5. T1 value depends on the build set. Decay age is measured from the earliest cutoff of targets sharing an available set (team_points.py:52, ratings.py:149-153; documented in the module docstring). It is never later than a target's own cutoff, so it is not a leak.
  A historical value is not bit-reproducible by a single as-of call (live as-of uses ref = as_of). Matters only if T1 ever goes live.
- M6. T1 grid winner is at the edge of the grid (season carry 0.6, config/phase3.toml:150-155) and was selected on the same tune games it is reported on. Selection optimism is reported (phase3_suite.py:100, `selection_optimism`) and placebos exist. Not a point-in-time issue; keep the caveat in the report.
- M7. Indirect market routes exist but do not touch B0/T1.
  models/baseline_v0.py declares MARKET features and market-aware specs (lines 23-45). models/v0_honest.py loads legacy src/features.py via importlib (line 37), which reads spread_line (src/features.py:145).
  The architecture tests are static scans (import names and the strings market_game_lines / MARKET_LINES / spread_line) and cannot see an importlib load. LadderSpec itself refuses market-named features (game_model.py:70) and oracle_* features (game_model.py:71-72).
  B0_FEATURES contain none. Suggest an explicit test that the B0/T1 import closure never loads src/.
- M8. Walk-forward classifier path does not measure max availability of its training rows (only the margin walk does: phase3_suite.py:35-61, 506-513). Training rows are whole earlier seasons, so it holds by construction. A one-line measured check would match the margin path.

**OK (verified)**
- O1. No actual starting QB, injury, weather, roof of the target game or coach reaches B0 or T1.
- O2. A missing injury report is "unknown", never healthy (and B0/T1 do not read injuries at all).
- O3. Elo uses only results available strictly before the cutoff, including Thursday, Monday and playoff games.
- O4. Indoor prior, rest, neutral, playoff, division are pre-game or availability-gated.
- O5. T1 and the baselines use only score-tier results available strictly before the cutoff; league means use only finished earlier seasons.
- O6. Walk-forward refits only on earlier seasons; imputer and scaler are inside the pipeline and fit on training rows only; the model is refit per season.
- O7. Market data is isolated from models/, features/, predictions/, serving/ (structurally, with the caveat in M7).

## 2. Per-feature table (B0_FEATURES, game_model.py:29)

All built at cutoff "final" = kickoff - 90 min (config/default.toml [asof] final_minutes_before_kickoff=90; phase3.toml [definitions] cutoff="final"; phase3_suite.py:402), via pit.make_context / build_frame (pit.py:58, 179).

| feature | source (Phase 1 table, column) | availability rule | enforcement | tests |
|---|---|---|---|---|
| elo_diff | dim_game home/away team, home/away score, neutral_site, season, gameday, score_available_at (= result_available_at, game end + 36 h) | the team's post-game rating from its latest game with score_available_at strictly < cutoff and kickoff earlier; season reversion 0.33 applied lazily when the source season differs; no source = 1500 (reversion not applied) | features/elo.py:83-110 (`elo_asof`, `_rating_from_source`); pit.py:103-136 (`available_prefix`, monotone guard), 139-155 (`last_available` + `assert_known_by`); chain is causal (elo.py:33-80) | tests/test_phase2_pit.py (chain_properties, season reversion once, stale previous game, invariance under scrambling unavailable results, replay, negative control, deliberately-leaky group caught, monotone guard); tests/test_phase3_pit.py (as-of equals final row, scramble after as_of); test_phase2_real_data.py (Elo parity with v0) |
| rest_diff | dim_game home_rest, away_rest (schedule-derived, timing pre_game) | schedule fact, no result used; unknown stays NaN | features/context.py:19-30; schema timing in data/tables/games.py:36-37; P5 witness in plan 9.1 | test_phase2_features.py (context_additions flags, schedule-only invariant); test_phase3_pit.py (witness tests, missing stays missing) |
| neutral_site | dim_game.neutral_site (location == "Neutral") | schedule fact | context.py:25; games.py:84 | test_phase2_pit.py test_missing_inputs...; tests/test_data_pregame.py (post_game/at_kickoff columns refused for the target) |
| is_playoff | dim_game.game_type != "REG" | schedule fact | context.py:26 | same as above |
| div_game | dim_game.div_game | schedule fact | context.py:27 | same as above |
| indoor_prior | dim_game stadium_id (target) + roof of earlier games at the stadium | share of earlier same-stadium games with roof dome/closed whose stats_available_at < cutoff and kickoff earlier; the target's own roof is never read (roof is at_kickoff); unknown stadium/no history = NaN, never filled | context.py:32-56 (`available_prefix` keyed by stadium); pit.py:20-27 limits `targets` to static/pre_game columns | test_phase2_pit.py (missing inputs stay NaN, new stadiums not zero; invariance); test_phase3_pit.py (roof-history non-evidence basis makes game non-official) |

Frame-level guards: `assert_no_outcome_features` (pit.py:198, leakage.py:21; OUTCOME_COLUMNS include home_qb_id/away_qb_id), `targets` limited to static/pre_game columns (pit.py:30-33), ModelSpec/LadderSpec refuse market and oracle_* features (game_model.py:69-72).

Model: logistic (SimpleImputer median + missing indicators, StandardScaler, C=0.05; game_model.py:49-53) and GaussianLinear ridge (regression.py:114-136). Both fit only inside walk-forward on train rows.

## 3. T1 / team_points / points baselines

- T1 reads `ctx.history` points (home_score/away_score of played games) through `offdef_observations(recipe="points", tier="score")` (ratings.py:102-125), availability = score_available_at. Fit prefix = observations with avail strictly < the target's cutoff (ratings.py:189-195 `group_targets`; team_points.py:50-60).
  Enforced again by `assert_fit_uses_only_available` (ratings.py:244-251, called from team_points.py:77 and phase3_suite.py:~482) and by the measured `fit_max_avail_ns` column (team_points.py:58), checked against every game's cutoff (phase3_suite.py:506-513).
  An unavailable fit gives NaN, not zero. Team index uses team names only (no data leak).
- Baselines (points_baselines.py): league means use seasons < target season only (`league_means`, line 24-33); team-pace terms count a team's same-season games with score_available_at < cutoff (`_before`, line 49-55); no such game gives d = 0 (a deliberate, documented neutral value, not a health imputation). `fit_max_avail_ns` is recorded (line 76).
- Tests: tests/test_phase3_baselines.py (league means only from earlier seasons, strict availability, baseline never depends on target/later results, latest availability reported); test_phase3_joint.py:243,257 (T1 readout, only available games, NaN without data); test_phase3_study_synthetic.py:156 (measured availability equals independent recomputation); test_phase3_tune_inputs.py; architecture test forbidding market/scoring imports in team_points.py (test_phase3_architecture.py).

## 4. Own checks (TUNE seasons <= 2015 only; scripts in the scratchpad audit dir: chk2.py ... chk4.py)

All data were cut at season <= 2015 immediately after loading; no 2016+ values were read or printed.
1. Elo brute-force: for each of 1869 games in 2009-2015, replayed v0 Elo from scratch over only games with result_available_at < the game's final cutoff (own implementation, same constants), and compared with the library's elo_diff. Mismatches 0, max abs diff 0.0. This includes all Thursday, Monday, Thanksgiving and playoff games.
2. Elo stale count at final cutoff (history through 2015, all 4515 games): `elo_home_stale` and `elo_away_stale` nonzero for 0 games. Minimum slack between a team's previous-game availability and its next final cutoff: 44.5 h; zero cases under 12 h. So a prior game's result is always usable at the final cutoff. At the early cutoff (Tuesday 09:00 ET) Sunday-night/Monday games are stale by design (not used by B0; flagged in elo_*_stale).
3. indoor_prior brute-force: for 1869 games, recomputed from earlier same-stadium games with stats_available_at < cutoff; mismatches 0. NaN rate 0.27% (new stadium, left as NaN). Other B0 columns have 0% NaN.
4. T1 and baselines invariance: T = 2012-11-01 UTC; scrambled scores of all games whose availability >= T (using the repo's `scramble_results`), rebuilt T1 (hl=365, carry=0.5, lam=10) and baselines (Bm0,Bt0,Bt1,Bt2,Bh1,Ba1) for the 3565 targets with cutoff <= T. Max abs change 0.0. Negative control: scrambling available results moved T1 total by up to 17.1 and Bt2 by up to 25.6, so the harness is sensitive. `fit_max_avail_ns` < cutoff for all rows (T1 and baselines).
5. Schedule: final cutoff = kickoff - 90 min for all 2009-2015 games; result_available_at > kickoff for all played; rest values verified as in M3.

Observation on seasons: the first game of a season uses the previous season's final rating with reversion 0.33; a team with no earlier game uses 1500 with no reversion (elo.py:101-110; test_phase2_pit.py season reversion test). Week-1 baselines have Bt1 from seasons S-3..S-1 and zero team deviation (n=0).

## 5. Rule-by-rule

- Starting QB: B0_FEATURES contain no QB term (game_model.py:6-8 docstring). `home_qb_id/away_qb_id/name` are in OUTCOME_COLUMNS (pit.py:26) and excluded from `targets` because dim_game timing is at_kickoff. `oracle_*` columns exist only via labels.oracle_starters (labels.py:30) and are refused by LadderSpec/RegressionSpec unless diagnostic_only (game_model.py:71, regression.py:61). tests/test_phase2_architecture.py:30 forbids feature code from importing labels/oracle_starters. qb.py (F9/F10, not B0/T1) uses started flags only from games available before the cutoff (qb.py:150-170) and treats "no usable report" as category "unknown" (qb.py:171-182), not healthy. T1 reads no QB data.
- Injuries: data/pregame.py `injuries_asof` (lines 148-170) keeps only rows with known_at < cutoff, marks no-report team-games `missing` and untimed ones `unavailable`; the raw tables are blocked from `table()` (pregame.py:20-23, 48-56). Not used by B0/T1. Tests: tests/test_data_injuries.py.
- Market: static tests tests/test_phase3_architecture.py (market reader importable only from evaluation/phase3_report.py; models/ features/ predictions/ serving/ observations/ data/ scanned for market_game_lines and MARKET_LINES), test_phase2_architecture.py:42, test_data_isolation_hygiene.py:24-48, PregameData.table/research_table refuse market tables (pregame.py:51, 60), data validation checks (validate.py:79-82). phase3_suite.py never imports the market reader. Indirect routes: see M7 (legacy src/ path; not on the B0/T1 import path in my reading).
- Estimated availability: see M1. Live handling matches plan 9.1 P2/D12: registry maps rule_kickoff_plus_fallback to rule_event_lag_estimated (provenance.py:44), usable only with an upper bound strictly before as_of, otherwise withheld; unknown basis maps to none (provenance.py:58-60); initial-load timestamps never count (provenance.py:63-70).
- Walk-forward: `walk_forward` (evaluation/walkforward.py:24-31) trains on `season < s` and predicts season s; authorisation token is required (line 19). `walk_forward_regression` (regression.py:67-85) is the same. `b0_margin_walk` measures `train_max_known_ns` and the study aborts if any head used a result not available before each game's cutoff (phase3_suite.py:506-513). Imputation and scaling are inside the fitted pipeline (game_model.py:49-53; regression.py:126-136), so they use training rows only. The tune study loads data only through 2015 (phase3_suite.py:389-403) and checks this (line 468-470).
- Hyper-parameters: B0 constants inherited (M4). T1 grid (half-life 180/365/730, carry 0.6/1.0, lambda 2/6/18/54) was pre-registered and selected on tune only (plan section 7; phase3.toml:63, 150-155); baseline choice also on tune; no confirm/validation season is loaded by the tune study.

## 6. What I ran

- `python -m pytest tests/ -q -k "leak or point_in_time or availability or asof or elo" -p no:cacheprovider`: 77 passed, 838 deselected, 0 failed, 442.5 s. (Note the -k filter also selects some real-data tests; they print no outcomes.)
- Own scripts (read-only, scratchpad): chk1 (basis counts), chk2 (Elo brute force), chk3 (stale slack, T1/baseline invariance, indoor_prior brute force), chk4 (rest and cutoff checks).
- Not run: whole suite, any nflpred predict/phase2/phase3 command. Not read: experiments/ledger, experiments/phase3/window_use.jsonl, any 2016+ outcome.

## 7. Limits of this audit

- Brute-force checks cover 2009-2015 (and the 1999-2008 history behind them) only; 2016+ is covered by code reading and the existing tests, not recomputation.
- Whether pbp last-play times are true game-end times cannot be checked here; the 36 h buffer plus the observed 44.5 h minimum slack makes errors of a few hours irrelevant at the final cutoff.
- Live-path items (witness snapshots, ledger) were read only as far as needed for the estimated-availability rule.
