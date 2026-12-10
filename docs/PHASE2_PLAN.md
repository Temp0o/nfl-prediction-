# Phase 2 plan: point-in-time prediction engine (APPROVED)

Status: approved by the project owner with decisions D1-D6 and requirements R1-R6 below. Implementation proceeds
in the order of section 12, stopping at every gate on a failed test or a design issue that needs a decision.
Priority: a reliable point-in-time engine. A smaller model with demonstrated predictive value beats a complicated
model that only looks good in historical testing. Nothing here is promised to beat v0; a null result is a valid
outcome and the Phase 0 stop rule applies (docs/ARCHITECTURE.md).

Phase 2 absorbs the QB-model work that the original roadmap placed in Phase 3 (QB value, starter resolution with
uncertainty). Injury-driven availability weighting stays out of scope except where the expected-starter model
uses strictly timed QB report status.

## 1. Approved decisions

| # | Decision |
|---|---|
| D1 | `final` is the primary headline cutoff. `early` is a secondary paired comparison. The Phase 1 36-hour rule is unchanged. A labelled sensitivity study lets *score-derived* inputs become available at game end +0 / +6 / +12 h. Score availability is kept separate from play-by-play statistical availability: they are never assumed to arrive together. Each cutoff's information content is documented (section 3). |
| D2 | Margin is a secondary output. Totals and team scores get baseline experiments only: no promotion decisions, no full engine. |
| D3 | Tune on 2009-2015. Confirm on 2016-2021. At most three frozen candidates are scored on 2022-2023 validation. **2024-2025 are labelled contaminated (inspected before any lockbox existed), are not a clean test, and are not scored in Phase 2.** The 2026 forward check is informational only and is never used to tune or select. A genuinely untouched future evaluation is kept separate until explicitly authorised. |
| D4 | A v0-honest reference (frozen v0 pipeline fed expected-starter names instead of actual starters) is built outside the legacy pipeline. It does not modify v0 scripts, configs or results. |
| D5 | Prediction and observation contracts are implemented as schemas, types, as-of guards and tests only. No database store, no application backend. Official predictions and scenarios are architecturally separate. |
| D6 | All work stays on `claude/serene-gauss-rviang`. No automatic fast-forward or merge into `main`. Commits are organised per step and the branch is pushed for review. |

## 2. Additional requirements

| # | Requirement | How it is met |
|---|---|---|
| R1 | Investigate the historical EPA measurement-model lookahead. | Step 4 researches how the EP/WP models behind the nflverse EPA were trained and records the finding in `docs/EPA_MEASUREMENT.md`. Until resolved, every EPA-derived result carries an `instrument-lookahead-possible` label; it is treated as definitive only if corroborated by a score-based counterpart or by seasons after the model's training window, and never from dev alone. |
| R2 | Account for multiple comparisons. | The family of feature-group comparisons is declared in `config/phase2.toml` before any scoring. Inference uses simultaneous (max-t) bootstrap intervals and Holm-adjusted bootstrap p-values over the family (section 8). Per-experiment 95% intervals are never used on their own to keep a feature. |
| R3 | The actual starting QB stays separate from the expected-starter model. | Actual starters exist only in `features/labels.py` (labels) and in explicitly named `oracle_*` diagnostics. `features/qb.py` and the feature builder may not import `labels`; an AST test enforces this. Oracle columns are rejected by `ModelSpec` unless the spec is marked `diagnostic_only`, and diagnostic specs can never be promoted. |
| R4 | No silent zero-fill; unavailable injury reports are not "healthy". | Missingness is preserved as NaN plus an explicit `*_missing` / `*_availability` indicator. `unavailable`, `missing` and `available` stay distinct. Tests assert that no feature builder fills NaN and that `unavailable` injury status never maps to a healthy value. |
| R5 | Preserve Phase 0 / Phase 1. | `src/*`, `baseline_v0.py`, `tests/golden/*`, `config/default.toml` and the Phase 1 tables/code are not modified. 168 existing tests and `baseline verify` 28/28 are rerun at every gate. |
| R6 | No dashboard, FastAPI or Ollama work. | Out of scope for Phase 2. No new dependencies are installed. |

## 3. What each cutoff represents

| | `early` | `final` (primary) |
|---|---|---|
| Time | Tuesday 09:00 America/New_York of game week | kickoff - 90 minutes (when inactives are announced) |
| Meaning | Early-week outlook, as a Tuesday-morning user would see it | The official pre-game information set |
| Results known | Games whose result is available under the Phase 1 rule (game end + 36 h). Prior Sunday-night and Monday-night games are usually *not* known (12.1% of scored team-games have a stale prior result) | All prior results (0 stale prior results); same-week Sunday/Monday results are still excluded for later games under the 36 h rule |
| Injury / QB status | Essentially none: 123 of 9,804 team-games have any timed injury row | Timed reports for 2010-2024 only; 2009 and 2025-26 are `unavailable` |
| Depth chart | None | 2025+ only (not trainable) |
| Starting QB | Not known. Expected-starter distribution from carry-forward | Not known. The actual starter is not in any timestamped source; expected-starter distribution |

Score availability vs statistics availability (D1). Two availability functions exist and are never conflated:
`stats_available_at` is the Phase 1 `result_available_at` (game end + 36 h) and governs every play-by-play-derived
input. `score_available_at` defaults to the same Phase 1 rule. The sensitivity study replaces it with
`game_end_utc + {0, 6, 12} h` for score-only components (Elo, score-margin ridge) and only for games whose end is
observed from play-by-play (`pbp_last_play`); estimated ends keep the conservative rule. No stored table changes.

## 4. Measurements that motivated the plan (read-only, before implementation)

- Prior-result gap at the early cutoff: 2,757 of 14,906 team-games (18.5%); at the final cutoff 0. Only 11
  (0.07%) are forced by the schedule; 2,746 come from the 36 h rule. 1999-2004 is 43.0% because game ends are
  estimated; scored seasons are 11.1-12.8%. In 2009+ the previous game was Sunday night (90.0% gap) or Monday
  night (89.2% gap) for 98% of gaps; Sunday early, Thursday, Friday, Saturday are 0%. Buffer sensitivity (2009+):
  0-6 h -> 0.11%, 12-24 h -> 6.0%, 36 h -> 12.1%.
- Previous QB starts again 88.5% of the time (90.1% in-season, 64.1% in a team's first game of a season). At the
  final cutoff a previous starter reported Out or Doubtful was replaced 100% of the time (210 games), Questionable
  43% (244), not listed 6.2% (6,783). Out/Doubtful flags only 28% of in-season changes.
- v0 frame and Phase 1 `dim_game` have identical played-game ids (7,469) and 0 score mismatches.
- 24% of scored team-games have fewer than 4 earlier games in the season: pre-season carry-over is a design item.

## 5. Unresolved Phase 1 issues and their dispositions

None is fixed or hidden. Each is carried into Phase 2 as a flag with a reported impact.

| Issue | Disposition |
|---|---|
| 2009 and 2025-26 injuries untimed | Stay excluded. Injury/QB-status inputs are `unavailable` -> NaN + indicator, never healthy, never zero. Reported on the strict-available subset and on all games. |
| 3 played games without play-by-play | Stay missing; `no_pbp` flag; score-derived ratings only. All are 1999-2000 (warm-up). |
| 4 team-stat mismatches | None of the mismatched fields is used by planned features; a test asserts it and the report states the impact. |
| 4 starter differences | `starter_ambiguous` flag; excluded from QB-value fitting and starter-change labels; sensitivity reported. |
| 18.5% prior-result gap | Reported as a diagnostic with the section 4 breakdown; D1 sensitivity study quantifies the score-availability alternative. |

## 6. Architecture

```
Phase 1 tables -> PregameData (only sanctioned reader)
  -> point-in-time builder (state per cutoff)
       Elo parity port | score-margin ridge | EPA ridge (pass/rush) | QB value + expected starter | context
  -> FeatureFrame (game x cutoff; availability + missingness flags; version + content hash)
  -> models: classifier path (unchanged) + margin path (new)
  -> evaluation: walk-forward, paired bootstrap, family-wise inference, run records
  -> predictions.service: pure functions returning dataclasses (contract only in Phase 2)
```

New modules (library code never imports the CLI, prints, or exits):

| Path | Purpose |
|---|---|
| `config/phase2.toml` | Phase 2 parameters, screening family, windows. `default.toml` untouched |
| `nflpred/features/availability.py` | stats vs score availability tiers, gap report, sensitivity variants |
| `nflpred/features/pit.py` | Point-in-time state builder and `FeatureFrame` |
| `nflpred/features/elo.py` | Elo port: `availability="gameday"` reproduces v0 exactly; `"phase1"` is the honest version |
| `nflpred/features/ratings.py` | Time-decayed ridge ratings with standard errors |
| `nflpred/features/qb.py` | QB value, expected-starter distribution, mixture features |
| `nflpred/features/labels.py` | Outcomes and actual starters (labels only; never a feature input) |
| `nflpred/features/context.py` | Schedule/context features |
| `nflpred/features/registry.py` | Feature-group catalogue: why, source, timing class, availability tier, version |
| `nflpred/models/game_model.py` | Ladder `ModelSpec`s and a margin->probability wrapper |
| `nflpred/models/v0_honest.py` | v0-honest reference built outside `src/` |
| `nflpred/evaluation/regression.py` | Margin/total walk-forward, RMSE/MAE, Gaussian log-score |
| `nflpred/evaluation/calibration.py` | Calibration slope/intercept |
| `nflpred/evaluation/multiplicity.py` | Max-t simultaneous intervals, Holm adjustment |
| `nflpred/evaluation/phase2_suite.py` | Runs the ladder, writes comparison reports |
| `nflpred/predictions/{types,service,scenario}.py` | Contract: immutable types, official vs scenario separation |
| `nflpred/observations/{schema,asof}.py` | User-information schema and as-of guard (no store) |

## 7. Features, hypotheses and tests

Screening family (declared in `config/phase2.toml`, K fixed before scoring). Each group is added to the common
base B0 (v0-context features + Elo + carry-forward expected starter) and tested against B0:

| ID | Group | Why it might help | Data |
|---|---|---|---|
| F1 | Score-margin ridge rating (opponent- and home-adjusted, time-decayed) | Adjusts margin for schedule; uncertainty from ridge | scores |
| F2 | Pass/rush EPA ratings (offense/defense, matchup form) | Per-play efficiency is less noisy than points | team_game EPA sums/counts |
| F3 | Early-down EPA/success variants | Less game-script dependent | early-down columns |
| F4 | Explosive-play rates | Possible hidden signal; high variance | explosive counts |
| F5 | Sack rates (off/def) | Line / pass-rush proxy | sacks, dropbacks |
| F6 | Turnover and penalty rates | Probably luck; tested for regression to the mean | team_game |
| F7 | CPOE / air yards | QB and receiver quality (2006+) | air yards, CPOE |
| F8 | Context additions (bye, short week, primetime, week index, games played) | Known schedule effects | dim_game pre-game columns |
| F9 | Expected QB value difference | Starter quality swings points | qb_game history |
| F10 | QB uncertainty / mixture | Wider, better-calibrated predictions | expected-starter model |

Garbage-time (competitive-WP) versus full-game variants are chosen at the *rating level* in Step 4 (by margin
RMSE), not by classifier log loss, so they do not enter the family. Not added: weather, market anything,
depth-chart history before 2025.

## 8. Evaluation protocol

- Windows: tune and screen on 2009-2015; confirm on 2016-2021; validation 2022-2023 for at most three frozen
  candidates (hash-registered before the run); contaminated 2024-2025 not scored; 2026 informational only.
- Metrics: log loss (primary), Brier, accuracy, ECE, reliability, calibration slope/intercept; margin RMSE/MAE and
  Gaussian log-score. Season-by-season tables for every model. Paired cluster bootstrap by (season, week) on
  identical game sets; denominators and missing-feature subsets always reported.
- Multiple comparisons (R2): all K comparisons share the same bootstrap resamples. Report simultaneous 95%
  max-t intervals and Holm-adjusted one-sided bootstrap p-values. Screening pass: simultaneous lower bound > 0
  *and* >= 70% of tune-window seasons improved. Keep: also a positive point estimate on 2016-2021 and a
  Holm-adjusted p < 0.05 over the kept set there. Everything else is reported as "not demonstrated". The number of
  variants ever tried is logged.
- Power: the tune window (~1,800 games) can resolve roughly a 0.006 log-loss gain; validation cannot confirm a
  0.005 gain alone. Evidence tiers are labelled "dev-significant", "validation-consistent", "live-accumulating".
- Final model versus v0 uses the Phase 0 promotion rule (90% paired CI excludes zero, >= 70% of seasons).

## 9. Benchmarks

v0 (`v0_elo_logreg`, `v0_elo+qb_logreg`) frozen; market-only (`v0_market_logreg`) a separate benchmark that never
enters the model; v0-honest (D4) for apples-to-apples starter information; oracle-starter variant of the new model
as a diagnostic only.

## 10. Leakage controls

PregameData is the only reader; `research_table`, market tables and at-kickoff columns are refused in feature code
(AST test). Every consumed row passes `assert_known_by`. Shuffle/replay tests with negative and positive controls.
Elo parity with v0 under the v0 gameday rule. Incremental state equals from-scratch refit. Outcome-column and
market checks on every spec. Actual starters only as labels/oracle (R3).

## 11. Tests and verification

All 168 existing tests and `baseline verify` 28/28 must pass at every gate, plus: Elo parity, leakage controls,
incremental-equals-scratch, ratings recovery of a planted truth, starter-probability calibration, determinism of
prediction hashes, no-zero-fill / unavailable-is-not-healthy, issue-disposition tests, architecture tests (no CLI
imports, no write handle in scenarios), and the AST guards above.

## 12. Order and gates

| Step | Work | Gate |
|---|---|---|
| 0 | Save plan | this document |
| 1 | Availability module, gap report, D1 sensitivity | Reproduces section 4 numbers |
| 2 | Point-in-time builder, Elo parity, leakage tests | Parity to 1e-9 under the v0 rule; controls pass; 28/28 intact |
| 3 | Regression path, calibration, multiplicity utilities | Tests pass; multiplicity validated on synthetic data |
| 4 | Score and EPA ridge ratings; EPA-instrument research | Rating-level margin RMSE vs Elo on 2016-2021; no classifier look |
| 5 | Screening ladder on 2009-2015, confirmation on 2016-2021, v0-honest | Keep/drop table with adjusted inference |
| 6 | QB value, expected starter, oracle diagnostic | Starter probabilities calibrated |
| 7 | Freeze <= 3 candidates; validation 2022-2023; 2026 informational | Hash-registered before running |
| 8 | Prediction/observation contracts | Architecture tests |
| 9 | Docs, final verification, push branch | Everything green |

Steps 5 and 6 interact (F9/F10 are screened in Step 5 once Step 6 supplies them); the screening family is fixed in
Step 0 so the order of implementation does not change the number of comparisons.

## 13. Future-application support (contracts only)

Pure service functions return immutable, JSON-serialisable dataclasses; official predictions (`off-` ids) and
scenarios (`scn-` ids) have separate types and no shared write path; a scenario function has no handle to any
official store. Factor contributions are exact on the logit/margin scale for additive models. User-provided
observations carry source, entered-at, user-stated known-at, verification level and a computed (never
user-asserted) availability-at-cutoff; rows entered after a cutoff are excluded from strict backtests. A future
local assistant may only call service functions and write observations marked `llm_extracted` / `unverified`; it
never produces probabilities and never retrains.

## 14. Implementation clarifications recorded during Step 5 (before any family screening was run)

These record choices the approved plan left open. None changes a decision D1-D6 or requirement R1-R6; each is fixed here so it
cannot be tuned after seeing results.

1. **B0 clarification.** B0 = v0 schedule context (rest difference, neutral site, playoff, division game, point-in-time indoor share) + Elo
   difference, with no quarterback term. v0's `home_qb_changed` / `away_qb_changed` are computed from the ACTUAL starter (oracle information)
   and are dropped. A carry-forward expected starter never "changes", so it carries information only through the *value* of the quarterback
   expected to start; that enters via F9 and F10, not B0. (Section 7 describes B0 as including the carry-forward expected starter; this is the
   precise meaning.)
2. **Sequencing.** The screening family has K = 10 and is screened as a whole, once. F9 and F10 need the expected-starter model of Step 6,
   so `nflpred phase2 screen` refuses to run until all ten groups exist (`FamilyIncomplete`); no partial look at F1-F8 is taken. Step 5 therefore
   ends with the machinery, its tests, and a placebo run (real features, outcomes shuffled within season) rather than with the keep/drop table;
   the table is produced at the end of Step 6, as the plan's note after the step table anticipates.
3. **What enters a model.** Each rating family contributes its matchup `edge` (one number, in the statistic's units); F8 contributes its eight
   schedule columns. Exposure columns (`n_*`) stay in the frame for diagnostics but are not model inputs.
4. **No extra tuned knobs.** F3-F7 reuse the frozen ridge settings of the pass or rush EPA rating (pass-type recipes use the pass settings,
   rush-type the rush settings; turnover and penalty rates use the pass settings). Shrinkage depends only on the penalty relative to the weights
   (plays), not on the units of the rate, so one penalty means the same prior strength for every rate.
5. **Matched training rows and missing values.** Every model in the ladder trains on exactly the same rows. Missing values are median-imputed
   from the training rows only, with a missingness indicator for every feature that has missing values in the training rows (CPOE and air yards
   start in 2006; first-ever games have no ratings); nothing is zero-filled, and the share of evaluated games with missing group values is reported.
6. **Instrument-lookahead policy, made operational (R1).** A group tagged `instrument_lookahead_possible` (F2, F3, F7) is always labelled so. It may
   be called "demonstrated" only if the score-based group F1 is itself kept (passes screening and confirmation); a merely negative point estimate
   for F1 does not count, because noise produces one about a quarter of the time. Otherwise the report says: possibly contaminated by the
   retroactively regenerated instrument, not definitive evidence. The per-season era table is reported next to F1 for the same groups.
7. **Variants counter.** `experiments/phase2/variants_log.jsonl` appends every batch of variants scored (the Step 4 rating grids and confirm check
   are backfilled, marked `backfilled`); each screening report prints the cumulative total.
8. **Placebo and guard checks.** The suite is tested on a synthetic league with planted truth (signal groups pass and are kept; noise groups are
   not; an EPA-only signal is flagged as not corroborated), on shuffled-outcome placebos (nothing kept, synthetic and real features), and for window
   scope (only tune and confirm are ever authorised; validation, contaminated and live are unreachable from the suite).

## 15. Step 6 design (quarterback value and expected starter), recorded before any F9/F10 outcome was scored

The actual starting quarterback is not knowable at either cutoff, so it never reaches a feature (R3). It is read only as a label (the starter
model's training target and the calibration gate) and by the explicitly marked oracle diagnostic.

1. **Quarterback value (F9).** Per quarterback-game efficiency is adjusted net yards per dropback, `(pass yards - sack yards + 20 TD - 45 INT) /
   (attempts + sacks)`: counts and yards only, so F9/F10 carry no EPA-instrument tag. A value is the time-decayed (half-life 730 days, on the clock
   of when each result became available), shrunk average of that efficiency above the league average: `(S + 300 mu_novice) / (N + 300) - mu_league`.
   A quarterback never seen is valued at the novice mean (below the league mean). A game row with a missing field is dropped, never zero-filled; no
   history gives NaN. All constants are fixed, none is tuned.
2. **Expected starter.** For each team-game, c1 = starter of the team's latest game whose statistics were available at the cutoff (one game stale
   at the early cutoff after a Monday game), c2 = the latest different starter within 800 days. P(c1 starts) is an empirical-Bayes table over
   (injury category of c1, season opener, stale), fitted only on seasons completed before the target's season (a guard raises `LeakageError` if a
   training label was not yet known at the season's first cutoff). The injury category keeps four situations apart: Out/Doubtful (shrunk toward a
   structural 5%), Questionable, practice-flagged, listed healthy, **on a report that does not list him**, and **no usable report (`unknown`), which is
   never read as healthy**. If c1 does not start, the replacement is c2 with the empirically estimated rate, otherwise an unknown quarterback.
3. **Groups.** F9 `qb_expected_value`: `qb_exp_value_diff` (home minus away, mixture-expected value). F10 `qb_uncertainty`: probability each c1
   starts, standard deviation of value under the mixture, and the interaction `elo_diff x total variance`.
4. **Calibration gate (declared before running).** Final cutoff, tune and confirm windows: G1 log loss of P(c1 starts) below the earlier-seasons
   constant rate; G2 calibration slope in [0.8, 1.25]; G3 |mean predicted - observed| <= 0.01; G4 |mean(p1 + p2) - observed coverage| <= 0.015.
   Nothing in the starter model is tuned, so the confirm window is a check, not a second tuning set.
5. **Oracle diagnostic.** `oracle_qb_value_diff` (value of the ACTUAL starters) exists only inside a `diagnostic_only` ladder spec, is renamed
   `DIAGNOSTIC-oracle:...` in every record, and is never promotable.

### 15a. Step 6 gate result and the owner's decision

The calibration gate (section 15, item 4) was run once on the real data. **Tune window: pass (all four). Confirm window: fail on G3 only**: mean
P(c1 starts) 0.9002 against an observed 0.8884, a miss of 0.0118 against the 0.010 tolerance, mostly 2021 (predicted 0.893, observed 0.858);
G1 (log-loss gain 0.080 over the constant rate), G2 (slope 0.891) and G4 (coverage 0.9414 predicted, 0.9435 observed) passed. The tune-window bias
had the opposite sign (-0.009), so this reads as a drifting starter-retention rate that a table counted equally since 1999 follows slowly, not
as a one-directional defect. Nothing was changed to pass the gate.

The project owner decided to **record the miss and proceed** with the model and gate unchanged, on two conditions that are implemented as written:

1. One fixed structural probability floor/ceiling, `P_FLOOR = 0.005` (P(c1 starts) is kept in [0.005, 0.995]). It was added after seeing that nested
   shrinkage of an all-zero cell (Out/Doubtful: 74 of 74 did not start on confirm) produced probabilities near 3e-4. It is not tuned for score;
   re-running the gate after it moved the confirm mean from 0.9002 to 0.9003, the slope from 0.891 to 0.907, and left every gate verdict unchanged.
   `experiments/phase2/qb_calibration.md` is the post-floor report.
2. Every F9/F10 result is reported with this caveat: the starter model's mean was 1.2 points too high on the confirm window (gate G3 failed).

### 15b. Screening result (K = 10, run once, tune window only)

`nflpred phase2 screen` was run once on the real outcomes after all ten groups existed (report: `experiments/phase2/screening.md`). **No group passed
screening, so none was kept, the confirm window was never scored for any feature group, and every group is "not demonstrated".** The two closest:
F1_score_ridge (-0.0028 log loss, 6 of 7 seasons better, simultaneous upper bound +0.0002, Holm p 0.063, max-T p 0.043) and F9_qb_expected_value
(-0.0018, 6 of 7 seasons, simultaneous upper bound +0.0004, Holm p 0.088, max-T p 0.074). Their individual 95% intervals exclude zero ("naive pass"),
which is exactly the false comfort that requirement R2 warns about. F10 (starter uncertainty) made the margin model worse (+7.2 squared error).
No EPA-tagged group (F2, F3, F7) approached the threshold, so the instrument-lookahead question does not affect any conclusion. Cumulative variants
logged: 86 (72 rating-grid + 3 rating confirm + 11 screening). Caveat carried by F9/F10: starter-model mean was 1.2 points high on the confirm window (15a).
