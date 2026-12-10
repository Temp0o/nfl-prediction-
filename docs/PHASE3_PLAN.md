# Phase 3 plan: a reliable, consistent, honestly evaluated prediction engine (APPROVED)

Status: approved by the project owner with decisions D1-D6 and adjustments A1-A6 below (2026-12-10). No Phase 3 code, configuration
or data has been written or run. Implementation proceeds in the order of section 14 and stops at every gate.
Priority: actual predictive accuracy, calibration, data integrity and reproducibility, not additional features or complexity.
A null result is a valid outcome. Where a new model does not beat its baseline, the baseline is what the engine publishes, labelled as such.

Phase 3 is about **outputs and operational reliability**. It is not another feature hunt. The Phase 0 stop rule (docs/ARCHITECTURE.md:
"if Phases 2-3 together improve log loss by < ~0.005 over v0, reassess before adding complexity") is already effectively triggered
(B0 tune-window log loss 0.6213 against v0_elo 0.6211, difference -0.0001, CI -0.0034..+0.0032, Phase 2 report). Phase 3 therefore does not promise
lift. Its job is to make B0's outputs trustworthy and complete, and to find out honestly whether scores, totals, intervals and the one borderline
margin signal (F1) are worth publishing.

## 1. Approved decisions and adjustments

| # | Decision (as approved) | Where it lands |
|---|---|---|
| D1 | Scope: engine, outputs and evaluation. The team/player query layer and the FastAPI adapter are Phase 4. | sections 3, 15 |
| D2 | Multi-week-ahead targets are labelled projections (`games_ahead`), with no Elo roll-forward through unplayed games. | sections 5, 9 |
| D3 | Additive schema bump on the frozen `OfficialPrediction` (new optional fields, schema version, v1 ids still verify). | section 12 |
| D4 | F1 (score-margin ridge) is the single pre-declared margin candidate. | section 8 |
| D5 | Start a prospective prediction ledger for the remaining 2026 games. Logging only, no tuning. | section 9 |
| D6 | After the candidates are frozen, one descriptive report on 2024-2025, labelled contaminated, never used for selection. | section 10 |

| # | Adjustment from the owner | How it is met |
|---|---|---|
| A1 | Preserve and evaluate the relationship between margin and total, including residual correlation. No score intervals or joint score probabilities unless the joint distribution is supported. | Section 6: a joint (M, T) predictive distribution with an estimated residual covariance, diagnostics for linear and non-linear dependence, a joint release gate (J1-J4). Until it passes, score intervals and joint probabilities are withheld. |
| A2 | Evaluate score and total predictions against simple historical baselines with proper out-of-sample metrics. Report honestly if a model does not beat its baseline. | Section 7: pre-declared baselines, walk-forward metrics, a beat-the-baseline rule, and "publish the baseline" as the fallback. |
| A3 | The 2026 ledger distinguishes provisional from official predictions. Every entry records its real `issued_at`, `as_of`, `model_id` and `data_snapshot_id`. Never backdate. Never call a prediction official before its required cutoff. | Section 9: status is computed by code from the clock and the data, never chosen by the caller. |
| A4 | Define the seasons that train the model used for 2026 predictions. The tune window is not automatically the live window. Use only information available before `as_of`. | Section 5. |
| A5 | Compare Gaussian and empirical residual distributions on genuinely out-of-sample predictions. Prefer the simpler option unless the alternative shows a meaningful improvement. | Section 6.3: nested out-of-sample residual pools and a pre-declared adoption rule. |
| A6 | F1 stays the single candidate. It must pass the confirmation gate. Thresholds are not relaxed and the candidate is not changed after seeing results. | Section 8. |

Preserved without change: B0 and v0 (`src/*`, `baseline_v0.py`, `tests/golden/*`, `config/default.toml`), the Phase 1 tables and code, the Phase 2 frozen
ratings, the reserved-window rules (validation 2022-2023 unused, 2024-2025 contaminated, 2026 informational), and `main`. All work stays on
`claude/serene-gauss-rviang`. Nothing is merged or fast-forwarded into `main`, and no pull request is opened unless the owner asks.

## 2. What the audit established (read-only, 2026-12-10)

- **B0** = `elo_diff, rest_diff, neutral_site, is_playoff, div_game, indoor_prior` -> median imputation (+ indicator) -> standardisation -> logistic
  regression (C = 0.05); margin model `GaussianLinear(alpha = 10)` with a constant sigma of about 13.9. Walk-forward: train on every game of every season before the
  scored season (the feature frame starts in 1999, so the Elo burn-in seasons are included; ties are excluded for the classifier), refit once per season.
- **Mechanically**, `pit.build_frame` builds features for unplayed games (the whole league in about 0.3 s). `dim_game` has 272 games for 2026: 193 played and 79 unplayed
  (weeks 14-18). Week 14 has 15 games; the first final cutoff is 2026-12-13 16:30Z.
- **Silent failure A.** For targets more than one game ahead, Elo stays frozen at each team's last played game and `elo_*_stale` stays 0. Nothing says "this is a
  projection".
- **Silent failure B.** A feature that was never missing in training but is missing at prediction time is median-imputed with no indicator. A NaN `elo_diff` becomes an
  "average matchup" (p = 0.476 in a synthetic demonstration). A never-seen team silently starts at Elo 1500.
- **No provenance.** `OfficialPrediction` has `max_input_known_at` but no `issued_at`, `as_of`, `model_id` or `data_snapshot_id`. No fitted model is persisted. No `predict_official`
  implementation exists (`service.py` is a Protocol). There is no prediction ledger.
- **Outputs.** Implemented: win probability (research path), a constant-sigma margin. Not implemented: expected home/away scores, totals, intervals, joint distribution,
  margin-consistent win probability, observation-to-feature wiring.
- **Data.** `dim_game` (scores), `team_game` (points, EPA/success sums, explosive plays, sacks, CPOE and more), `qb_game` support totals and scores. Raw play-by-play has drive and pace fields
  that Phase 1 never reads (40 of 372 columns), so a drives table needs no new source. `temp` and `wind` in `dim_game` are game-day observations, not forecasts, and stay out of pregame
  features. Market lines sit in an isolated table, capture time unknown (probably closing, so an upper-bound benchmark).
- **Shape of the targets** (warm-up seasons 1999-2008 only, n = 2,646, never scored): corr(margin, total) = 0.014; corr(home points, away points) = -0.016; var(margin) ~ var(total) ~ 2 var(points);
  |margin| = 3 in 15.9% of games and 7 in 9.5%; overtime in 6.3%. These are descriptive hints that dependence is small. **They are not a licence to assume it** (A1).
- **Market versus constants** (tune window 2009-2015, n = 1,869, descriptive, no candidate involved): margin RMSE 13.71 for the market against 15.16 for a constant home edge and 15.36 for zero;
  total RMSE 13.30 for the market against 13.86 for the mean (the total's own sd is 13.87). The market beats a constant total by only 0.56 points, so totals are close to
  unpredictable and the expected outcome of a total model is "no demonstrated skill over the baseline". The market's margin error sd by total-line quartile (12.9, 14.9, 13.8, 13.4) is non-monotonic,
  so heteroskedasticity by total is not established.
- **Reserved data.** Phase 0 `baseline verify` scored the v0 models (including the market logistic regression) on 2022-2023 and 2024-2025 (`experiments/lockbox_access.jsonl`: 5 entries, all
  `pristine: false`). No Phase 2 or B0 model was scored on 2022-2023. 2024-2025 are contaminated. 2026 has no prospective ledger yet.

## 3. Scope

In scope: engine hardening (artifacts, provenance, input guard, projection flag, schema bump); the prospective ledger; a joint (margin, total) predictive distribution; score, total and
interval outputs *only where they earn publication*; the F1 candidate test; evaluation against B0 and, separately, against the market; reports and docs.

Out of scope (deferred or refused): the FastAPI adapter, the team/player query layer, dashboards, Ollama (Phase 4+); LightGBM, neural networks, bivariate Poisson and any new model class; market lines as model input (Phase 6);
weather forecasts and timestamped market snapshots (new sources); Elo roll-forward through unplayed games; in-season refitting; exact-score (integer) probability models; any further feature-family screening.

## 4. Non-negotiables

1. B0 stays frozen. `baseline verify` must stay 28/28 and the full test suite must pass at every gate. `src/*`, `baseline_v0.py`, `tests/golden/*`, `config/default.toml` and Phase 1 code and tables are not modified.
2. The market is a benchmark only. It never enters a model, a feature builder or a training path (AST test, section 13).
3. No evaluation uses a reserved window outside its rule: validation 2022-2023 only for at most three hash-registered frozen candidates, each once; 2024-2025 never for selection; nothing is tuned on 2026.
4. Every prediction carries its provenance (`issued_at`, `as_of`, `model_id`, `data_snapshot_id`). No silent imputation of an input the model never saw missing.
5. Official and scenario predictions stay architecturally separate (Phase 2 contract). A provisional prediction is neither.

## 5. Definitions: as_of, issued_at, status, and the live training window

**Times.** `issued_at` is the wall-clock UTC time at which the prediction was actually computed and written. It comes from the system clock at write time and cannot be set by a caller.
`as_of` is the information time the prediction represents: every input has `known_at <= as_of`. `data_snapshot_id` identifies the Phase 1 snapshot the features were built from, and the snapshot records when its data
fetch completed (field to be confirmed against the manifest format in S1). Always `as_of <= issued_at`.

**Status (computed by code, never chosen).**

- `provisional`: anything that is not official. This includes every multi-week-ahead projection (`games_ahead > 0` for either team), every prediction issued before the game's final cutoff, and every
  prediction whose snapshot was completed before the final cutoff.
- `official`: only if **all** hold: `issued_at >= final_cutoff_utc(game)` (kickoff - 90 min); `issued_at < kickoff_utc`; the snapshot's fetch completed at or after `final_cutoff_utc`
  (so everything known at the cutoff was in the data); `games_ahead = 0` for both teams; the input guard passed; the model artifact was created before `issued_at`. Official features are built at the game's
  final cutoff (`as_of = final_cutoff_utc`), exactly the B0 evaluation definition.
- A game has at most one official entry, and it is immutable. If no official entry is written between the final cutoff and kickoff, the game has no official prediction. Nothing is written for a game
  after its kickoff, and nothing is filled in afterwards ("missed window" is recorded, not repaired).

**Provisional features.** A new "as-of" builder mode sets the cutoff to `as_of` for every target (instead of the per-game `early`/`final` cutoffs). Property to test: with `as_of` equal to a game's final cutoff and
complete data, the as-of frame row equals the `final` frame row to 1e-12.

**`games_ahead`** (new, per team) counts that team's scheduled games before the target kickoff whose result does not exist at `as_of`. It is separate from the existing `elo_*_stale` (result exists but is not yet available
under the 36-hour rule). Elo is never rolled forward through unplayed games.

**Training windows (A4).**

| Purpose | Rule |
|---|---|
| Evaluation fits (walk-forward) | Train on seasons < S (every season since 1999, ties excluded for the classifier), predict S. Tune 2009-2015 and confirm 2016-2021 are the *scored* windows, not training limits. Validation candidates train on seasons < 2022 only. |
| **Live model for season Y (2026)** | The frozen B0 recipe fitted **once** on every game of seasons 1999 through Y-1 (2026: 1999-2025), ties excluded for the classifier. Hyper-parameters frozen (logistic C = 0.05, ridge alpha = 10, Elo constants, Phase 2 frozen rating constants). **Fixed for the whole season**: 2026 results update Elo and rating *state* only; there is no in-season refit (it would be a different, unevaluated model). |
| Information rule | A training row is used only if its `result_available_at < as_of` of the prediction. The artifact stores `train_seasons`, `train_n`, `max_train_known_at` and `data_snapshot_id`; fitting refuses any row with `season >= Y` or `result_available_at >= as_of`. |
| Historical replay for season S at `as_of` | Same rules with Y = S. |

Consequences, stated plainly. The live fit uses 2022-2025 as **ordinary training history**. This is training use, not evaluation use. Two guards keep the reserve meaningful: (1) the evaluation harness refuses to
score an artifact on any season listed in its `train_seasons`; (2) validation candidates are separate artifacts trained on seasons < 2022 only. A live artifact is never used to evaluate 2022-2025.
Considered and rejected: training the live model only through 2021 until validation is resolved. It would deploy a model unlike B0's definition and throw away four recent seasons. The owner can veto this definition before S1.
A promoted Phase 3 candidate gets its own live artifact with the same rule, only after the promotion decision.

## 6. Joint predictive distribution (A1, A5)

Targets: margin M = home - away; total T = home + away. Derived: H = (T + M) / 2 and A = (T - M) / 2, so H - A = M and H + A = T hold by construction. Those identities establish consistency of the **means**.
They do not establish a joint distribution. The distribution is therefore modelled jointly:

### 6.1 Structure

Predictive residual vector r = (M - mu_M, T - mu_T) with an **estimated covariance matrix** (variances and the off-diagonal), estimated only from out-of-sample residuals. Independence is never assumed; it is a
hypothesis the evaluation tests. Two families are compared (6.3):

- **G, bivariate Gaussian**: mean (mu_M, mu_T), covariance Sigma from the out-of-sample residual pool.
- **E, empirical paired residuals**: the pool's residual *pairs* (r_M, r_T) added to the means, which preserves any dependence in the data, linear or not, and the discreteness (key numbers) of the margin.

Win probability P(M > 0) + P(M = 0) / 2 is read from the margin marginal of the chosen family. A single scalar temperature on the win logit is allowed only if calibration demands it (slope outside [0.9, 1.1] on tune) and is
documented as a deviation. Implied H/A variance and covariance follow from Sigma: var(H) = (s_M^2 + s_T^2 + 2 c) / 4, cov(H, A) = (s_T^2 - s_M^2) / 4.

### 6.2 Dependence diagnostics (tune window first, then confirm)

- The residual correlation with a paired cluster-bootstrap CI, plus Spearman correlation.
- Non-linear checks: corr(|r_M|, r_T), corr(r_M^2, r_T), the sign of r_T given |r_M| large, residual variance by predicted-total tercile and by weeks-into-season.
- Independent check of the implied covariance: the observed corr(r_H, r_A) against the value implied by Sigma.

### 6.3 Gaussian versus empirical (A5), genuinely out of sample

For each scored season S, the means come from the walk-forward fit on seasons < S. The distribution parameters (Gaussian Sigma; empirical pool) come **only from out-of-sample residuals of seasons before S**. The residual of season s' < S is
that season's walk-forward prediction (fitted on seasons < s'), never an in-sample residual. The pool is expanding, from **2003** (the first season with at least four earlier training seasons) through S - 1, for both families on equal footing.
Warm-up seasons 2003-2008 are authorised as *residual-pool members only* (a new guard; they are never scored or reported as results). Candidates evaluated on validation use pools through 2021 only.

Scores: CRPS for margin and total (closed form for the Gaussian, sample form for the empirical pool), the **energy score** for the (M, T) pair, interval score and coverage at 50/80/90%, win-probability log loss and calibration slope, PIT histograms.
Evidence by season and with paired cluster bootstrap by (season, week).

**Adoption rule (pre-declared; default is the simpler Gaussian).** The empirical family is adopted only if, for the (M, T) energy score, on the tune window **and** on the confirm window: (a) mean relative reduction >= 1.0%;
(b) the 95% paired cluster-bootstrap CI of the difference excludes zero on confirm; (c) it improves in >= 70% of confirm seasons; (d) margin and total CRPS point estimates are not worse than the Gaussian's;
(e) its 50/80/90% coverage is no further from nominal than the Gaussian's. Otherwise: Gaussian. One family is used for all outputs. The choice is made on the tune window and re-checked on confirm; a failed re-check reverts to Gaussian.

### 6.4 Release gate for score intervals and joint probabilities (A1)

Marginal margin and total intervals, and single-line probabilities (spread cover, over/under), need only their own marginal calibration. **Intervals for H or A, joint region probabilities, and any event
involving both M and T (for example "home wins and the total goes over") are withheld** (`None` with a `withheld_reason`) until all of the following pass on tune **and** confirm:

- J1: marginal coverage of the derived H and A intervals at 50/80/90 within +-2 binomial standard errors of nominal, pooled, and within +-3 standard errors in every season.
- J2: joint-region coverage at 50/80/90 within the same tolerances (Gaussian: Mahalanobis regions, squared distance quantiles -2 ln(1 - p) for two degrees of freedom; empirical: regions from the pool's distance quantiles).
- J3: the dependence-preserving joint has an energy score no worse (point estimate) than the independent-marginals comparator, with the CI and the residual correlation reported whatever their values.
- J4: the implied cov(H, A) lies inside the bootstrap CI of the observed cov(r_H, r_A).

If a gate fails, the report says so and the outputs stay withheld. Integer score probabilities (exact scores, key-number joint events) are out of Phase 3 scope.

## 7. Score and total predictions against baselines (A2)

All comparisons are walk-forward, out of sample, on identical game sets, with fixed constants declared here before scoring.

| Target | Baselines (pre-declared) | Candidate |
|---|---|---|
| Margin M | Bm0 expanding mean of prior seasons' margins (constant home edge); Bm1 frozen B0 margin model | F1 (section 8) |
| Total T | Bt0 expanding mean of prior seasons' totals; Bt1 mean of the last 3 prior seasons; Bt2 naive team pace: Bt1 plus each team's prior-game average total this season, shrunk toward the league with n0 = 8 games | T1: offense/defense points ridge (the existing `offdef` kind, recipe `points`) giving expected home and away points, with M and T derived from the same ratings; T2 adds pace/drive features, only if the gate below is met |
| Home points H, away points A | Bh0/Ba0 expanding home/away means; Bh1 naive team averages (home team's average points scored and away team's average points allowed, shrunk n0 = 8, plus home edge) | H, A derived from the joint model |

- **Baseline to beat** per target is the one with the lowest tune-window walk-forward RMSE among its listed baselines. The selection happens on tune, so the comparison target is fixed before confirm.
- **T1 tuning** uses a pre-registered grid, same shape as the Phase 2 ratings grid (half-life 180/365/730 days x season carry 0.6/1.0 x penalty 2/6/18/54 = 24 configurations), with objective
  *tune-window walk-forward total RMSE*. The winner is written into `config/phase3.toml` in a commit before confirm is scored. Grid edges are not extended afterwards.
- **Metrics:** RMSE, MAE, Gaussian CRPS and (family-specific) CRPS for margin, total, H and A. Baselines get the same family and the same kind of out-of-sample residual pool, so the comparison is point forecast plus
  distribution on equal terms.
- **Beat-the-baseline rule** (the Phase 2 "keep" rule, unchanged): the point estimate of the paired difference favours the candidate on confirm; the Holm-adjusted one-sided paired-cluster-bootstrap p < 0.05 over the
  declared Phase 3 family; at least 70% of confirm seasons improved.
- **If the rule is not met:** the result is reported as "not demonstrated". The service publishes the baseline value with `evidence_tier = "baseline"`, never the unvalidated model's number. Withholding follows section 6.4.
- **T2 gate:** the drives/pace table (derived from the already-downloaded raw play-by-play; a Phase 1-style aggregation, no new source) is built only if T1 beats the best baseline on the tune window with a favourable
  point estimate and >= 70% of tune seasons improved. Otherwise T2 is dropped and totals are reported as "no demonstrated model skill".
- **Market, separately:** margin vs `spread_line`, total vs `total_line`, win probability vs the de-vigged moneyline, reported next to (not instead of) the B0 comparison. The market's capture time is unknown, so it is an upper-bound
  context benchmark, never a selection criterion.

## 8. The F1 candidate (A6, D4)

Specification, frozen by reference to Phase 2 (`config/phase2.toml [ratings.frozen.score_margin]`: half-life 180 days, season carry 1.0, penalty 2): the model **B0 + F1** adds the F1 score-margin ridge `edge` to B0's six features, for both
the classifier and the margin model. Nothing else changes: no re-tuned ratings, no new C or alpha, no extra variant. It is the **single** pre-declared margin candidate for Phase 3.

**Confirmation gate** (the Phase 2 "keep" rule and the Phase 0 consistency rule, applied once with a kept set of size one; thresholds are not changed, relaxed or reinterpreted):

1. Final cutoff, confirm window 2016-2021, pooled: the point estimate of the log-loss difference (B0 + F1 minus B0) is negative.
2. One-sided paired cluster-bootstrap p-value (Holm over the kept set of one) < 0.05, bootstrap n = 4000.
3. At least 70% of confirm seasons improved (with six seasons: at least five).
4. No-harm check on the margin model: confirm margin squared error and CRPS point estimates not worse than B0's.

**Pass** means eligibility to be one of at most three frozen candidates for validation. It does not promote anything. Promotion would additionally require the Phase 0 promotion rule on validation (90% paired CI excludes zero, >= 70% of seasons) and an owner decision.
**Fail** means F1 is dropped, reported "not demonstrated", and B0 stays the margin and win model.

Disclosures that will accompany the result:

- F1 **did not pass Phase 2 screening** (log loss -0.0028, 6/7 seasons, Holm p 0.063, simultaneous upper bound +0.0002). It reaches confirm by explicit owner decision, not by the Phase 2 rule.
- It was nominated after being the best of K = 10 on the tune window (winner's-curse risk), and the confirm window has already been used once at the rating level for the F1 *ratings* (margin squared error against Elo, -2.91, Holm p 0.039, 6/6
  seasons). The confirm window is therefore not pristine for the rating question. It has never been scored for B0 + F1 log loss.
- Cumulative variants logged so far: 86 (`experiments/phase2/variants_log.jsonl`); Phase 3 continues that counter.

## 9. The prospective ledger (A3, D5, D2)

Purpose: begin clean forward evidence. It is logging only: no tuning, selection or threshold ever depends on it. With 79 games left in 2026 it is too small to be statistical evidence; its first value is operational (proving the pipeline,
provenance and timing rules).

| Field | Meaning |
|---|---|
| `entry_hash`, `prev_hash` | Hash chain over the canonical JSON of each entry; tampering or deletion is detectable |
| `game_id`, `season`, `week`, `kickoff_utc`, `final_cutoff_utc` | The game and its timing |
| `status` | `provisional` or `official` (computed, section 5) |
| `issued_at` | Real system-clock UTC at write time |
| `as_of` | Information time; `as_of <= issued_at` |
| `model_id`, `model_name`, `train_seasons`, `code_commit` | The artifact content hash and what trained it |
| `data_snapshot_id`, `snapshot_completed_at` | The Phase 1 snapshot used |
| `feature_hash`, `games_ahead_home`, `games_ahead_away`, `projection`, `degraded`, `evidence_tier` | Inputs and honesty flags |
| `outputs` | B0 `p_home_win`, `margin_mean`, `margin_sd`; the historical-baseline total labelled `baseline_historical`; scores and score intervals withheld until section 6.4 passes |

Rules:

- **No backdating.** The CLI has no clock override. Tests use an injectable clock against a temporary ledger; entries made with a simulated clock cannot be written to the real ledger path.
- **Official only inside the window** [final cutoff, kickoff), with the full section 5 conditions. After kickoff nothing is written for that game. Missed windows stay missing.
- **Many provisional entries per game are allowed; at most one official entry.** Revision stability (how much predictions change between provisional and official) is analysed. Only official entries are ever scored, informationally.
- **Replays are not ledger entries.** Historical replays are written under `experiments/phase3/`, flagged `replay` with a simulated `as_of`.
- **Durability.** The ledger is a git-tracked append-only file (`experiments/ledger/predictions.jsonl`), and ledger commits are pushed so the commit time is independent evidence. The repository cannot make an unattended run happen:
  an official entry exists only if the command actually runs between the final cutoff and kickoff, by a person or by a scheduled task the owner authorises. Nothing in this plan promises official entries for any specific week.
- **Input guard** (closes silent failure B): a feature never missing in training but missing at prediction raises `MissingInputError` (no prediction, no ledger entry), and an unseen team raises. Features that were missing in training keep their indicator and
  are allowed. Nothing is silently imputed.

## 10. Evaluation methodology

| Window | Seasons | Phase 3 use |
|---|---|---|
| Warm-up | 1999-2008 | Elo burn-in; 2003-2008 also residual-pool members (6.3); never scored or reported as results |
| Tune | 2009-2015 | Diagnostics, baseline selection, T1 tuning, distribution-family choice, dependence study. Never the live training limit |
| Confirm | 2016-2021 | The F1 gate, the baseline-beating rule, the family re-check, the joint release gate. Used once per declared comparison |
| Validation | 2022-2023 | At most three hash-registered frozen candidates, each once, trained on seasons < 2022. Skipped entirely if no candidate passes confirm |
| Contaminated | 2024-2025 | One descriptive report after freeze (D6), logged in `lockbox_access.jsonl` as `pristine: false`, never for selection |
| Live | 2026+ | Informational ledger only; nothing is tuned |

- **Inference.** Paired cluster bootstrap by (season, week) on identical game sets; the simultaneous max-t interval and Holm adjustment over the declared Phase 3 family (K3, fixed in `config/phase3.toml` before any scoring); 95% level; 4000 resamples;
  season consistency threshold 0.70; denominators, missing-feature subsets and by-season tables always reported. The variants counter continues from 86.
- **Comparisons.** Every new model is compared with B0 (selection-relevant) and with the market (context), in separate columns and separate paragraphs. Candidate-versus-B0 and candidate-versus-market are never merged into one verdict.
- **Power.** Phase 2 measured that the tune window (~1,800 games) resolves roughly a 0.006 log-loss gain and that validation alone cannot confirm a 0.005 gain. The confirm window (six seasons, ~1,600 games) has comparable, slightly lower power, so
  a small true effect can fail the gate. That is a limit of the data, not a reason to relax the gate. Results are labelled with evidence tiers (`dev-significant`, `validation-consistent`, `live-accumulating`, `baseline`, `not_demonstrated`).

### Pre-registered constants (reviewable before S1; changing one after a result is seen is a protocol violation)

| Constant | Value |
|---|---|
| Baseline windows | expanding (Bt0/Bm0/Bh0/Ba0); last 3 seasons (Bt1); n0 = 8 games shrinkage (Bt2/Bh1) |
| Residual pool | out-of-sample only, expanding, from season 2003 through S - 1 |
| Empirical-family adoption | >= 1.0% energy-score reduction on tune and confirm, CI excludes 0 on confirm, >= 70% of seasons, no CRPS or coverage degradation |
| Coverage levels / tolerance | 50/80/90%; pooled +-2 binomial SE, per-season +-3 SE |
| Beat-the-baseline / F1 gate | positive point estimate; Holm p < 0.05; >= 70% of seasons; F1 also no worse on margin |
| T1 grid | 24 configurations, objective tune walk-forward total RMSE |
| Win-logit temperature | allowed only if tune calibration slope is outside [0.9, 1.1] (B0's Phase 2 slope was 1.06) |
| Bootstrap | n = 4000, level 0.95, clusters (season, week) |

## 11. Architecture

```
Phase 1 tables -> PregameData (only sanctioned reader) -> point-in-time builder
   modes: early | final (unchanged) | as_of (new)         -> FeatureFrame (+ games_ahead, input-guard metadata)
-> ModelArtifact (explicit JSON params; content-hash id; train_seasons; snapshot id)   [registry: experiments/models/]
-> engine: margin head + total head -> GamePredictiveDistribution (joint (M,T), Gaussian or empirical)
-> outputs: p_home_win, margin, total, H/A expectations (+ intervals when released) with status + provenance
-> ledger (append-only, hash-chained)             -> evaluation (walk-forward, residual pools, market reader isolated)
```

Library code never imports the CLI, prints or exits. The pure-function Phase 2 contract style continues: no database, no network, no FastAPI imports in `predictions/` (AST test).
Model artifacts are explicit JSON (coefficients, scaler, imputer medians, indicator columns), never pickle.

## 12. Files

Create:

| Path | Purpose |
|---|---|
| `config/phase3.toml` | Pre-registered constants (section 10), family K3, windows by reference, live-training rule, ledger settings. Committed before any scoring |
| `nflpred/predictions/artifact.py` | Fitted-model artifact, content-hash `model_id`, registry, refusal of rows violating section 5 |
| `nflpred/predictions/guard.py` | Input guard, `games_ahead`, status computation |
| `nflpred/predictions/engine.py` | `predict` implementation behind the existing Protocol; provisional/official issuance |
| `nflpred/predictions/ledger.py` | Append-only hash-chained ledger with the section 9 rules |
| `nflpred/models/joint.py` | Margin and total heads, `GamePredictiveDistribution` (Gaussian and empirical), identities, win/cover probabilities |
| `nflpred/evaluation/distribution.py` | CRPS, energy score, interval score, coverage, PIT, residual pools |
| `nflpred/evaluation/market.py` | Evaluation-only isolated market reader |
| `nflpred/evaluation/phase3_splits.py` | Window authorisation for Phase 3 (modelled on `phase2_splits.py`; adds the residual-pool authorisation and the contaminated-descriptive purpose; Phase 0/2 guards untouched) |
| `nflpred/evaluation/phase3_suite.py`, `cli_phase3.py` | Baselines, T1, F1 gate, joint gates, reports; `nflpred phase3 ...` and `nflpred predict ...` commands |
| `nflpred/features/drives.py`, Phase 1-style table | Only if the T2 gate is met |
| `experiments/phase3/`, `experiments/ledger/`, `experiments/models/`, `docs/PHASE3_REPORT.md` | Reports, ledger, artifacts |
| `tests/test_phase3_*.py` | Section 13 |

Modify (additively): `nflpred/predictions/types.py` (D3: new optional fields `issued_at`, `as_of`, `data_snapshot_id`, `model_id`, `status`, `games_ahead_*`, total/score/interval fields, `withheld_reason`, `schema_version`;
`status` replaces the constant `is_official`, provisional ids use the prefix `prv-`, v1 records default to official and still verify; `require_official` rejects provisional); `nflpred/predictions/service.py`; `nflpred/features/pit.py` (as-of mode and
`games_ahead`); `nflpred/cli.py` (register new groups); `docs/ARCHITECTURE.md` (stale phase table and stop-rule status, in S1).
Never modified: `src/*`, `baseline_v0.py`, `tests/golden/*`, `config/default.toml`, `config/phase2.toml` (read only), Phase 1 code and tables.

Dependencies: **none new.** `statistics.NormalDist` and `math.erf` cover Gaussian quantiles and CDFs; the energy score and sample CRPS are numpy. scipy stays an undeclared transitive dependency and is not imported.

## 13. Tests (each safety test has a negative control proving it would catch a real violation)

- Identities: H - A = M and H + A = T for all families; win probability monotone in M; intervals nest (50 within 80 within 90); quantiles monotone; implied H/A covariance matches Sigma.
- Joint distribution: synthetic data with planted correlation (0.0, +0.3, -0.3) is recovered and the independent comparator is rejected when it should be; planted non-linear dependence is caught by the diagnostics and kept by the empirical family.
- Metric correctness: CRPS against numerical integration; energy score against a brute-force estimate; coverage against a synthetic truth within binomial tolerance; residual pools contain no in-sample residual (planted test).
- Leakage and replay: scrambling post-cutoff data leaves predictions unchanged; a prediction from the full store at `as_of = t` equals one from a store truncated at `t`; as-of mode at a game's final cutoff reproduces the `final` frame row to 1e-12.
- Training window: the live fit refuses rows with `season >= Y` or `result_available_at >= as_of`; the evaluation harness refuses to score an artifact on any season in its `train_seasons`.
- Artifacts: a save/load round trip is bit-identical; the B0 artifact for season S reproduces the frozen walk-forward B0 probabilities exactly.
- Guard and projection: NaN in a never-missing feature and an unseen team raise; `games_ahead` correct for weeks 14-18 of the current snapshot; projections can never be official.
- Status and ledger: official is refused before the cutoff, at or after kickoff, with an early snapshot, or with `games_ahead > 0`; `as_of <= issued_at`; no clock override on the CLI; a simulated-clock entry cannot reach the real ledger; the hash chain
  detects edits, reordering and deletion; at most one official entry per game; nothing is written after kickoff.
- Isolation: AST test that no module under `nflpred/models`, `nflpred/features` or `nflpred/predictions` imports the market reader or reads market tables; no I/O, network, database or FastAPI imports in `predictions/`.
- Reserves: validation scoring requires a hash-registered frozen candidate list of at most three; contaminated and live scoring are unreachable except through the purposes in section 10; shuffled-outcome placebos show no skill for every Phase 3 candidate.
- Regression: all existing tests (396 at Phase 2 close) and `baseline verify` 28/28 at every gate; Phase 2 contract tests still pass with the schema bump.

## 14. Order and gates

| Step | Work | Gate |
|---|---|---|
| S0 | Save this plan with the decisions (this document) | Committed and pushed |
| S1 | `config/phase3.toml` (constants only); `ARCHITECTURE.md` refresh; artifact/registry, input guard, `games_ahead`, as-of builder mode, additive types; the live B0 artifact trained on 1999-2025 | **G1:** deterministic engine predicts all 79 unplayed 2026 games from the current snapshot with correct flags; round trip and replay tests pass; 28/28 intact |
| S2 | Ledger, `nflpred predict` commands, first **provisional** entries for the unplayed games | **G2:** owner reviews the entries and the official-eligibility rule before official issuance is enabled |
| S3 | `joint.py`: heads, distribution families, identities, synthetic tests | Identity and synthetic-recovery tests pass |
| S4 | Evaluation modules, residual pools, isolated market reader, placebos | Metric-correctness and placebo tests pass |
| S5 | **Tune window only:** baselines, T1 tuning, dependence study, Gaussian vs empirical, B0 margin RMSE, T2 gate | **G3:** owner reviews the tune report before any confirm scoring |
| S6 | Drives table (only if the T2 gate was met) | Phase 1 validation extended; otherwise skipped |
| S7 | **Confirm window, once per declared comparison:** F1 gate, baseline-beating rule, family re-check, joint release gate, B0 and market comparisons | **G4:** owner reviews pass/fail and the freeze list |
| S8 | Validation, at most three frozen candidates, once each | Skipped if nothing passes confirm; owner confirms the hash-registered list first |
| S9 | Contaminated descriptive report (D6), report, docs, final verification, push | Everything green; the report states plainly which outputs are published, withheld or baseline |

A failed test, a failed gate or a design question stops the work for an owner decision. Nothing is changed to make a gate pass.

## 15. Completion criteria

- **Engine.** `predict` returns a complete, provenance-stamped prediction for every unplayed game in the snapshot; runs are bit-reproducible from `model_id` and `data_snapshot_id`; a failed guard never yields a number.
- **Consistency.** All identities hold exactly. Withheld outputs are `None` with a reason, never zero-filled.
- **Quality on confirm.** Published win probabilities are within +0.002 log loss of B0 (non-inferiority); published margin and total intervals meet the section 6.4 coverage tolerances; every published model output has beaten its baseline under section 7,
  otherwise the baseline is published and labelled.
- **F1.** Passes the section 8 gate unchanged or is dropped and reported "not demonstrated".
- **Reserves and baselines.** B0 and legacy files unchanged; validation used at most once with at most three frozen candidates, or explicitly not used; 2024-2025 never used for selection; nothing tuned on 2026.
- **Ledger.** Every entry carries real `issued_at`, `as_of`, `model_id` and `data_snapshot_id`; no official entry exists outside its window; no backfill; ledger commits pushed.
- **Honest reporting.** The report restates the stop-rule outcome, reports B0-relative and market-relative results separately, and says which outputs are published, withheld or baseline.

## 16. Risks and expected outcomes

- Totals are close to unpredictable (the market beats a constant by 0.56 points). The most likely outcome is "baseline total published, no demonstrated model skill". That is an acceptable result.
- F1 failed Phase 2 screening and is a post-hoc nomination; failing the confirmation gate is a plausible, acceptable outcome.
- The joint gate may fail, leaving score intervals withheld while margin and total intervals are published.
- The ledger needs a process to run inside the final-cutoff window; the container is ephemeral, so entries must be committed and pushed. The first final cutoff is 2026-12-13 16:30Z; official entries for week 14 exist only if S1-S2 are complete and the command runs in that window.
- The market capture time is unknown, so every market comparison is an upper-bound benchmark.
