# Phase 3 plan: a reliable, consistent, honestly evaluated prediction engine (APPROVED)

Status: approved by the project owner with decisions D1-D6 and adjustments A1-A6 below (2026-12-10). **Amended the same day after owner review**:
the F1 confirmation gate is withdrawn because the confirm window is contaminated for F1 (section 8), and the input-provenance requirements are
strengthened (section 9). Step S1 is authorised. **S2 and any scoring of a reserved or confirm window are held** until the owner approves
this amendment (decisions D7 and D8 below). Implementation proceeds in the order of section 14 and stops at every gate.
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
| D4 | F1 (score-margin ridge) is the single pre-declared margin candidate. (Revised: its confirmation window is contaminated; it proceeds as a frozen shadow model, D7.) | section 8 |
| D5 | Start a prospective prediction ledger for the remaining 2026 games. Logging only, no tuning. | section 9 |
| D6 | After the candidates are frozen, one descriptive report on 2024-2025, labelled contaminated, never used for selection. | section 10 |

| # | Adjustment from the owner | How it is met |
|---|---|---|
| A1 | Preserve and evaluate the relationship between margin and total, including residual correlation. No score intervals or joint score probabilities unless the joint distribution is supported. | Section 6: a joint (M, T) predictive distribution with an estimated residual covariance, diagnostics for linear and non-linear dependence, a joint release gate (J1-J4). Until it passes, score intervals and joint probabilities are withheld. |
| A2 | Evaluate score and total predictions against simple historical baselines with proper out-of-sample metrics. Report honestly if a model does not beat its baseline. | Section 7: pre-declared baselines, walk-forward metrics, a beat-the-baseline rule, and "publish the baseline" as the fallback. |
| A3 | The 2026 ledger distinguishes provisional from official predictions. Every entry records its real `issued_at`, `as_of`, `model_id` and `data_snapshot_id`. Never backdate. Never call a prediction official before its required cutoff. | Section 9: status is computed by code from the clock and the data, never chosen by the caller. |
| A4 | Define the seasons that train the model used for 2026 predictions. The tune window is not automatically the live window. Use only information available before `as_of`. | Section 5. |
| A5 | Compare Gaussian and empirical residual distributions on genuinely out-of-sample predictions. Prefer the simpler option unless the alternative shows a meaningful improvement. | Section 6.3: nested out-of-sample residual pools and a pre-declared adoption rule. |
| A6 | F1 stays the single candidate. It must pass the confirmation gate. Thresholds are not relaxed and the candidate is not changed after seeing results. | Section 8. **Revised:** the window-use register (8.1) shows 2016-2021 was already used for F1's rating and informed its nomination, so it cannot be an independent confirmation. The gate thresholds are unchanged and are applied at a pre-declared forward horizon instead (8.6). |

| # | Decision pending owner approval (raised in the 2026-12-10 review) | Where it lands |
|---|---|---|
| D7 | F1 path. Recommended: Option A (no Phase 3 test; frozen shadow model judged on post-freeze games only). Option B (one-shot backcast on 2005-2008) needs a waiver of "warm-up never scored" for those four seasons. | section 8.5-8.6 |
| D8 | The input-provenance rules P1-P8, the closed availability-basis registry, the schedule witness, and the in-ledger input extract. | section 9.1 |

| # | Decision from the G2 review (2026-12-10) | Where it lands |
|---|---|---|
| D9 | **Option B (approved).** Unchanged-source confirmations are recorded as a separate, additive Phase 1 change (`_source_checks.jsonl`). A successful source check and historical record availability stay distinct: an unchanged confirmation or an `initial_load` copy is never proof of a historical `known_at`. | sections 5, 9.1, 12 |
| D10 | `official_enabled = false` stays until the owner enables it. | section 9.2, `config/serving.toml` |
| D11 | (Implementation consequence of D9-B, disclosed for review.) Window snapshots: because Phase 1 snapshots are content-addressed, a quiet sweep re-yields the old snapshot with its old creation time. `nflpred predict window-snapshot` snapshots the unchanged validated tables plus one stamp file, so each window gets a new snapshot completed after its sweep. Phase 1 code and tables are untouched. | section 9.2, `serving/window.py` |
| D12 | **Estimated availability is usable only with a proven upper bound (approved 2026-12-11).** A record whose game end is only estimated (`rule_event_lag_estimated`) may reach a prediction only if a conservative upper bound on its availability (latest possible kickoff + 24 h cap on the game + the 36 h lag) is strictly before `as_of`; the estimated point time alone is never enough. If the bound is not before `as_of` or cannot be computed, the affected prediction, provisional or official, is **withheld**. Estimated provenance stays explicitly identifiable (version 2 input extract: per-use record ids, count, latest bound, binding game). Constants in `config/phase3.toml [availability.estimated]`. | section 9.1 P2, status rule O13 |
| D13 | **Persistent missed-window record (approved 2026-12-11).** When a game kicks off with no official entry, the role's ledger holds a `window_closed` entry (real clock only, only after kickoff, hash-chained, not a prediction). After it exists the ledger refuses every later entry for that game and kickoff. The audit re-derives it, reports unrecorded windows (warning while issuance is held, error once enabled) and tests tampering. **Scope amended by D15 (2026-12-14): the record is for genuinely missed production windows only; it is never written for a window intentionally held by D10.** The G2c behaviour that recorded a closure with the reason `official_issuance_held` is withdrawn; the code of G2d implements D15 (section 9.2). | section 9.2, write rule W8, audit rule A1 |
| D14 | **Automation: proposal first (approved 2026-12-11).** The refresh and issuance process will run unattended on the owner's home server with per-game cutoff handling, validation, failure notifications and fail-closed behaviour. No unattended issuer is implemented; `docs/PHASE3_AUTOMATION.md` proposes the architecture and safeguards for review. `official_enabled = false` until the automated process has been reviewed and tested. **Decisions of 2026-12-14:** notifications ntfy + email; external hosted dead-man's switch; systemd timer under a dedicated account; push-only live branch plus nightly off-machine backup; initial timing values accepted subject to fault-injection testing; no scheduled provisional refresh initially; two-week rollout stages; **manual supervision during the initial rollout, no unattended 24/7 operation assumed**. Recorded in `docs/PHASE3_AUTOMATION.md` section 11. Nothing is implemented. | `docs/PHASE3_AUTOMATION.md` |
| D15 | **Held windows are not missed windows (approved 2026-12-14).** While `official_enabled = false` every official window passes by decision (D10): these are *held* windows, an intended outcome, not a production failure. They get **no** `window_closed` record, no missed-window alert and no entry in any miss count. Missed-window recording (D13) begins only after the automation has been reviewed and tested, official issuance has been enabled by the owner and the live rollout has started, and then only for **expected production windows**: games the system was actually expected to issue an official entry for. Real closures were not run for Thursday's game or any upcoming game, and the existing provisional entries and both ledgers stay unchanged. The documentation keeps the two cases apart (G2c docs), and **the code was changed to match in G2d (implemented 2026-12-14, owner-approved with six requirements: closure refused while held, held reported as held, hash-chained rollout marker, historical held windows never become missed, only explicitly armed slates are expected, tests)**. No rollout date is set, `official_enabled` stays `false` and nothing was run against the real ledgers. | section 9.2, `docs/PHASE3_AUTOMATION.md` section 0 |
| D16 | **Commitment semantics, disarm under the hold, armed-only issuance (approved 2026-12-14, after review of the G2d code).** (1) **Once a slate's cutoff has passed, an armed window stays expected**: a pause of issuance never erases it retroactively, and no `rollout_halted` mechanism is built for now. (2) **Required improvement, implemented:** `arm-slate --disarm` is allowed while `official_enabled = false`, provided it is recorded strictly before the slate's earliest final cutoff; **new arming stays refused while issuance is held**. All hash-chain, audit and cross-ledger protections are unchanged. (3) **Confirmed: official predictions are issued only for explicitly armed games during the supervised rollout** (the stricter rule). (4) **Carried to the future production-readiness review, not resolved here:** cross-ledger writes are not atomic (the two roles are written one after the other under separate locks), and there are no off-machine chain-head anchors (D14), so a forger who recomputes a whole chain is detectable only against git history. | section 9.2, rule W11, `experiments/phase3/s2/g2d_report.md` |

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
interval outputs *only where they earn publication*; the F1 shadow model (section 8); evaluation against B0 and, separately, against the market; reports and docs.

Out of scope (deferred or refused): the FastAPI adapter, the team/player query layer, dashboards, Ollama (Phase 4+); LightGBM, neural networks, bivariate Poisson and any new model class; market lines as model input (Phase 6);
weather forecasts and timestamped market snapshots (new sources); Elo roll-forward through unplayed games; in-season refitting; exact-score (integer) probability models; any further feature-family screening.

## 4. Non-negotiables

1. B0 stays frozen. `baseline verify` must stay 28/28 and the full test suite must pass at every gate. `src/*`, `baseline_v0.py`, `tests/golden/*`, `config/default.toml` and Phase 1 code and tables are not modified.
2. The market is a benchmark only. It never enters a model, a feature builder or a training path (AST test, section 13).
3. No evaluation uses a reserved window outside its rule: validation 2022-2023 only for at most three hash-registered frozen candidates, each once; 2024-2025 never for selection; nothing is tuned on 2026.
4. Every prediction carries its provenance (`issued_at`, `as_of`, `model_id`, `data_snapshot_id`). No silent imputation of an input the model never saw missing.
5. Official and scenario predictions stay architecturally separate (Phase 2 contract). A provisional prediction is neither.

## 5. Definitions: times, status, and the live training window

**Times.**

- `issued_at`: the wall-clock UTC time at which the prediction was actually computed and written. It comes from the system clock at write time and cannot be set by a caller.
- `snapshot_created_at`: the creation time recorded in the Phase 1 snapshot manifest (`experiments/snapshots/<id>.json`, field `created_at`) that the features were built from. It is read from the stored manifest, never supplied by a caller.
- `data_horizon` (amended by D9-B, 2026-12-10): the EARLIEST per-source verification time among the raw files the snapshot was built from: every raw source was verified current at or after it. A source is verified by a download, by a re-download of identical bytes, or by a later successful unchanged-check made with the strong method (a matching ETag) against the very copy in the snapshot, no later than the snapshot's creation (`_source_checks.jsonl`, written by `nflpred data update`). It is a **minimum**, not the latest fetch: a partial refresh cannot vouch for sources that were not checked. It bounds what the data can *contain*. It is **not evidence of when any record first became available**: a successful source check, an unchanged confirmation and the first copy of a file (`fetch_kind = initial_load`) say nothing about when any row first existed, and no code path turns them into a `known_at`. Snapshots frozen before D9-B carry a version 1 horizon file (the latest fetch); they stay readable, are labelled `latest_fetch`, and can never back an official entry.
  (`fetch_kind = initial_load`) carries a fetch time that says nothing about when its rows first existed (section 9.1).
- `as_of`: the information time the prediction represents. Every record that reached a feature has an allowed availability basis and `known_at < as_of`. Provisional: `as_of = data_horizon` (the data are complete through the horizon).
  Official: `as_of = final_cutoff_utc` of the game.
- Invariants, checked in code and again by the audit command: `as_of <= issued_at`; `snapshot_created_at <= issued_at`; for provisional entries `as_of <= data_horizon`.

**Status (computed by code, never chosen by the caller).**

- `provisional`: anything that is not official. This includes every multi-week-ahead projection (`games_ahead > 0` for either team), every prediction issued before the game's final cutoff, every prediction whose data horizon is earlier
  than the final cutoff, and every prediction that fails any official condition below. A provisional entry is never upgraded afterwards.
- `official`: only if **all** hold:
  1. `issued_at >= final_cutoff_utc`, where the final cutoff (kickoff - 90 min) is computed from the **witnessed** kickoff (section 9.1, P5);
  2. `issued_at < kickoff_utc`;
  3. `data_horizon >= final_cutoff_utc` (the data had the chance to contain everything known by the cutoff), and the horizon is a version 2 one, i.e. every source was verified current at or after the cutoff (D9-B);
  4. `snapshot_created_at <= issued_at`, verified against the stored manifest;
  5. every record that reached a feature satisfies the provenance rules P2-P4 (allowed basis, `known_at < as_of`);
  6. the schedule facts used are witnessed (P5);
  7. `games_ahead = 0` for both teams;
  8. the input guard passed;
  9. the model artifact was created before `issued_at`.
  Official features are built at the game's final cutoff (`as_of = final_cutoff_utc`), exactly the B0 evaluation definition. Data fetched after the cutoff may be present in the snapshot; it cannot reach the prediction (section 9.1, P5).
- A game has at most one official entry per role, and it is immutable. If no official entry is written between the final cutoff and kickoff, the game has no official prediction. Nothing is written for a game after its kickoff, and nothing
  is filled in afterwards ("missed window" is recorded, not repaired): when a game that was *expected* to receive an official entry kicks off without one, the ledger records a `window_closed` entry (D13, scope per D15), after which nothing more can be written for that game and kickoff. A window that passes while issuance is deliberately held (D10) is a *held* window, not a missed one, and is not recorded as a miss.

**Provisional features.** A new "as-of" builder mode sets the cutoff to `as_of` for every target that has not kicked off (instead of the per-game `early`/`final` cutoffs). Property to test: with `as_of` equal to a game's final cutoff and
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
Considered and rejected: training the live model only through 2021 until validation is resolved. It would deploy a model unlike B0's definition and throw away four recent seasons.
A promoted Phase 3 candidate gets its own live artifact with the same rule, only after the promotion decision.

## 6. Joint predictive distribution (A1, A5)

Targets: margin M = home - away; total T = home + away. Derived: H = (T + M) / 2 and A = (T - M) / 2, so H - A = M and H + A = T hold by construction. Those identities establish consistency of the **means**.
They do not establish a joint distribution. The distribution is therefore modelled jointly:

### 6.1 Structure

Predictive residual vector r = (M - mu_M, T - mu_T) with an **estimated covariance matrix** (variances and the off-diagonal), estimated only from out-of-sample residuals. Independence is never assumed; it is a
hypothesis the evaluation tests. Two families are compared (6.3):

- **G, bivariate Gaussian**: mean (mu_M, mu_T), covariance Sigma from the out-of-sample residual pool.
- **E, empirical paired residuals**: the pool's residual *pairs* (r_M, r_T) added to the means, which preserves any dependence in the data, linear or not (the key-number discreteness claim is withdrawn: see 7.1 item 12).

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
| Margin M | Bm0 expanding mean of prior seasons' margins (constant home edge); Bm1 frozen B0 margin model | none confirmed; F1 is a frozen shadow model (section 8) |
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

### 7.1 Definitions pre-declared at S3 (2026-12-14, before any Phase 3 model, baseline or distribution was scored on any window)

The plan left several readings open. They are fixed here and in `config/phase3.toml` (`[definitions]`, `[joint]`, `[t1]`, `[baselines.definitions]`, `[energy_score]`, `[placebo]`) in the commit that precedes any tune-window scoring. Where there was a choice the most literal reading of sections 6-7 was taken. Changing any item after a result has been seen is a protocol violation; the G3 report lists them so the owner can overrule one before the confirm window is touched.

1. **Joint means.** The margin mean is B0's (the frozen ridge margin head, trained on seasons before the scored season): no margin candidate is confirmed (section 7 table). The total mean is T1, or the declared best baseline if T1 does not beat it. H = (T + M) / 2 and A = (T - M) / 2. T1 also implies its own margin (H - A); that is reported as a diagnostic and is not in K3.
2. **T1 readout.** Direct: H = mu + eta + o[home] + d[away], A = mu - eta + o[away] + d[home] (eta is 0 at a neutral site), T = H + A, from the existing points ridge (`fit_offdef`, recipe `points`, weight 1). No linear layer is placed on top, so the 24-configuration grid is the only tuned knob. `ratings_table` is not changed (F1 and B0 parity depend on its columns); the expected-points readout is a new function.
3. **Baseline formulas** are in `[baselines.definitions]`: Bm0/Bt0/Bh0/Ba0 expanding means from 1999; Bt1 trailing three seasons; Bt2 and Bh1 add shrunk (n / (n + 8)) team deviations built only from games whose scores were available strictly before the target's cutoff (so the 36-hour rule applies to Thursday games), summing the two teams' deviations.
4. **Gaussian location.** The Gaussian family is centred at mu plus the pool's mean residual, with the pool's covariance (ddof = 1), so both families share the pool's first moment and the energy-score comparison is not decided by a bias term.
5. **Win probability.** Integer-lattice continuity correction, identical for both families: P(M* >= 0.5) + 0.5 P(-0.5 <= M* < 0.5), with M* = mu_M + r_M continuous. For the Gaussian this is exactly `margin_to_win_prob`. Single-line probabilities use P(M* > line), pushes ignored.
6. **Energy score.** Euclidean norm in points on (M, T). The Gaussian estimator uses 64000 antithetic, whitened common-random-number draws (seed 20261214) for E||X - y|| and the EXACT value of E||X - X'|| (X - X' is N(0, 2 Sigma); polar form, periodic trapezoid rule; computed once per distribution); the empirical family uses exact V-statistics over the pool. Amended twice before any scoring, after synthetic-data measurements: 4000 draws gave a 0.08% Monte Carlo error (max 0.18%); plain draws with an unbiased U-statistic pair term had a pair-term standard deviation of 0.45% of the score; the final estimator has a seed-to-seed standard deviation of 0.03-0.05% (Gaussian and t5 truths, 20 seeds). Tests assert the Monte Carlo error is below 0.1% of the score, against the 1.0% adoption threshold.
7. **Joint region for the empirical family** (J2): Mahalanobis distance of the pool's residual pairs to the pool mean under the pool covariance; the region at level p is {d <= the p-quantile of those distances}.
8. **Totals and scores placebo.** The (home score, away score) pair is permuted within each season, so M and T move together (the Phase 2 placebo shuffled only the margin); see item 17 for what is rebuilt from the permuted results.
9. **Data scope.** All tune-window (S5) work loads data through 2015 only, so no confirm-window data can reach any feature, rating or pool by construction. Warm-up seasons 2003-2008 enter only as residual-pool members through a dedicated authorisation purpose (section 6.3) and are never scored or reported as results.
10. **Independent-marginals comparator (J3).** Declared in `config/phase3.toml [independent_comparator]` before any scoring: the comparator keeps both marginals and removes only the dependence. Gaussian: the pool covariance's diagonal. Empirical: the exact product of the pool's two marginals (every r_M with every r_T), not a single permuted copy (which would carry a spurious sample correlation of about +-0.025).
11. **Clarifications.** Single-line probabilities treat the forecast as continuous and give a push zero probability (no renormalisation); joint events use strict inequalities with no lattice correction; both are outside K3. Bh1 and Ba1 use a team's points over all its available games of the season (home and away). `total_mean_rule`: T1 supplies the joint model's total mean only if its tune RMSE is below the best baseline's (a point estimate), decided on tune and never revisited once a confirm number exists. The Gaussian joint-tail quadrature refuses |rho| > 0.95.
12. **What the empirical family does and does not preserve.** It preserves the shape of the residual distribution and dependence of any form. It does NOT reproduce the clumping of margins on key numbers (3, 7, ...): residuals are taken around a continuous mean, which smooths the lattice (measured on synthetic data: the empirical probabilities of the one-point bins around 2, 3 and 4 are equal to within noise, 0.033 to 0.034, although 3 has twice the observed frequency). Section 6.1's phrase about preserving the key numbers is withdrawn; no key-number advantage should be expected in the energy-score comparison.
13. **Release gate in code.** `models/joint.py` withholds, before the gate, every interval, quantile, cdf and tail probability of H or A, every joint probability and region, and joint draws (point forecasts of H and A are not withheld); the evaluation layer builds a released distribution only to score J1-J4. Family objects are the layer below the gate.
14. **T1 selection disclosure.** The T1 configuration is selected on the tune seasons (24 configurations). The warm-up residual pool and every tune-window comparison involving T1 therefore carry a mild selection optimism; the confirm window is the clean test. The G3 report says so next to every T1 number.
15. **Measured out-of-sample guard (S4 review).** A residual enters a pool only if every result behind its forecast was available strictly before the game's cutoff, and this is MEASURED, not declared: the B0 walk records the latest availability time of the results in its fitting set, T1 records the latest availability time of the observations it used, the baselines record the latest availability time of the scores behind each baseline; the residual table stores the maximum over the heads feeding the forecast (`train_max_known_ns`) beside the game's cutoff (`cutoff_ns`) and refuses a table with any residual at or after its cutoff, a missing or non-finite value, a duplicated game, or a season that is in neither the warm-up pool authorisation nor the scoring authorisation.
16. **Window authoriser hardening (S4 review).** The window-use log (8.7) is hash-chained, read and written under an exclusive file lock, and checked against the committed version in git; the gates are read from `config/phase3.toml` on disk (a modified in-memory object is refused) and the confirm, validation and contaminated windows additionally need the gate file tracked and unmodified in git, so opening one is an auditable commit. A scoring token is a `Phase3Scored` that carries its window and, for confirm and validation, the one comparison (and candidates) it was issued for, SEALED by an HMAC under a per-process secret over every such field and the hash of its log line (authoriser v2): `dataclasses.replace`, `copy` plus `object.__setattr__` or direct construction fail the seal, and an architecture test bans naming the seal, the mint or any way to alter or clone a token outside the splits modules, attribute calls included. The Phase 3 consumers (residual table, market reader) accept nothing else, and every consumer is told the comparison (and candidate) by its caller and checks the token against that, never against itself. Carry-forward, unchanged by Phase 3: Phase 2's own commands (`phase2 confirm-ratings`, `screen`, `qb-calibration`) still mint Phase 0/2 tokens for 2016-2021 outside this log, with no gate; no Phase 3 code accepts those tokens, and an architecture test pins the complete list of modules that can mint any token. So `g3_cleared = false` closes confirm against the Phase 3 authoriser, NOT against those commands (the Phase 2 evaluation modules, `phase2_splits` among them, are frozen by owner instruction; a guard in `cli_phase2.py`, which is not frozen, is offered to the owner as G3 report decision 5). **Second independent review (2026-12-15), added before G3:** (a) a protected window also requires a named branch (a detached HEAD is refused) and a log that extends the log at every local branch, remote-tracking ref and tag, so checking out an older commit or a throwaway branch cannot re-open a use that is recorded on another ref; the 'once' is still per repository and its refs, so a fresh clone of history in which an unpushed use is missing does not know about it; (b) `config/phase2.toml` (the window definitions) is compared with the file on disk and, for protected windows, must be committed, so a modified `Phase2Cfg` is refused; (c) the live seasons are refused outright (they are never scored through this authoriser); (d) every read of a sealed field of a token re-verifies the seal, so an altered token is refused at every engine, not only at the two consumers that check it explicitly. **What the seal and the tests do not do:** the HMAC key is a secret of the running process, so the seal catches accidental alteration (`replace`, copy, hand-built tokens) but code in the same process can read the key and mint a token; the architecture tests that ban naming the seal, the mint or token alteration are static name scans, not a boundary. READING is not guarded, only scoring: `load_inputs` reads the whole Phase 1 tables (every season's scores) into memory and the tune study cuts them at the last tune season immediately afterwards, then refuses to run if any input reaches past it; the walk-forward and placebo helpers take no token. These are conventions plus checks, stated so that nothing here is read as stronger than it is.
17. **Placebos are rebuilt, not re-labelled (S4 review).** The totals placebo permutes the (home score, away score) pairs of the HISTORY and rebuilds the T1 ratings, the baselines and the outcomes from the permuted results; the margin placebo refits B0 on permuted labels (the constant baseline is invariant under a within-season permutation). 200 permutations each (`[placebo]`). **Reading rule (found by the S4 driver test, before any real number existed; sharpened after the independent review of the first S5 report, before any confirm scoring):** the margin placebo's null is at or below zero (a constant is optimal when nothing predicts the result), but the totals placebo's null is NOT zero: on shuffled results a more heavily regularised head beats a baseline that carries team noise, and the best of 24 configurations beats a fixed baseline by chance. Two totals nulls are therefore read from each permutation (one rebuild): the winner against each baseline with the components fixed, and the same comparison with the configuration (among the 24) and the baseline (among Bt0/Bt1/Bt2) RE-SELECTED inside the permutation, which matches how the real winner was found. A real gain is read against these distributions: a gain inside them is explained by regularisation and selection, a gain beyond them is not; the first report's sentence that a gain at or below the fixed-component placebo is 'explained by regularisation alone, never by team information' overstated what a fixed-component null shows and is withdrawn. The placebos are reference distributions and leak checks, not significance tests (200 permutations resolve a share only to 1/200; permutations are not exchangeable in every respect). The diagnostics added at the same time (the winner against every total baseline, per-season gains with a Student-t interval over seasons, leave-one-season-out and forward-chained selection, grid-flatness counts, the share of placebos passing the T2 gate, the calibration-slope interval, the PIT chi-square) re-use the real-data forecasts the study had already produced, change no selection, gate or number, and add no variant; the placebo rows are recomputed (every configuration and baseline rebuilt on each of 200 PERMUTED histories), which are not variants on real data. Both nulls are worlds with no team signal, so neither isolates the increment of one head that carries team information (T1) over another that also does (Bt2); the re-selection null matches the selection PROCEDURE, not the data. The season-held-out selection and the re-selection placebo pick by MSE rounded to 9 decimals with ties to the earlier-listed configuration, not by the pre-declared tie rule of `[t1] objective` (RMSE to 6 decimals, then larger lambda, then longer half-life); the real winner is 0.0002 RMSE ahead, so no pick changes.
18. **Energy-score estimator (S4 review, before any scoring).** See item 6: exact Gaussian pair term and antithetic, whitened draws, 64000 of them, after measuring that the first estimator's pair-term noise (SD 0.45% of the score) was not small enough against the 1.0% adoption threshold.

## 8. The F1 candidate: window-use register, contamination finding and the honest alternative (A6, D4; revised after owner review 2026-12-10)

The first version of this section proposed a confirmation gate for F1 on 2016-2021. The owner asked for the exact history of that window for F1. This is the answer, and it removes the gate.

### 8.1 Register of everything run on 2016-2021 so far

| # | What was run | Reference | Result inspected? | Involves F1? |
|---|---|---|---|---|
| W1 | **Rating-level confirmation check**: the three frozen rating specifications (`pass_epa`, `rush_epa`, `score_margin`, the last being F1's rating) against Elo, one rating at a time (`margin ~ edge`, `GaussianLinear(1.0)`, walk-forward), via `nflpred phase2 confirm-ratings` | Commit `f2ef9db` (2026-12-10 03:00:37Z); report `experiments/phase2/rating_confirm.md`; Phase 2 config hash `7ae015e3863c`; **no run record and no run id exist** (`rating_study.confirm_ratings` writes none); logged afterwards in `experiments/phase2/variants_log.jsonl` as a `backfilled` entry (stage `step4_rating_confirm`, 3 variants, ts 03:15:42Z). The same function also walked the tune window (era table). | **Yes.** Printed and written to the report, quoted in `docs/PHASE2_REPORT.md` ("rating-level evidence"), and seen by the owner and by the author of this plan during the Phase 3 audit | **Yes**: F1's rating is the `score_margin` row |
| W2 | Starter-model calibration gate on the confirm window | `experiments/phase2/qb_calibration.md`, `docs/PHASE2_PLAN.md` section 15a | Yes | No (F9/F10 only) |
| W3 | Phase 0 `official_dev` runs of the v0 models, pooled over 2009-2021 (3,481 games, spanning tune and confirm) | `experiments/runs/20261209T182005Z_*official_dev*`, `20261209T182006Z_*official_dev*` | Pooled values inspected | No (v0 models only) |

**W1 metrics (confirm window 2016-2021, 1,622 games common to all four models, final cutoff).** RMSE: Elo 13.328 (bias +0.993), `pass_epa` 13.357, `rush_epa` 13.886, **`score_margin` 13.218 (bias +0.080)**. Paired squared-error difference
against Elo for `score_margin`: -2.91; simultaneous 95% CI [-5.89, +0.07]; naive 95% CI [-5.46, -0.41]; Holm p 0.039; max-T p 0.029; better than Elo in 6 of 6 seasons (per-season RMSE in `rating_confirm.md`).

**Not run on 2016-2021:** B0 or B0 + F1 log loss; any classifier for any feature group (the 11 screening run records in `experiments/phase2/runs/` all have `window: tune`); any total, residual-dependence or distribution-shape
statistic; any margin model for B0 + F1. The Phase 2 report's sentence "the confirm window was never scored for any feature group" is therefore true for the family screening, but it is narrower than the window's actual exposure: W1 scored F1's rating there.
Pooled descriptive statistics of 1999-2008 *outcomes* (margin and total distributions, correlations) were also inspected during the Phase 3 audit; no model was ever scored on those seasons.

### 8.2 What W1 influenced

- **F1's design: not influenced.** The rating hyper-parameters (`half_life_days = 180`, `season_carry = 1.0`, `lambda = 2`) were frozen in commit `b6392f4` (2026-12-10 02:53:25Z) from tune-window results only, seven minutes before W1, and
  `[ratings.frozen.score_margin]` has not changed in any later commit. F1's membership in the K = 10 screening family was declared in Step 0, before any scoring.
- **F1's nomination as the single Phase 3 candidate: influenced.** F1 was nominated (decision D4) after W1 was known. F9 had a comparable tune-window result (-0.0018, Holm p 0.088) and was not nominated; F1 differed by having W1 as supporting
  margin-level evidence. W1 is evidence about the very edge that B0 + F1 would add, measured on the very games a confirmation gate would score, so a later pass could not be separated from that selection.

### 8.3 Finding

**2016-2021 is not an independent confirmation window for F1.** The earlier text of this plan called it "not pristine for the rating question" but "never scored for B0 + F1 log loss", and kept a confirmation gate there. That treated the log-loss test as fresh
when the margin-level result on the same games had already been seen and had informed the nomination. The gate is withdrawn.

### 8.4 Policy consequences

- The window is labelled **contaminated for F1**, and **partially exposed (scale and bias only) for margin comparisons involving Elo-based or score-ridge predictions**, because W1 revealed those numbers. It stays usable for questions W1 did not
  touch: totals, residual dependence, distribution shape, the joint release gate. Each such use is logged (8.7) and is the only scoring the window will see.
- F1 gets no confirmation gate in Phase 3 and cannot enter a validation slot on the strength of tune and confirm evidence. Nothing about F1 is tuned or changed; it remains exactly the frozen specification of Phase 2.
- The Phase 2 report is not edited. This register is the correction of record; the Phase 2 record keeps its original wording.

### 8.5 Alternatives (power figures are planning numbers)

Planning figures use only the committed tune-window screening report: the F1 naive interval implies a per-game standard deviation of the paired log-loss difference of about 0.047 (n = 1,866), a one-sided 5% test, and a true effect equal to the tune estimate
(-0.0028), which a winner's curse probably overstates. The second power figure assumes half that effect.

| Option | What it is | n | Power (full / half effect) | Cost and risk |
|---|---|---|---|---|
| **A (recommended; default of this plan)** | No Phase 3 test. B0 stays the published win/margin model. F1 becomes a frozen, hash-registered **shadow** model logged beside B0 in the ledger and judged only on games after the freeze, with a pre-declared rule (8.6) | at most 363 by the end of the 2027 regular season; 1,770 games for 80% power (8.6a) | 80% / 34% at the 1,770-game decision point; the 30% / 14% quoted earlier for about 364 games is the power of a test the rule forbids (8.6a) | Honest and cheap, but slow (decision point December 2032 at best) and probably never conclusive for an effect this small (about 7,100 games, 26 seasons, if the true effect is half the tune estimate) |
| B (owner decision D7) | One-shot backcast on 2005-2008: seasons never scored by any model, before F1's tuning and nomination, with observed game ends (1999-2004 are estimated). Thresholds unchanged, one look only | about 1,068 | 61% / 25% | Needs the owner to waive "warm-up never scored" for these four seasons for this single test; older era, shorter training history, Elo burn-in tail; a failure is ambiguous. Pass makes F1 eligible for a validation slot, nothing more |
| C | Validation 2022-2023 as the single test | about 568 | 41% / 17% | Spends the reserve and a slot on a test that misses a tune-sized effect more often than not. Not recommended |
| D | Drop F1 now | - | - | Simplest; discards the only borderline signal |

### 8.6 F1 under Option A

- At S2 a frozen `B0 + F1` artifact (live training rule of section 5, F1 ratings constants unchanged) is registered by hash **before the first entry is written**, and logged with `role = shadow` for every game that B0 logs. Shadow entries obey every
  provenance and status rule of section 9, are never returned by the service as "the" prediction, and are never used to tune anything.
- Decision rule, declared now: no evaluation before **1,770 official shadow-paired games** (about 6.5 seasons of regular-season games at 272 per season, 6.2 with playoffs; the point where a true effect equal to the tune estimate would be detected 80% of the time; arithmetic and dates in 8.6a). At that point apply the original thresholds,
  unchanged: negative point estimate of the log-loss difference, one-sided paired cluster-bootstrap p < 0.05, at least 70% of seasons improved, and no worse margin squared error and CRPS. Until then F1 is reported as "not demonstrated", and no promotion
  occurs unless the owner explicitly overrides, with that disclosure printed beside the result.
- Cumulative variants logged so far: 86 (`experiments/phase2/variants_log.jsonl`); Phase 3 continues that counter.

### 8.6a Sample size, completion date and power, reconciled (owner review of 2026-12-10)

The earlier text quoted "364 by end of 2027" with 30% / 14% power next to "1,770 games for 80% power" without reconciling them. The reconciliation, reproducible with `nflpred/evaluation/power.py` and `tests/test_phase3_power.py`:

**Model.** Paired per-game log-loss differences (B0 + F1 minus B0), treated as independent with standard deviation 0.0474, one-sided test at 5%, a true mean difference equal to the tune-window estimate (-0.0028), or half or a quarter of it. The sd is backed out of the committed
tune table (naive 95% interval [-0.0050, -0.0007] on 1,866 games: standard error 0.0043 / (2 x 1.96) = 0.0011; times the square root of 1,866); that standard error comes from a week-clustered bootstrap, so clustering is already in it. Rounding of the published endpoints moves the sd by about 1%.
Games needed for 80% power = ((1.645 + 0.842) x 0.0474 / 0.0028)^2 = 1,772, i.e. the 1,770 used here; half the effect needs four times as many (7,087), a quarter sixteen times (28,348).

**Where the earlier figures came from, and the corrections.**

- "364 by end of 2027" was 79 unplayed 2026 regular-season games + 13 playoff games + 272 games of the 2027 regular season. It assumed every one of them gets an official entry for both models, and it counted the Thursday game (MIN at NE, final cutoff 2026-12-10 23:45Z) that cannot be official because official
  issuance is held until the owner clears G2. Corrected: at most 363 by the end of the 2027 regular season (78 + 13 + 272) and at most 376 after the 2027 playoffs.
- The 30% / 14% power was the power of a test at about 364 games. The decision rule forbids any evaluation before 1,770 games, so that figure is a statement about a test that will not be run, not about the decision. It is withdrawn as a headline. Power at the pre-declared decision point is
  **80% if the true effect equals the tune estimate, 34% if it is half of it, 15% if it is a quarter of it**. The estimate probably overstates the truth (it is the best of ten and was then nominated), so the likelier outcome is an inconclusive result.
- "About 6.6 seasons" was loose. 1,770 / 272 = 6.5 seasons of regular-season games; 1,770 / 285 = 6.2 seasons with playoffs.

**Completion date** (upper bound: a fraction `coverage` of all remaining games receives an official entry for both models; the 17-game schedule and 14-team playoff field persist; 2027 is the first full season):

| coverage | cumulative after 2026 playoffs | after 2027 playoffs | reaches 1,770 | note |
|---|---:|---:|---|---|
| 100% | 91 | 376 | 2032 regular season, about week 17 (late December 2032) | needs a successful in-window run, a witness and a clean guard for every game, 78 of 79 of the remaining 2026 games included |
| 90% | 82 | 338 | 2033 regular season, about week 11 (November 2033) | |
| 75% | 68 | 282 | 2034 playoffs (January-February 2035) | |

Coverage is not under the code's control: an official entry exists only if the command runs between the final cutoff and kickoff (section 9.2). Refresh, build, validate, snapshot and issue measured about two minutes in S2 (see the S2 report), so the 90-minute window is not the limit; the limit is that every source must be verified current after the cutoff, which `nflpred data update` now records even when nothing changed (D9-B), and that the snapshot is a fresh window snapshot (D11). A change in league schedule length would move these dates.
Each season's counter is reported by `nflpred predict shadow-status`, which counts pairs and never scores them.

**Consequences stated plainly.** Under Option A the F1 question is unlikely to be answered before 2032, and it is more likely than not to stay unanswered if the true effect is half the tune estimate or smaller. B0 stays the only official baseline for the whole period (section 8.6). No interim look, early-stopping rule or "informal" peek is allowed; the shadow results are not read before the decision point.

### 8.7 Contemporaneous window-use log (new safeguard)

`experiments/phase3/window_use.jsonl` is append-only. The Phase 3 window-authorisation function writes an `authorised` line (UTC time, window, purpose, reason, candidate ids and hashes, comparison family, git commit, config hash) **before** any scoring and refuses to
score if the line cannot be written; the run then appends a `completed` line with its run id. The log is hash-chained (each line carries the sha256 of the previous raw line), read and written under an exclusive file lock, fsynced, and compared byte for byte with its committed version in git, so a truncation or edit is refused. For the confirm and validation windows and the descriptive report the check fails closed (authoriser v2, 2026-12-15): the log must be tracked, readable from HEAD, equal to HEAD (every earlier protected use is a commit before the next is opened) and never removed from the index, any git failure inside the repository is a refusal, the gate file is compared with `git show HEAD:` (so `update-index --assume-unchanged` cannot hide an edit), `GIT_DIR`-style variables are ignored, and the protected windows are authorised only against this package's own repository. Since the second independent review, protected windows also need a named branch whose log extends the log at every other ref (item 16 (a)). What is not claimed: a person with a shell can still edit files; code running in the same process can read the seal's key; reads are not guarded (item 16); what these checks do is make every accident refuse and every deliberate tampering leave git evidence, and the most recent use is durable in git only once it is committed, which the S7 procedure does after each comparison; the `authorised` line is the use, so a run that crashed after authorisation has still used its window (for confirm: once per declared comparison). W1-W3 above are entered as `backfilled` lines so the register and the log agree. Phase 2's variants counter was backfilled for W1; that is not repeated.

## 9. Input provenance and the prospective ledger (A3, D5, D2; strengthened after owner review 2026-12-10)

### 9.1 Input provenance: point-in-time proof for every record

Principle: a prediction may not use information that was unavailable at its declared `as_of`, and "available" must be *defensible per record*, not asserted for the snapshot as a whole. A snapshot generated after `as_of` is normal for an official
prediction (it is created after the cutoff and before kickoff); it therefore contains post-`as_of` information, and the filters below, not the snapshot's date, are what keep that information out.

**P1. Snapshot timing.** Every prediction records `data_snapshot_id`, `snapshot_created_at` and `data_horizon` (section 5). `snapshot_created_at <= issued_at` is verified against the stored manifest; a snapshot id that is not in the store is refused.
`data_horizon` is used only as an upper bound on what the data can contain (for a version 2 horizon file, the earliest per-source verification time). It is never used as a record's availability time, and an unchanged-source confirmation or an `initial_load` copy is never a `known_at` (D9-B).

**P2. Closed registry of availability bases.** Every record that can reach a feature carries a `basis` and a `known_at`. The registry is closed; anything else is `none`.

| basis | Meaning | Where it exists today | Allowed in official? |
|---|---|---|---|
| `rule_event_lag` | event time observed from the data (play-by-play last play) plus a documented conservative lag (game end + 36 h). A *modelled* availability time, not an observation | `dim_game.result_available_at` with basis `rule_game_end_plus_buffer` (scores, Elo, prior-game roof) | Yes |
| `rule_event_lag_estimated` | same rule, but the event time itself is a fallback estimate (kickoff + typical duration) | basis `rule_kickoff_plus_fallback` | Only with a conservative **upper bound** on its availability strictly before `as_of` (D12); otherwise the prediction is withheld. Counted, listed by id and in `degraded` |
| `source_timestamp` | the source's own timestamp for the record (injury report time, 2025+ depth-chart snapshot). A record whose latest modification time is after `as_of` is excluded; it is never assumed to have existed earlier in an earlier version | `injury_report.known_at_basis = source_timestamp`, `depth_chart` 2025+ | Yes (not used by B0) |
| `observed_live` | our own refresh ledger: first seen in a genuine refresh (`fetch_kind = refresh`), `known_at = max(first_seen, event time)` | basis `observed_ingest`, `first_seen_live` | Yes |
| `schedule_witnessed` | schedule and static facts (teams, kickoff, stadium, neutral site, game type, division flag, schedule-derived rest) have no per-record timestamps; they are current-state attributes. Established only if a **witness snapshot** completed before `as_of` holds identical values (P5) | `dim_game` static / pre-game columns | Yes, with a witness |
| `initial_load_backfill` | any timestamp that comes from the first copy of a file | `data/v1/raw/...` first copies; `fetch_kind = initial_load` | **Never evidence of availability** |
| `none` | availability cannot be established | untimed injury rows, weekly depth charts before 2025, anything else | Never: the record is unavailable |

**P3. Per-record rule and a provenance table.** The builder returns, with every feature row, a provenance table: for each input the record ids, `basis`, `known_at`, plus counts of records excluded because `known_at >= as_of`, untimed, or
`initial_load_backfill`. A record reaches a feature only if its basis is allowed and `known_at < as_of` strictly. `max_input_known_at` is **computed from this table**, not passed in from outside; the existing guard `assert_prediction_asof` then runs on it.

**P4. Unverifiable records.** A record whose availability cannot be established is treated as unavailable: excluded, never imputed as healthy or zero, counted in the provenance table and listed in `degraded`. Where the model has no missing-value indicator for the
affected feature (B0's `elo_diff`, `rest_diff`, `neutral_site`, `is_playoff`, `div_game`), the prediction is refused for official use (it stays provisional with `degraded`) or refused outright by the input guard, depending on whether any defensible value exists.
Nothing is silently imputed.

**P5. No post-`as_of` information, including mutable current-state attributes.** Result, roof and similar records are kept out by P3. Schedule attributes are different: they are overwritten in place, so their current value need not be their value at `as_of`.
An official prediction therefore requires a **witness**: the most recent snapshot with `snapshot_created_at < as_of` must contain identical values for every schedule field the prediction used (teams, `kickoff_utc`, stadium, neutral site, game type, division flag,
`home_rest`, `away_rest`). Identical values -> basis `schedule_witnessed` with the witness's creation time as `known_at`. A missing witness, a missing game in the witness, or any difference -> the schedule is unwitnessed, the entry stays provisional, and the
reason is listed. The final cutoff itself is computed from the witnessed kickoff. For historical evaluation only the final schedule exists; this is a stated limitation (a flexed kickoff or rest day is taken at its final value), not a hidden one.

**P6. Value vintage.** Values in a snapshot are those current at the snapshot's data horizon. For B0's inputs (final scores, schedule, roof of past games) revision is negligible. Play-by-play-derived and injury-derived inputs are subject to re-scraping and
regenerated models (docs/EPA_MEASUREMENT.md) and are **not allowed in a live official prediction** in Phase 3; only B0's inputs are. The snapshot id pins the vintage of each entry.

**P7. Reproducibility without the store.** `data/` is git-ignored and the container is ephemeral, so snapshot blobs may not survive. Every ledger entry therefore embeds an **input extract**: the feature row (values and indicators); each team's Elo with its source game id,
`known_at` and basis; the previous-game ids and kickoffs behind the rest values; the roof-history source ids behind `indoor_prior`; the schedule fields, their hash and the witness snapshot id; and the model artifact id. The prediction must be recomputable from the extract and
the artifact alone, and from the snapshot when it is still available.

**P8. Audit.** `nflpred predict audit` verifies, for every entry: the hash chain; `as_of <= issued_at` and `snapshot_created_at <= issued_at`; the status rule; that every extract record has an allowed basis and `known_at < as_of`; that the prediction recomputes bit-for-bit from
the extract and the artifact; and, against any later snapshot, that the schedule fields of an official entry did not change (`schedule_changed_after_issue` is reported, and such an entry is excluded from scoring).

### 9.2 The prospective ledger

Purpose: begin clean forward evidence. It is logging only: no tuning, selection or threshold ever depends on it. With 79 games left in 2026 it is too small to be statistical evidence; its first value is operational (proving the pipeline, provenance and timing rules).

| Field | Meaning |
|---|---|
| `entry_hash`, `prev_hash` | Hash chain over the canonical JSON of each entry; tampering or deletion is detectable |
| `game_id`, `season`, `week`, `kickoff_utc`, `final_cutoff_utc` | The game and its timing (the cutoff from the witnessed kickoff) |
| `role` | `primary` (what the service returns) or `shadow` (logged for later evaluation, e.g. F1; never returned as the prediction) |
| `status` | `provisional` or `official` (computed, section 5) |
| `issued_at`, `as_of` | Real system-clock UTC at write time; the information time (section 5) |
| `data_snapshot_id`, `snapshot_created_at`, `data_horizon`, `witness_snapshot_id` | The snapshot used, its timing and the schedule witness |
| `model_id`, `model_name`, `train_seasons`, `code_commit` | The artifact content hash and what trained it |
| `feature_hash`, `input_extract`, `provenance_summary` | The features, the P7 extract, and counts by basis (excluded after `as_of`, untimed, estimated) |
| `games_ahead_home`, `games_ahead_away`, `projection`, `degraded`, `evidence_tier` | Honesty flags |
| `outputs` | B0 `p_home_win`, `margin_mean`, `margin_sd`; the historical-baseline total labelled `baseline_historical`; scores and score intervals withheld until section 6.4 passes |
| `window_closed` entry (D13; a separate entry kind in the same chain, never a prediction) | `game_id`, `season`, `week`, `kickoff_utc`, `final_cutoff_utc`; `recorded_at` (real clock, at or after kickoff); `outcome = no_official_entry`; `reason` (always `no_official_entry_issued`; the audit rejects any other value, and `official_issuance_held` can no longer be written); `official_enabled` (always true in a real record); `expected_window` (`rollout_seq`, `armed_seq`: the marker and arming entries that made this an expected window); `schedule_snapshot_id`; `n_entries_for_game`, `n_entries_in_window`, `last_entry_seq`, `last_entry_issued_at` (counted inside the file lock); `closed_by`. Estimated-availability bound (D12) lives in the prediction's `input_extract.availability` block (extract version 2) |
| `rollout_started` entry (D15; a separate entry kind, one per ledger, never a prediction) | `activated_at` (real clock, the moment official issuance became active in this ledger), `mode = supervised`, `official_enabled = true`, `serving_config_sha256` and `code_commit` (the committed `config/serving.toml` it started under, re-verified against git by the audit), `started_by = nflpred predict start-rollout`. Every window whose final cutoff is at or before `activated_at` is a historical held window for ever |
| `slate_armed` entry (D15, D16; a separate entry kind, never a prediction) | `action` (`arm` or `disarm`; a disarm is also accepted while issuance is held, an arm is not), explicit `games` (`game_id`, `kickoff_utc`, `final_cutoff_utc` per game), `earliest_cutoff_utc`, `recorded_at` (real clock, strictly before the slate's earliest final cutoff and after the marker), `slate`, `season`, `week`, `schedule_snapshot_id`, `written_by = nflpred predict arm-slate`. During the supervised rollout only a game armed for its exact kickoff is an expected window |

Rules:

- **No backdating.** The CLI has no clock override. Tests use an injectable clock against a temporary ledger; entries made with a simulated clock cannot be written to the real ledger path.
- **Official only inside the window** [final cutoff, kickoff), with every section 5 condition. After kickoff nothing is written for that game. Missed *production* windows stay missing, and they are **recorded** (D13, scope per D15; see the next subsection): `nflpred predict close-windows --snapshot S` appends one `window_closed` entry per expected production window that has kicked off with no official entry. **Since G2d (D15) the command writes only for an *expected* window (rollout marker present, slate armed, official issuance enabled) and refuses while issuance is held; held windows are reported `held (not recorded)`.** The entry has no time argument (the real clock only), refuses a game still in its window and a game that has an official entry, is idempotent, and is hash-chained with the predictions; afterwards the ledger refuses any entry for that game and kickoff, whatever the clock says. `audit` re-derives every closure (including that it really was an expected window) and, given the schedule (`--current-snapshot`), reports held windows at information level and flags an *expected* game that kicked off with neither an official entry nor a closure. An official entry is written only in an expected window (rule W9).
- **Many provisional entries per game are allowed; at most one official entry per role.** Revision stability (how much predictions change between provisional and official) is analysed. Only official entries are ever scored, informationally.
- **Replays are not ledger entries.** Historical replays are written under `experiments/phase3/`, flagged `replay` with a simulated `as_of`.
- **Durability.** There is one git-tracked append-only file **per role** (`experiments/ledger/primary.jsonl` for B0, `experiments/ledger/shadow.jsonl` for the frozen shadow; implemented in S2, replacing the single `predictions.jsonl` of the first draft so that no B0 entry can share a hash chain, an id space or a registration with the shadow, owner condition 4 of 2026-12-10). Ledger commits are pushed so the commit time is independent evidence, and `nflpred predict audit` checks that the committed version of each file is an exact byte prefix of the working file (truncation or rewriting is caught even though a hash chain alone cannot see a dropped tail). The repository cannot make an unattended run happen:
  an official entry exists only if the command actually runs between the final cutoff and kickoff, by a person or by a scheduled task the owner authorises. Nothing in this plan promises official entries for any specific week.
  Measured in S2 (`experiments/phase3/s2/g2_report.md`, `window_timing.log`): update 12.6 s, build 36.5 s, validate 72.1 s, snapshot 1.2 s, issue 4.9 s, about 127 s in all against a 90-minute window. Compute is not the constraint. S2 found that the horizon only advanced when a raw file changed (D9); D9-B fixed that with the additive source-check log, and D11 (below) fixed the matching snapshot problem: a sweep that changes nothing returns the OLD content-addressed snapshot, so the official sequence uses a window snapshot (a new snapshot of the unchanged tables plus a small stamp). The sequence is `data update` -> `data build` -> `data validate` -> `predict window-snapshot` -> `predict issue`, and an entry is official only if cutoff <= oldest source verification <= snapshot completion <= issue < kickoff (proved over a grid of orderings in `tests/test_phase3_official_gate.py`).
- **Input guard** (closes silent failure B): a feature never missing in training but missing at prediction raises `MissingInputError` (no prediction, no ledger entry), and an unseen team raises. Features that were missing in training keep their indicator and
  are allowed. Nothing is silently imputed.

#### Held windows versus missed production windows (D15)

Two different things look alike in the ledger (a game kicked off with provisional entries only) and must never be conflated.

| | **Held window** | **Missed production window** |
|---|---|---|
| What happened | The official window [final cutoff, kickoff) passed while official issuance was deliberately off (`official_enabled = false`, D10), or before the rollout start, or for a slate the owner had not armed | The window passed for a game the system *was expected to issue an official entry for* and no official entry was written |
| Is it a failure? | **No.** It is the intended outcome of the owner's hold | **Yes**: a production failure to investigate |
| Expected production window? | No | Yes: the ledger holds a valid `rollout_started` marker whose `activated_at` is before the game's final cutoff, and the game (exact kickoff) was armed by a `slate_armed` entry recorded strictly before that cutoff and not disarmed. Derived only from the hash-chained entries and the real clock, never from today's `official_enabled` value |
| Ledger record | **None.** No `window_closed`, no entry of any kind. The evidence is the provisional entries, the committed history of `official_enabled`, and the rollout marker | One `window_closed` entry per role (D13), hash-chained, real clock, after kickoff only |
| Audit | Information: "N held window(s), intentional and never recorded as missed (reason)". Never a warning or an error | Unrecorded: warning while the audit's issuance flag is false, error once it is true; the record itself is re-derived and tamper-checked; "N expected window(s) recorded as missed" is an information line |
| Alert | None beyond the daily summary and a quiet `HELD` event | Critical |
| Counted in coverage / miss statistics | No (not part of the denominator of expected windows) | Yes |
| Can an official entry still be written afterwards? | No, after kickoff no official entry is possible in either case | No |

Why held windows are not recorded: a closure is permanent, append-only and hash-chained. Writing one for a held window would label a deliberate decision as a production miss, pollute the miss counts the rollout is judged on, and could not be undone. (A closure written after kickoff would not remove any opportunity, since none is left once a game has kicked off; the harm is to the record.)

**D15 code changes (implemented in G2d, 2026-12-14; owner requirements 1-6).** Built as approved, plus one stricter choice (official entries also need an armed game, point 5; flagged for owner review in the G2d report), with `official_enabled = false` and no rollout date:
1. `close-windows` and `Ledger.close_window` refuse to write while issuance is held and for every window that is not EXPECTED; such games are reported `held (not recorded)` with the reason (`nflpred/serving/windows.py::close_due`, `ledger.py::close_window`). A dry run and a real run classify identically (one shared `rollout.classify`).
2. The audit reports a held window as information ("held window(s), intentional and never recorded as missed"), never as a warning, an error or a miss, and never suggests closing it.
3. **Rollout marker.** `nflpred predict start-rollout` (real clock, no time argument) appends one hash-chained `rollout_started` entry per ledger once the owner has committed `official_enabled = true` (it refuses while the flag is false, on a dirty tree, or with no registered model). It records `activated_at`, the commit and the sha256 of the committed serving config; the audit checks the marker against git.
4. **Historical held windows never become missed.** A window whose final cutoff is at or before `activated_at` is `held:before_rollout` for ever; it cannot be closed, armed, or given an official entry, and a forged closure for it is an audit error even with a repaired hash chain. Switching `official_enabled` on or off later reclassifies nothing.
5. **Only armed slates are expected.** `nflpred predict arm-slate --snapshot S --week W --slate {thursday,sunday,monday}` (any weekday since 2026-12-23, so that Friday, Saturday and Wednesday games can be armed; `--disarm` to withdraw) appends a hash-chained `slate_armed` entry naming the games and their exact kickoffs, only strictly before the slate's earliest final cutoff and only after the marker. **Arming is refused while `official_enabled = false`; disarming is allowed then (D16)**, because it can only make fewer windows expected and is the owner's remedy after pausing issuance. Once the cutoff has passed the expectation is committed: neither arm nor disarm is possible, and a later pause does not erase it. Unarmed games are held windows: no closure, no alert, no warning. Official entries are likewise written only for armed games (fail closed; confirmed by the owner, D16).
6. Tests: `tests/test_phase3_rollout.py` (new, held windows, activation, armed and unarmed slates, forged markers and arming entries, attempts to close historical held windows, cross-ledger agreement, git verification of the marker), the rewritten `tests/test_phase3_windows.py`, and rules W8-W11 and A1-A3 in `nflpred/serving/rules.py` (`python -m nflpred predict rules`), each with a negative control.

Residual risks are listed in `experiments/phase3/s2/g2d_report.md`. Two are carried to the production-readiness review (D16): the two role ledgers are written one after the other, not atomically, and there are no off-machine chain-head anchors, so a forger who recomputes a whole chain is detectable only against git history.

## 10. Evaluation methodology

| Window | Seasons | Phase 3 use |
|---|---|---|
| Warm-up | 1999-2008 | Elo burn-in; 2003-2008 also residual-pool members (6.3); never scored or reported as results (2005-2008 only for F1 Option B, if the owner waives this, once) |
| Tune | 2009-2015 | Diagnostics, baseline selection, T1 tuning, distribution-family choice, dependence study. Never the live training limit |
| Confirm | 2016-2021 | The baseline-beating rule for totals and scores, the family re-check, the joint release gate. **Contaminated for F1** and partially exposed (scale and bias only) for Elo-based and score-ridge margin comparisons (section 8). Used once per declared comparison, each logged before scoring (8.7) |
| Validation | 2022-2023 | At most three hash-registered frozen candidates, each once, trained on seasons < 2022. A candidate needs a pass on an uncontaminated window; F1 is not eligible unless the owner decides otherwise (8.5). Skipped entirely if nothing qualifies |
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
| Beat-the-baseline rule (totals, scores) | positive point estimate; Holm p < 0.05; >= 70% of seasons |
| F1 shadow evaluation | not before 1,770 official shadow-paired games; then the original thresholds unchanged (negative estimate, one-sided p < 0.05, >= 70% of seasons, margin no worse) |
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
| `nflpred/predictions/artifact.py` (pure) | Fitted-model artifact (explicit JSON parameters, numpy forward pass, content-hash `model_id`), `assert_training_rows`, `assert_scorable` |
| `nflpred/predictions/status.py`, `guard.py`, `engine.py` (pure) | Status rules (`decide_status`, `choose_as_of`), input guard (`MissingInputError`, `UnseenTeamError`), prediction builder and `predict_from_extract` (the audit recomputation) |
| `nflpred/features/provenance.py` | Closed availability-basis registry, `known_at_from_fetch` (refuses `initial_load`), `games_ahead`, provenance table with computed `max_input_known_at`, `history_fingerprint`, schedule witness |
| `nflpred/models/live_b0.py` | Fits the frozen B0 pair once and freezes it as an artifact (fitting only) |
| `nflpred/serving/` (the only I/O package) | `snapshot.py` (snapshot creation time, data horizon from the raw sidecars, tables read from verified blobs, witness search), `extract.py` (input extracts), `registry.py` (artifact files), `runner.py` (fit and provisional pass), `report.py`; S2 adds `ledger.py` here |
| `nflpred/phase3_config.py`, `nflpred/cli_phase3.py` | Config loader with the closed-registry checks; `nflpred phase3 fit-live`, `g1-report` (S1) |
| `config/serving.toml`, `nflpred/serving_config.py` (S2) | Operational switches kept apart from the pre-registered constants: which model name is primary and which are shadow, the **official-issuance hold** (`official_enabled = false` until the owner clears G2), the write tolerance, the ledger directory |
| `nflpred/serving/horizon.py` (S2) | Durable, content-hashed horizon file per snapshot (`experiments/serving/horizons/<id>.json`): freezes the raw fetch times while they still match the manifest, so an older snapshot stays readable (and usable as a schedule witness) after a data refresh replaces the raw files |
| `nflpred/serving/horizon.py` version 2, `nflpred/serving/window.py`, `rules.py`, `eligibility.py` (G2b) | Version 2 horizon files (earliest per-source verification, confirmations counted only if they name the snapshot's own copy, strong method, made by the snapshot's creation); the window snapshot (D11); the complete official-eligibility rule as data, checked against the code by `tests/test_phase3_rules.py` (`nflpred predict rules`); the read-only eligibility check and named window simulations (`nflpred predict eligibility`) |
| `nflpred/data/download.py`, `settings.py` (Phase 1, ADDITIVE, D9-B) | `_source_checks.jsonl`: one line per successful source check (`unchanged` with its method, `same_content`, `downloaded`), written by `nflpred data update`. Sidecars, the ingest log, `fetch_kind`, the raw files and every processed table are unchanged |
| `nflpred/models/live_f1.py`, `nflpred/serving/shadow_f1.py` (S2) | The frozen shadow B0 + F1 (fit, and its extracts with the rating-input account). Only the shadow role imports them; the B0 modules never mention F1 (architecture test) |
| `nflpred/serving/ledger.py`, `issue.py`, `audit.py`, `shadow_status.py`, `nflpred/cli_predict.py` (S2) | Per-role hash-chained ledgers, issuance (B0 first, shadow in its own error boundary), audit, the primary-only `show`, the pre-registered-sample counter; `nflpred predict register|issue|audit|show|shadow-status` (no clock option) |
| `nflpred/evaluation/power.py` (S2) | Pure power and accrual arithmetic behind section 8.6a |

Placement rule: `tests/test_phase2_contracts.py` forbids file, network and database access in every `nflpred/predictions/*.py`, so the ledger and the artifact registry live in `nflpred/serving/` and the pure rules stay in `predictions/` (checked by `tests/test_phase3_architecture.py`).
| `nflpred/models/joint.py` | Margin and total heads, `GamePredictiveDistribution` (Gaussian and empirical), identities, win/cover probabilities |
| `nflpred/evaluation/distribution.py` | CRPS, energy score, interval score, coverage, PIT, residual pools |
| `nflpred/evaluation/market.py` | Evaluation-only isolated market reader |
| `nflpred/evaluation/phase3_splits.py` | Window authorisation for Phase 3 (modelled on `phase2_splits.py`; adds the residual-pool authorisation and the contaminated-descriptive purpose; Phase 0/2 guards untouched) |
| `nflpred/evaluation/phase3_suite.py` | Baselines, T1, joint gates, F1 shadow evaluator, reports; further `nflpred phase3 ...` commands and the `nflpred predict ...` commands (including `predict audit`, S2) |
| `nflpred/features/drives.py`, Phase 1-style table | Only if the T2 gate is met |
| `experiments/phase3/` (reports, `window_use.jsonl`), `experiments/ledger/`, `experiments/models/`, `docs/PHASE3_REPORT.md` | Reports, the contemporaneous window-use log (8.7), ledger (S2), artifacts |
| `tests/test_phase3_*.py` | Section 13 |

Modify (additively): `nflpred/predictions/types.py` (D3: new optional fields `issued_at`, `as_of`, `data_snapshot_id`, `model_id`, `status`, `games_ahead_*`, total/score/interval fields, `withheld_reason`, `schema_version`;
`status` replaces the constant `is_official`, provisional ids use the prefix `prv-`, v1 records default to official and still verify; `require_official` rejects provisional); `nflpred/predictions/service.py`; `nflpred/features/pit.py` (as-of mode and
`games_ahead`); `nflpred/cli.py` (register new groups); `docs/ARCHITECTURE.md` (stale phase table and stop-rule status, in S1). Two small repairs to `nflpred/features/pit.py` surfaced by the S1 tests: the as-of context drops games that had not ended at `as_of` before any feature runs (so a later snapshot and one that stopped at `as_of` give the same context), and refuses an `as_of` before any game has ended.
Never modified: `src/*`, `baseline_v0.py`, `tests/golden/*`, `config/default.toml`, `config/phase2.toml` (read only), Phase 1 code and tables.

Dependencies: **none new.** `statistics.NormalDist` and `math.erf` cover Gaussian quantiles and CDFs; the energy score and sample CRPS are numpy. scipy stays an undeclared transitive dependency and is not imported.

## 13. Tests (each safety test has a negative control proving it would catch a real violation)

- Identities: H - A = M and H + A = T for all families; win probability monotone in M; intervals nest (50 within 80 within 90); quantiles monotone; implied H/A covariance matches Sigma.
- Joint distribution: synthetic data with planted correlation (0.0, +0.3, -0.3) is recovered and the independent comparator is rejected when it should be; planted non-linear dependence is caught by the diagnostics and kept by the empirical family.
- Metric correctness: CRPS against numerical integration; energy score against a brute-force estimate; coverage against a synthetic truth within binomial tolerance; residual pools contain no in-sample residual (planted test).
- **Point-in-time proof (section 9.1).** Each has a negative control showing it would fail if the guard were removed.
  - *Planted future records:* for a set of games and `as_of` times, add records that became available or were first observed after `as_of` (a result whose availability is >= `as_of`, a game played after `as_of`, a prior-game roof record, injury rows, rows
    with an `initial_load` timestamp) to the data; the feature row, `feature_hash`, probabilities and provenance table are bit-identical with and without them. The same records placed *before* `as_of` do change the prediction (so the test can fail).
  - *Late snapshot:* an official-style prediction built from a snapshot that contains post-`as_of` data equals the prediction built from data truncated to what existed at `as_of`, for many (game, `as_of`) pairs across seasons.
  - *Backfill is never evidence:* a record whose only timestamp is an `initial_load` fetch time is unavailable; deriving a `known_at` from an `initial_load` `fetched_at` raises; a `refresh`-ledger record with the same time is available (control).
  - *Mutation:* moving any used record's availability across `as_of` flips the feature, and `assert_known_by` fails on a forged `known_at`.
  - *Schedule witness:* a changed kickoff, teams, neutral flag or rest between the witness and the issue snapshot, a missing witness, or a game absent from the witness leaves the entry provisional; unchanged values yield `schedule_witnessed`.
  - *Provenance completeness:* every feature row has a provenance entry for every input, and `max_input_known_at < as_of` is computed from it, not supplied.
  - *Unverifiable inputs:* an input with basis `none` is excluded and listed in `degraded`; a B0 feature with no indicator and no defensible value makes the prediction non-official or refused, never imputed.
  - *Audit:* `predict audit` recomputes every entry bit-for-bit from its extract and artifact alone and flags any entry whose later schedule changed.
- Leakage and replay: scrambling post-cutoff data leaves predictions unchanged; a prediction from the full store at `as_of = t` equals one from a store truncated at `t`; as-of mode at a game's final cutoff reproduces the `final` frame row to 1e-12.
- Training window: the live fit refuses rows with `season >= Y` or `result_available_at >= as_of`; the evaluation harness refuses to score an artifact on any season in its `train_seasons`.
- Artifacts: a save/load round trip is bit-identical; the B0 artifact for season S reproduces the frozen walk-forward B0 probabilities exactly.
- Guard and projection: NaN in a never-missing feature and an unseen team raise; `games_ahead` correct for weeks 14-18 of the current snapshot; projections can never be official.
- Status and ledger: official is refused before the cutoff, at or after kickoff, when `data_horizon` is before the cutoff, when `snapshot_created_at` is after `issued_at`, without a witness, or with `games_ahead > 0`; `as_of <= issued_at`; no clock override on the CLI; a simulated-clock entry cannot reach the real ledger; the hash chain
  detects edits, reordering and deletion; at most one official entry per game; nothing is written after kickoff.
- Isolation: AST test that no module under `nflpred/models`, `nflpred/features` or `nflpred/predictions` imports the market reader or reads market tables; no I/O, network, database or FastAPI imports in `predictions/`.
- Reserves: validation scoring requires a hash-registered frozen candidate list of at most three; contaminated scoring is refused by both authorisers and live scoring by the Phase 3 authoriser, so in Phase 3 code they are unreachable except through the purposes in section 10 (Phase 2's own `authorize_window` still mints validation and live tokens for its callers: G3 decision 5); shuffled-outcome placebos show no skill for every Phase 3 candidate.
- Regression: all existing tests (396 at Phase 2 close) and `baseline verify` 28/28 at every gate; Phase 2 contract tests still pass with the schema bump.

## 14. Order and gates

| Step | Work | Gate |
|---|---|---|
| S0 | Save this plan with the decisions (this document) | Committed and pushed |
| S1 (authorised) | `config/phase3.toml` (constants only); `ARCHITECTURE.md` refresh; availability-basis registry, provenance table and data-horizon derivation (`inputs.py`); artifact/registry, input guard, `games_ahead`, as-of builder mode, additive types; the live B0 artifact trained on 1999-2025 (fitting only: nothing is scored); the section 13 point-in-time tests that apply below the ledger | **G1:** deterministic engine predicts all 79 unplayed 2026 games from the current snapshot with correct flags and a provenance table; planted-future, late-snapshot, backfill and mutation tests pass; round trip and tune-window parity tests pass; 28/28 intact. **Stop for owner review.** |
| S2 (**D7 option A and D8 P1-P8 approved 2026-12-10; built; G2 cleared 2026-12-10 with D9-B and D10; G2b report written, official issuance still held**) | Ledger, `nflpred predict` commands including `audit`, the frozen shadow artifact (Option A), first **provisional** entries for the unplayed games; measure whether refresh + build + snapshot fits inside the 90-minute window | **G2:** owner reviews the entries and the official-eligibility rule before official issuance is enabled |
| S3 | `joint.py`: heads, distribution families, identities, synthetic tests | Identity and synthetic-recovery tests pass |
| S4 | Evaluation modules, residual pools, isolated market reader, placebos | Metric-correctness and placebo tests pass |
| S5 | **Tune window only:** baselines, T1 tuning, dependence study, Gaussian vs empirical, B0 margin RMSE, T2 gate | **G3:** owner reviews the tune report before any confirm scoring |
| S6 | Drives table (only if the T2 gate was met) | Phase 1 validation extended; otherwise skipped |
| S7 | **Confirm window, once per declared comparison, each logged before scoring (8.7):** baseline-beating rule for totals and scores, family re-check, joint release gate, B0 and market comparisons. No F1 gate | **G4:** owner reviews pass/fail and the freeze list |
| S8 | Validation, at most three frozen candidates, once each | Skipped if nothing passes confirm; owner confirms the hash-registered list first |
| S9 | Contaminated descriptive report (D6), report, docs, final verification, push | Everything green; the report states plainly which outputs are published, withheld or baseline |

A failed test, a failed gate or a design question stops the work for an owner decision. Nothing is changed to make a gate pass.

## 15. Completion criteria

- **Engine.** `predict` returns a complete, provenance-stamped prediction for every unplayed game in the snapshot; runs are bit-reproducible from `model_id` and `data_snapshot_id`; a failed guard never yields a number.
- **Consistency.** All identities hold exactly. Withheld outputs are `None` with a reason, never zero-filled.
- **Quality on confirm.** Published win probabilities are within +0.002 log loss of B0 (non-inferiority); published margin and total intervals meet the section 6.4 coverage tolerances; every published model output has beaten its baseline under section 7,
  otherwise the baseline is published and labelled.
- **F1.** Reported "not demonstrated". It is not promoted in Phase 3 unless the owner chooses Option B and it passes that one-shot test, or overrides explicitly with the disclosure of section 8.6.
- **Provenance.** Every prediction can be audited: `as_of <= issued_at`, `snapshot_created_at <= issued_at`, every input has an allowed basis and `known_at < as_of`, the schedule is witnessed for official entries, and every entry recomputes from its extract and artifact. No `initial_load` timestamp is ever used as availability evidence.
- **Reserves and baselines.** B0 and legacy files unchanged; validation used at most once with at most three frozen candidates, or explicitly not used; 2024-2025 never used for selection; nothing tuned on 2026.
- **Ledger.** Every entry carries real `issued_at`, `as_of`, `model_id` and `data_snapshot_id`; no official entry exists outside its window; no backfill; ledger commits pushed.
- **Honest reporting.** The report restates the stop-rule outcome, reports B0-relative and market-relative results separately, and says which outputs are published, withheld or baseline.

## 16. Risks and expected outcomes

- Totals are close to unpredictable (the market beats a constant by 0.56 points). The most likely outcome is "baseline total published, no demonstrated model skill". That is an acceptable result.
- F1 failed Phase 2 screening, is a post-hoc nomination, and cannot be confirmed on an independent window now. Even prospectively, a true effect near the tune estimate needs about 1,770 games and one half that size about 7,100; "not demonstrated" may be its permanent state.
- Whether data refresh, build and snapshot fit inside the 90-minute window before kickoff is unmeasured. If they do not, official entries are impossible and the ledger will hold provisional entries only; that is a real operational finding, not a failure to be papered over.
- The store (`data/`) is git-ignored and the container is ephemeral, so snapshot blobs may not survive; the in-ledger input extract (P7) is what keeps entries auditable.
- Schedule changes after issue (flexed kickoffs) can invalidate an official entry in hindsight; the audit flags and excludes them.
- The joint gate may fail, leaving score intervals withheld while margin and total intervals are published.
- The ledger needs a process to run inside the final-cutoff window; the container is ephemeral, so entries must be committed and pushed. The first final cutoff is 2026-12-13 16:30Z; official entries for week 14 exist only if S1-S2 are complete and the command runs in that window.
- The market capture time is unknown, so every market comparison is an upper-bound benchmark.
