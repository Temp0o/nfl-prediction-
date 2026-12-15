<!-- STATUS: PROPOSAL for the owner. Not adopted, and nothing in it is a claim. Written by the independent statistical advisor (workstream C, fresh context, 2026-12-15) and kept as written; the lead's notes follow.
Lead's notes:
- Spot-checked:
  - the demonstration threshold at n = 569 (0.684 observed) is reproduced by tests/test_straight_up.py from the exact binomial tail;
  - the tune figures match experiments/phase3/benchmarks/straight_up_tune.json;
  - the B0 classifier figures match experiments/phase2/runs/*B0-tune-final*.json.
- The power arithmetic is experiments/accuracy_target/power.py (output beside it). It reads no project data. It uses scipy, which is installed as a scikit-learn dependency but is not a declared dependency of the package, so it stays a standalone script outside nflpred/.
- The McNemar p of 0.51 in section 2.5 is for B0's margin-sign pick against the spread favourite (274 discordant games).
  The current dress rehearsal (experiments/phase3/benchmarks/straight_up_tune_report.md, run 75ab31e2714c, market pick by spread sign, then moneyline) gives 129 vs 144 discordant for the classifier (p 0.40) and 131 vs 143 for the margin sign (p 0.51). The superseded first rehearsal, against the moneyline favourite, gave 123 vs 142 (p 0.27).
  Both say the same: no detectable difference.
- nflpred/evaluation/straight_up.py implements sections 2.3 to 2.7 (pick rules, Clopper-Pearson primary, cluster bootstrap secondary, the four labels, tiers, splits, market comparison).
- Decision 1 (confirm and accuracy) is added to docs/PHASE3_G3_REPORT.md as G3 decision 6, because it must be settled before `g3_cleared` is set. -->

# Evaluation design: testing the 65% straight-up target honestly

Independent statistical advisor, fresh context, 2026-12-15. Read-only: nothing in the repository was edited, run or committed.
Read: the docs, the configs, `nflpred/models/game_model.py`, `nflpred/predictions/artifact.py`, run-record **metadata** of every
`experiments/runs/*` file (window and seasons only), tune-window metrics (`experiments/phase2/runs/*B0-tune-final*`, `screening.md`,
`experiments/phase3/s5/tune_results.json`, `experiments/phase3/benchmarks/straight_up_tune.json`), README lines 142-154 and 170-178.
Not opened: any metric on 2016+, `rating_confirm.md`, `qb_calibration.md`, README lines 155-169 (the legacy results table),
`tests/golden/*`, `experiments/ledger/*`, any outcome data. No scoring command was run. The arithmetic is in `power.py` beside this file
(output: `power_output.txt`); it reads no project data.

## 0. Bottom line

1. **No existing sample can *demonstrate* 65%.** Two independent reasons:
   - **Exposure.** Every retrospective season has already been scored by v0's Elo model. That model shares B0's Elo and context
     inputs: on tune the log loss differs by -0.0001 and the accuracy is 66.35% vs 65.86% (pick agreement was not measured).
     Seasons 2016-2019 were also v0's tuning window, and B0's constants come from there.
   - **Power.** Demonstration means a one-sided 95% lower bound of at least 65%. If B0's true accuracy is 66%, the chance of that is
     12% on validation (n=569) and 24% on all of 2016-2023 (n=2,191). About 14,000 games would be needed for 80% power.
2. **What existing data can do.** It can *estimate* B0's accuracy on games B0 has never been scored on, within ±2 to ±4 points, and
   say whether the point estimate reaches 65%. Every such result is labelled "retrospective, ancestor-exposed".
3. **What the claim needs.** A prospective evaluation of the frozen B0 on official ledger entries from 2027 on, with a fixed design
   (section 2.9). Even there, "demonstrated" is likely only if the true rate is about 68% or more. That is above the market's 66.7%
   on tune, and an independent model is unlikely to reach it.
4. **The honest headline** is therefore the point estimate with its exact 95% CI and a mechanical label (2.7). "Consistent with 65%"
   may be the most that can ever be said.
5. **Priorities.** More model R&D on the reused tune window cannot move straight-up accuracy by a detectable amount:
   - Closing the *whole* log-loss gap to the market is worth about +1.4 points.
   - An F1-sized gain is worth about +0.3 points.
   - Detecting a +1 point gain needs about 3,000-9,000 games.

   The bottleneck is a legitimate evaluation sample and operational coverage, not the model (section 4).

## 1. Samples that could test the claim

**B0's ancestry, which matters for every window below.**
- B0 is v0's schedule context plus `elo_diff`, without v0's QB-change flags (those use the actual starter, an oracle).
- The Elo constants are v0's (`src/features.py add_elo`: K=20, home advantage 55, reversion 0.33), and so is the logistic C=0.05
  (`src/backtest.py lr`). The repository has no tuning record for any of them; the lead's provenance auditor reports the same.
- The margin head's ridge alpha=10 is the Phase 2 `GaussianLinear` default, also with no tuning record. It affects only the
  secondary margin-sign pick.
- The auditor reports, and I did not verify, that the features themselves do not leak: replaying Elo and `indoor_prior` over the
  1,869 tune games gave zero mismatches, and a scramble test showed scores not yet available left the features unchanged.
- The v0 README says the following were done on 2010-2019, which it describes as "used for tuning" (lines 171-176):
  - Elo tuning was tried, gave "negligible gain, so defaults kept".
  - Rolling team statistics and injury counts were dropped because "dev accuracy fell 0.5-1 pt".
  - "2020+ was scored once".
- The run metadata confirm what was scored:
  - `legacy_dev` covers 2010-2019.
  - `legacy_holdout` covers 2020-2026, which includes the 2026 games played before 2026-12-09.
  - `official_dev` covers 2009-2021, pooled.
  - `official_validation` covers 2022-2023.
  - Each covers v0_elo, v0_elo+qb, v0_market, base rate and rule baselines.
- The selection pressure on B0's design is mild: defaults were kept and features were dropped. But it is real, and
  **B0 is not blind on any retrospective season.**
- The exposures grade as follows:
  - confirm 2016-19: B0's design was chosen with sight of these seasons, so they are the weakest;
  - confirm 2020-21 and validation 2022-23: v0 holdout, scored but never used for design;
  - 2027 onward: the only seasons that informed nothing.

| Sample | n (games, ties included) | Exposure history | A result there can establish | It cannot establish |
|---|---|---|---|---|
| Tune 2009-2015 | 1,869 (1,866 non-tie) | Development data, re-used for about 120 logged variants. 2010-2015 was also v0's tuning window. B0 scores 65.86% (classifier) or 66.02% (margin sign); the market favourite 66.67%; always-home 56.97% | Planning priors only | Anything about unseen performance |
| Confirm 2016-2021 | 1,622 | Closed (`g3_cleared = false`). Exposure: 2016-19 was v0's tuning window; v0 was scored on 2020-21 (legacy holdout); pooled 2009-2021 v0 metrics were inspected (W3); Elo's margin RMSE and bias were revealed by W1; the starter gate W2 ran here. Straight-up accuracy is not in K3. B0 was never scored here | A retrospective estimate of B0 on games B0 was never scored on, ±2.3 pts. The 2016-19 block is design-exposed | Demonstration, and blindness (see the traps below) |
| Validation 2022-2023 | 569 | v0 models and rule baselines were scored twice (legacy holdout and Phase 0 `baseline verify`). No B0 or Phase 2 model was scored. No design choice drew on it | The cleanest retrospective estimate, ±3.9 pts | Satisfying the requirement (even a lower bound ≥ 65%, which needs ≥ 68.4% observed, is retrospective only); blindness for any Elo-family model |
| Contaminated 2024-2025 | about 570 | Inspected before any lockbox existed | Nothing (one descriptive report per D6 only) | Anything |
| 2026, remaining games | at most 77 (64 regular season after week 14, plus 13 playoff games) | Unseen. But official issuance is held, so no official entries exist; the ledger has provisional entries only, with partial coverage (not opened). The 2026 games already played were scored for v0 in `legacy_holdout` | An operational rehearsal (coverage, timing, audit) | Any accuracy claim: at n=77, P(p̂ ≥ 65% \| true 62%) = 0.26 |
| 2027 onward, prospective | about 285 per season (272 regular season plus 13 playoff games) | Genuinely unseen, provided the model and procedure are registered before the season | The only sample that can carry the owner's claim; tier "prospective" | One season alone is weak: P(demonstrated \| 66%) = 0.10 |

**Validation 2022-23 in detail.**
- **The existing rules do not allow scoring B0 here.** PHASE3_PLAN section 10 says a candidate "needs a pass on an uncontaminated
  window … Skipped entirely if nothing qualifies". PHASE2_REPORT Step 7 records the owner's decision not to spend validation,
  because nothing was kept. B0 has passed nothing on an uncontaminated window.
  - K3's `margin_B0_vs_constant` on confirm might later count as a pass, but W1 has partly exposed that comparison.
  - So scoring B0 here is an **owner exception** that uses one of the three once-only slots (decision 4).
- v0_elo's validation accuracy has been on file since Phase 0 and has probably been seen. v0_elo uses the same Elo and context
  inputs as B0, plus the oracle QB flags, which can flip picks; their agreement rate was never measured. That number is therefore
  a close preview of B0's.
- This does not bias B0's measured accuracy. B0 was fixed in Phase 2 by a procedure that never touched validation, and nothing
  was changed after that look.
- It does open a forking-paths channel: the decision to spend validation on B0, and how to word the result, could be conditioned
  on the preview. Pre-registering the procedure and committing to report whatever comes out closes most of that channel.
  Disclosure closes the rest.
- A genuinely new model is cleaner on validation, *provided* no design choice drew on the v0 validation numbers. But its picks
  would still agree with v0's on most games, so most of its "news" sits in the games where it disagrees with v0.
- **Training rule.** PHASE3_PLAN section 5 says validation candidates train on seasons before 2022 only. That means one artifact
  fitted on 1999-2021 scores both 2022 and 2023, with Elo *state* still updating and no 2023 refit. This differs slightly from the
  per-season refit behind the tune 66%. For a 6-feature logistic regression the difference should be small, but the report must
  say so. The existing rule takes precedence.

**Confirm 2016-2021: two traps.**
- **(a) Timing trap.** K3's `margin_B0_vs_constant` scores B0's margin head on confirm game by game. Once those forecasts and the
  outcomes sit together, margin-sign straight-up accuracy can be computed, and in practice someone will see it.
  - If accuracy on confirm is to count as pre-declared, the amendment must be committed **before** `g3_cleared = true`.
  - Otherwise the owner should forbid in writing computing it from the K3 files.
- **(b) Subtraction trap.** On file are v0_elo's tune accuracy (`screening.md`: 0.6635) and the pooled 2009-2021 `official_dev`
  v0_elo metrics. Together they approximately reveal v0_elo's confirm-only accuracy. I did not compute it; nobody should.
  - A Phase 2 command (`phase2 screen` and the others) run on confirm would also expose B0 there outside the register
    (G3 decision 5).

## 2. Pre-declared procedure (to adopt and commit before any scoring)

**2.1 The frozen model.**
- "The model" is the **B0 logistic classifier**, and its pick is `p_home_win >= 0.5` → home.
- Reasons:
  - It is what the live artifact publishes: `artifact.predict_matrix` returns `expit(logit)` as `p_home_win`, and the ledger
    stores that value.
  - Accuracy, log loss, Brier and calibration then all describe the same object.
- It is *not* chosen for its tune accuracy. The margin-sign pick scored 66.02% against the classifier's 65.86%, a gap of about
  3 games in 1,866.
- The margin-sign pick (`mu_m >= 0` → home) is reported as a secondary result, with the number of games where the two disagree.

**Registration.** A committed file, for example `[accuracy_target]` in `config/phase3.toml` plus this procedure as a document, with
its sha256 recorded in the window-use log. It names:
- the recipe:
  - `B0_FEATURES`;
  - `LADDER_VERSION p2.ladder.1`;
  - ladder hash `d1de8701c0fb353f`;
  - model hash `7f493a86d1964f71`;
  - Elo constants K=20, home advantage 55, reversion 0.33;
  - C = 0.05, median imputation with indicators, standardisation;
- the hashes and commit:
  - Phase 2 config hash `7ae015e3863c`;
  - Phase 3 config hash at registration;
  - the code commit;
- **per scored artifact**, `model_id:params_hash` and `train_seasons`:
  - **validation, only under the owner exception of decision 4:** the artifact trained on 1999-2021, entered in
    `[gates] validation_candidates`;
  - **prospective:** each season's live artifact (fitted once on 1999..Y-1), registered before that season's first final cutoff;
  - **confirm, if used:** the per-season walk-forward refits, identified by recipe hash plus frame hash.

**2.2 Eligible games.**
- Every played game of the sample, **regular season and playoffs, neutral sites included** (home = the schedule's home team). This
  is the existing `[definitions] games` rule. Nothing is excluded for confidence, week or opponent.
- **Retrospective windows:** a game whose prediction the input guard refuses stays in the denominator and is counted as wrong in
  the primary figure (coverage should be about 100%).
- **Prospective:** one qualifying entry per game, fixed in advance:
  1. the official primary-role entry, if one exists;
  2. otherwise, the *last* primary-role provisional entry with `games_ahead = 0` issued before kickoff, its time evidenced by the
     hash chain and the pushed commit;
  3. otherwise the game counts as **wrong**.
- Report coverage by tier (official / fallback / missing) beside the result, and a secondary official-only figure.
- If official coverage is below 90%, the result is labelled "operationally incomplete".
- Using provisional fallbacks needs the owner to amend "only official entries are scored" (decision 6). Without that amendment,
  rule 2 is dropped and missing entries count as wrong.
- Entries flagged `schedule_changed_after_issue` stay in the denominator unless the teams changed. They are counted and reported.

**2.3 Ties and pick'em games.**
- Tied games are excluded from accuracy, log loss and Brier, because the classifier is trained without ties. n is therefore the
  number of non-tie games, and the tie count is reported. Sensitivity: ties counted as half right.
- An exact `p_home_win = 0.5`, or `mu_m = 0`, picks home. The count is reported.
- The market's pick follows `experiments/phase3/benchmarks/straight_up_tune.py` verbatim:
  - the favourite by `spread_line` sign;
  - on a pick'em spread, the de-vigged moneyline;
  - if that is missing or exactly 0.5, the game counts as half right.

  Counts are reported, and every market comparison uses only games that have a line.

**2.4 Metrics.**
- **Primary:** straight-up accuracy = correct picks / non-tie games.
- **Secondary, all reported, none used to choose anything:**
  - log loss and Brier, each with a (season, week) cluster-bootstrap CI;
  - calibration slope and intercept with CIs;
  - calibration-in-the-large (mean predicted vs observed home-win rate);
  - a 10-bin reliability table and ECE;
  - accuracy by predicted-probability band, *all* bands together, never a band alone as a headline;
  - **home/away:** accuracy when picking home vs picking away (with counts), accuracy in home-won vs away-won games, and the sample's
    home-win rate;
  - **seasons:** a table with n, accuracy and exact CI, log loss, Brier, always-home and market accuracy per season;
  - regular season vs playoffs;
  - the margin-sign pick.

**2.5 Comparisons, on identical games.**
- The tune figures quoted in this section use B0's margin-sign picks, because that is what the benchmark computed. The classifier's
  figures will differ slightly.
- **Always-home:** paired accuracy difference with CI; exact one-sided McNemar test (B0 better) on the games where B0 picks away.
  On tune: +9.1 points, p = 5e-12.
- **Market favourite (context only, never a gate):**
  - Paired accuracy difference with a Newcombe paired-score CI, and an exact **two-sided McNemar** test on the discordant games.
  - Also the agreement rate, and B0's share of wins where the picks differ. On tune: 85.3% agreement, 274 discordant games, B0 right
    in 131 (47.8%), difference -0.64 points, p = 0.51.
  - De-vigged market log loss and Brier on the same games. On tune: 0.6074 vs B0's 0.6213.
  - The SE of the paired difference is about 1.6 points at n=569 and 0.8 at n=2,191, so it rarely resolves a sub-point gap.
  - The market's capture time is unknown (probably closing), so it is an upper-bound benchmark.
- **B0, when a challenger is scored:** paired McNemar on picks plus the log-loss difference with a cluster-bootstrap CI.
  B0-relative and market-relative results are reported in separate paragraphs, as the project already requires.

**2.6 CI method.**
- **Primary:** exact game-level binomial (Clopper-Pearson).
  - The two-sided 95% interval is for reporting.
  - The one-sided 95% lower bound is for the decision.
- This is supported by the tune data. Across seasons the accuracy scatter is binomial: chi² = 6.7 on 6 df (p = 0.35) for the
  classifier and 4.8 (p = 0.57) for the market.
- **Secondary:** (season, week) cluster bootstrap, 4,000 percentile resamples, as used elsewhere in the project.
- **Season-clustered intervals are not used for decisions.** With 2-8 seasons they are unstable: with 2 seasons, t(1) = 6.3.
  A season t-interval is shown descriptively when there are at least 5 seasons.
- Every report states that the CI describes *these seasons*. Projecting to future seasons adds between-season variance. With a
  season effect of τ = 0.02, an inflated interval cuts P(demonstrated) at p=0.66, n=569 from 0.17 to 0.11 (`power_output.txt`).

**2.7 Labels, assigned by rule.**

| Label | Rule |
|---|---|
| **DEMONSTRATED** | One-sided 95% Clopper-Pearson lower bound ≥ 0.65 **and** one-sided 95% cluster-bootstrap lower bound ≥ 0.65 |
| **MET (point estimate only)** | p̂ ≥ 0.65, not demonstrated |
| **NOT MET, consistent with 65%** | p̂ < 0.65 and the two-sided 95% exact upper bound ≥ 0.65 |
| **REFUTED** | Two-sided 95% exact upper bound < 0.65 |

- **Only the pre-named primary tier can satisfy the owner's requirement.** I recommend the prospective tier, because it is the
  only genuinely unseen one. The owner names it before anything is scored (decision 3).
- **Retrospective tiers** (validation, and confirm if amended in) get the estimate and CI. Their labels carry a prefix and cannot
  satisfy the requirement. For example: "retrospective: lower bound ≥ 65% (does not satisfy the requirement)".
- **"Demonstrated on at least one tier" is forbidden wording.** If any tier could be quoted, the chance that some tier shows a
  lower bound ≥ 65% when the truth is exactly 65% would be 9.4% with two tiers and 13.6% with three, not 5%.
- **Headline template:** "B0 picked X of N non-tie games correctly (p̂, exact 95% CI a-b) on [sample], evidence tier
  [retrospective, ancestor-exposed / prospective]. 65% target: [label]."
- The words "achieves 65%" may be used only with DEMONSTRATED on the primary tier.
- Training-window results, high-confidence subsets, single seasons inside a larger sample, and unverified reports never carry a label.
- **The honest headline is the estimate and its CI, not "met".** Near 65%, "met" is a coin flip: P = 0.51 at a true 65% for any n.
  At n = 272 it still occurs 16% of the time when the truth is 62%.

**2.8 Multiplicity.**
- One primary hypothesis per evidence tier: B0's accuracy ≥ 65%.
- The tiers (validation, confirm if amended in, prospective) are reported separately and never pooled for a label. A pooled
  retrospective figure may be shown, labelled descriptive.
- If challengers share validation (at most three candidates):
  - B0 stays the primary, and the headline stays B0's whatever the challengers score.
  - A lower-bound label for any candidate uses Holm over the candidates at a family-wise one-sided α of 0.05. For three
    candidates that means 0.0167 for the best one, which at n=569 requires 69.4% observed (395 of 569).
  - Picking among candidates by their validation accuracy is forbidden. The best-of-k accuracy is never the headline.

**2.9 Prospective design (2027 onward).**
- **Look 1:** all games of the 2027 and 2028 seasons (about 570), at one-sided α = 0.02. Demonstrated needs ≥ 69.3% observed.
- **Look 2:** the season in which cumulative qualifying games reach 1,770, at α = 0.03. This is about 2032 and coincides with the
  F1 shadow decision point. Demonstrated needs ≥ 67.2% observed.
- α totals 0.05 by the union bound.
- Look 1 gives the first prospective label; Look 2 supersedes it.
- Annual descriptive tables are allowed, labelled "accumulating, no claim". No other look, early stop or extension is allowed.
- P(demonstrated at either look) is 0.04 if the true rate is 65%, 0.18 at 66%, 0.79 at 68% and 1.00 at 70%.
- The remaining 2026 games are a rehearsal only.

## 3. Power and sample size

Model: X ~ Binomial(n, p) correct picks.
- P(point estimate ≥ 0.65) = P(X ≥ ⌈0.65n⌉).
- "Demonstrated" means X ≥ x_c, where x_c = min{x : P(X ≥ x | p = 0.65) ≤ 0.05}. This is equivalent to a one-sided 95%
  Clopper-Pearson lower bound ≥ 0.65.
- P(demonstrated) = P(X ≥ x_c | p). All values are exact binomial tail sums (`power.py`). n counts non-tie games; ties reduce it by
  about 0-1%.
- The table uses the Clopper-Pearson criterion alone. DEMONSTRATED also requires the bootstrap lower bound, so the
  "demonstrated" column is a slight upper bound.

Each cell shows **P(p̂ ≥ 0.65) / P(lower 95% bound ≥ 0.65)**.

| n | x_c/n needed to demonstrate | p = 0.62 | 0.64 | 0.65 | 0.66 | 0.68 | 0.70 |
|---:|---:|---|---|---|---|---|---|
| 77 (rest of 2026) | 0.753 | 0.260 / 0.009 | 0.390 / 0.023 | 0.462 / 0.035 | 0.536 / 0.051 | 0.679 / 0.103 | 0.802 / 0.186 |
| 272 (one regular season) | 0.702 | 0.163 / 0.003 | 0.382 / 0.018 | 0.518 / 0.040 | 0.653 / 0.079 | 0.864 / 0.237 | 0.966 / 0.498 |
| 569 (validation) | 0.684 | 0.074 / 0.001 | 0.322 / 0.016 | 0.514 / 0.050 | 0.705 / 0.125 | 0.940 / 0.446 | 0.995 / 0.815 |
| 1,622 (confirm) | 0.670 | 0.006 / 0.000 | 0.198 / 0.006 | 0.497 / 0.046 | 0.800 / 0.201 | 0.995 / 0.810 | 1.000 / 0.996 |
| 2,191 (confirm + validation) | 0.667 | 0.002 / 0.000 | 0.161 / 0.004 | 0.495 / 0.047 | 0.835 / 0.244 | 0.999 / 0.903 | 1.000 / 1.000 |
| 3,000 | 0.665 | 0.000 / 0.000 | 0.131 / 0.002 | 0.508 / 0.048 | 0.880 / 0.302 | 1.000 / 0.965 | 1.000 / 1.000 |

**Games needed for 80% power to demonstrate** (normal approximation, one-sided 5%):

| True accuracy | Games needed | Seasons (285 games each) |
|---:|---:|---:|
| 0.66 | about 14,000 | 49 |
| 0.67 | 3,483 | 12 |
| 0.68 | 1,540 | 5.4 |
| 0.70 | 548 | 1.9 |

**Refuted** (two-sided 95% upper bound < 0.65). If the truth is 62%, the chance is 0.29 at n=569 and 0.82 at n=2,191. If the truth
is 66%, it is at most 0.008 at every n, so a genuinely good model is almost never wrongly refuted.

Reading:
- Near the realistic true rate of 65-67%, larger samples mainly sharpen the estimate. They rarely deliver "demonstrated".
- At n ≥ 1,622 the point-estimate label becomes informative. If the truth is 62%, p̂ ≥ 65% has a chance of 0.6% or less.
- At n ≤ 285 the point-estimate label is close to noise.

## 4. Priorities: more R&D or a legitimate sample?

**The bottleneck is the sample, not the model.** Four reasons:

1. **Accuracy barely moves with log loss.** Take a calibrated forecaster whose latent home-win logit is normal, matched to the
   57% home rate. This is an illustrative mapping (`power.py`), not data. In it, a log-loss gain of 0.001 is worth about
   +0.1 accuracy point:
   - B0's 0.6213 maps to 65.3%;
   - an F1-sized gain (-0.0028) maps to 65.6%;
   - the oracle-QB ceiling (-0.0033) maps to 65.7%;
   - the market's 0.6074 maps to 66.7%, which matches the market's observed 66.67% on tune.

   So the entire remaining gap to the market is worth about +1.4 points. B0's observed 65.9% sits about 0.5 points above its
   mapped value, which looks like a mildly favourable draw. Plan for a true rate of about 65-66%. It may be lower in recent seasons
   if home advantage has declined (B0 learns its home term slowly, from every season since 1999).
2. **Accuracy gains are statistically invisible.** A challenger's picks differ from B0's on roughly 5-15% of games. Detecting a
   +1 point gain (one-sided McNemar, 80% power) needs about 3,000 games at 5% disagreement and 9,300 at 15%. A +0.5 point gain needs
   12,000-37,000. Phase 2's best groups (F1, F9) imply about +0.2-0.3 points: undetectable in accuracy on any available sample.
   R&D has to be judged on log loss, never on accuracy.
3. **Selection optimism from re-using tune.**
   - About 120 variants have been scored there. Any best-of-K winner's tune gain is inflated (F1's -0.0028 is the best of ten,
     then nominated).
   - B0 itself was not selected by searching tune for accuracy, so its 66% carries little search optimism. It is still in-sample
     with respect to v0's design choices (2010-2015 lies inside v0's tuning window) and was looked at many times.
   - Each further tune-selected variant adds optimism and no evidence about unseen games.
4. **The ceiling is near the market.** On tune the market favourite is 66.7% and is not distinguishable from B0 straight-up
   (McNemar p = 0.51); its edge shows in log loss. An independent model with no market inputs is unlikely to exceed market-level
   accuracy. "Demonstrated" needs a true rate of about 68% or more for feasible samples, so it is unlikely for *any* honest model.
   The target is roughly "market-level straight-up accuracy". Whether it is met will depend as much on season-to-season
   predictability as on the model: market favourites on tune ranged from 62.9% to 70.7% by season.

**R&D directions that could plausibly add 1 point or more.** Only information the market prices and B0 lacks:
- **Quarterback availability.** The v0 oracle diagnostic caps it at about 0.003 log loss in that formulation, but a stronger
  QB-value model with timely starter information could do more.
- **The obstacle is data, not modelling.** Point-in-time starter, inactive and injury timing is missing historically (2009 and
  2025-26 untimed; actual starters forbidden). It can only be built and judged prospectively: timestamped capture from now on,
  entering a model registered before a future season.
- **Minor items, each probably at most 0.5 point:** time-varying home advantage (helps calibration more than picks), preseason priors
  from roster continuity, travel and rest.
- **Recommendation:** stop accuracy-motivated R&D on tune. Put the effort into:
  1. this procedure;
  2. operational coverage for 2027 official entries;
  3. prospective capture of timestamped QB and injury data.

## 5. Decisions for the owner

1. **Confirm and accuracy, before `g3_cleared = true`.**
   - Either commit an amendment that adds one secondary readout to the confirm comparison family (B0 classifier accuracy and
     win-probability metrics per this procedure; no selection), or forbid in writing any accuracy computed from the K3 files.
   - *Recommend: amend.* K3 will make margin-sign accuracy computable anyway, and a declared readout beats an informal look.
     Label 2016-19 "v0 design window".
   - Also *recommend* allowing the `cli_phase2.py` guard (G3 decision 5).
2. **Which output is the model.** *Recommend: the published classifier `p_home_win`*, with the margin sign as a secondary.
   Decide before any scoring.
3. **Claim language and the primary tier.**
   - Adopt the labels in 2.7 and the headline template.
   - Before anything is scored, name the single tier that can satisfy the requirement. *Recommend: prospective.*
   - Accept in advance that "demonstrated" is unlikely, and that "consistent with 65%" or "met on point estimate" may be the
     honest ceiling. *Recommend: adopt.*
4. **Validation 2022-23: an exception to two existing rules.** PHASE3_PLAN section 10 requires a pass on an uncontaminated window
   first, and your Phase 2 Step 7 decision left validation unspent. The options:
   - **(a)** Grant an explicit exception. Register the B0 artifact trained on 1999-2021 as one of the three once-only candidates
     and score it once under this procedure, after decisions 1-3 are committed. Label it "retrospective; v0_elo preview on file".
   - **(b)** Leave validation unspent and rely on a confirm readout (decision 1) plus the prospective evaluation.
   - *Recommend (a)*, because it is the cleanest retrospective estimate and no other candidate qualifies. But it cannot satisfy
     the requirement, and (b) is fully consistent with the existing rules.
5. **Prospective evaluation.**
   - Designate the official primary entries of the frozen B0 from 2027 on as the evaluation sample for this target. That amends
     "2026+ informational" for this purpose only, with nothing tuned on it.
   - Adopt the two looks of 2.9.
   - Before 2027 week 1, enable official issuance and arm **every** slate (D10, D14, D16). The denominator is all games, so
     selective arming or non-issuance cannot subset the sample.
   - *Recommend: yes.*
6. **Fallback entries.** Allow the last pre-kickoff provisional entry with `games_ahead = 0` to stand in for a missing official
   entry, as in 2.2. *Recommend: yes, as the primary rule, with an official-only secondary figure.* If declined, missing entries
   count as wrong.
7. **The rest of 2026.** An operational rehearsal (coverage, timing, audit) only, and only if the automation review allows it.
   *Recommend: no accuracy figure is labelled.*
8. **Challengers.** None is scored for the target unless it is frozen and registered first. Holm applies across candidates, and
   B0 remains the headline. *Recommend: adopt.*
9. **R&D.** *Recommend: pause accuracy-motivated R&D on tune* and prioritise 2027 coverage and prospective QB and injury data capture.
10. **Capture cadence for QB and injury data (added by the lead after checking the code; plan only).** The capture mechanism
    already exists, so the open question is how often it runs.
    - Injury rows: each `python -m nflpred data update` records every injury row version it has not seen before, with our own
      `first_seen_at` time, in an append-only data ledger (`nflpred/data/tables/injuries.py`, basis `first_seen_live`). That time
      is an upper bound on when the row was published, so features built on it cannot leak; they can only be late.
    - Depth charts from 2025 carry the source's own snapshot timestamps and are usable while the depth-chart validation passes
      (`docs/DATA_SOURCES.md`).
    - What is missing is regular refreshes. A row version that appears and is replaced between two refreshes is never seen, and
      a late change is only seen at the next refresh.
    - Options:
      (a) manual cadence: the owner runs `data update` (refresh only, no issuance) at least daily from Wednesday to Sunday
          during the season, and again inside each pre-kickoff window;
      (b) the same cadence run by the D14 runner, once the automation review approves it;
      (c) no regular cadence (capture happens only when a person happens to run a refresh).
    - *Recommend: (a) until (b) is approved.* Neither changes the model. A QB- or injury-aware challenger can be judged only
      prospectively, after it is registered before a season (decision 8).
