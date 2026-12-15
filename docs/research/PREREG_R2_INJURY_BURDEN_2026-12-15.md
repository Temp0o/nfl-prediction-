# Pre-registration R2: non-quarterback injury burden (written and committed before any code or run)

Status: PRE-REGISTERED by the lead on 2026-12-15. This is family 2 of at most 3 after Phase 2 (cap in `docs/PROGRESS_LOG.md`, "Next tasks"). No feature code exists when this file is committed.

## Why

- The market prices injury news, and B0 lacks it.
- Phase 2 used the timestamped injury reports only for the quarterback (F9 expected value, F10 uncertainty). No group measured the rest of the roster.
- This is the one piece of point-in-time information already in the repository that no model has used.
  - The free-source assessment found no better-dated external source (`docs/research/DATA_SOURCES_ASSESSMENT_2026-12-15.md`).
  - The legacy model's injury features made it worse (legacy dev log loss: elo+form 0.6249, elo+form+inj 0.6286). They were not point-in-time, but their failure is a reason to expect a null.

## Feature (one group, fixed now; no grid)

`injury_burden` adds two columns, `inj_burden_home` and `inj_burden_away`, for each team at the game's final cutoff (kickoff minus 90 minutes).
- **Inclusion:** the latest report row per player known STRICTLY before the cutoff (`known_at < cutoff`, `known_at_basis` in {`source_timestamp`, `first_seen_live`}), for the team's game that week. Quarterbacks are excluded: F9 covers them.
- **Weights by report status:**
  - Out 1.0;
  - Doubtful 0.75;
  - Questionable 0.25;
  - IR / PUP / suspended rows, if present in the report, 1.0;
  - any other status 0.
- **Weights by position group**, fixed in advance and not tuned:
  - OL 1.0, DL 1.0, LB 0.8, DB 0.8, WR 0.8, TE 0.6, RB 0.6;
  - K/P/LS 0.3;
  - unknown 0.5.
- **Value:** the sum of status weight times position weight.
- **Missing is unknown, not healthy:**
  - when the team-game has no report rows known at the cutoff (`injury_coverage` not `timed`, or 2009), the value is missing, and the classifier's existing missingness indicator handles it;
  - a missing value is never set to 0.
- No actual starter and no game-day inactive list is used.

## Model and comparison (family K = 1)

- **Candidate C:** B0+F1 plus `injury_burden`, a logistic classifier with the same factory, walk-forward on tune exactly as Phase 2.
- **Comparator:** the incumbent frozen shadow B0+F1.
- **Window:** tune 2009-2015 only, frames built through 2015, final cutoff, the 1,866 non-tie games.
- **Metric:** per-game log loss. 95% cluster bootstrap over (season, week), 4,000 resamples, seed 20261215.
- **Decision rule:** promising only if both hold:
  - (a) the one-sided p of (C minus B0+F1) is below 0.05;
  - (b) C beats B0+F1 in at least 5 of 7 seasons.
  - If promising: it is proposed to the owner as a candidate for the single shadow challenger slot. The owner decides; nothing changes automatically.
  - If not: the line stops, with no variants on tune. The result is reported either way, and it is final as run: it will not be re-run with another seed or more resamples.
- **Validity checks, required before the result is read:**
  - B0+F1 re-walked from the same frames reproduces `data/runs/phase2/*B0+F1_score_ridge-tune-final*` to 1e-9;
  - a point-in-time replay test of the new feature: scrambling every report row known at or after the cutoff leaves the feature unchanged;
  - an independent code review of the feature before the real run.
- **Variants:** 1 added to `experiments/phase3/variants_log.jsonl`.

## Expected outcome, stated in advance

A null result is the most likely outcome. If an effect is there at all, it is probably below 0.002 log loss, about the smallest this window can detect.

## Amendment A1 (lead, 2026-12-15; committed before the tune window was authorised and before any R2 outcome was seen)

Why: the independent code review of the feature (fresh context, verdict ACCEPT-WITH-FIXES; report summarised in `docs/PROGRESS_LOG.md`) found that the walk-forward cannot learn anything from the new columns in the first two tune folds. The 2009 fold trains on 1999-2008 and the 2010 fold on 1999-2009, and no report before 2010 has a verifiable time, so the columns are entirely missing in those training rows. The imputer drops them, and C equals B0+F1 up to floating-point rounding (about 1e-16) in 2009 and 2010. Rule (b) as written counted a season as better on a strict `< 0`, so those two seasons would be decided by rounding noise. Nothing in this amendment was informed by an R2 outcome: none had been computed. The owner may overrule it; a promising result is only ever a proposal to the owner.

1. **Ties.** A season with |mean(C minus B0+F1)| below 1e-9 is a tie and never counts as a win. Wins are counted as a season mean below -1e-9.
2. **Rule (b) restated over the seasons in which C can differ:** C must beat B0+F1 in at least 4 of the 5 seasons 2011-2015 (80%). That is no looser than the registered 5 of 7 (71%). Read literally with ties as non-wins, 5 of 7 would mean 5 of 5, which was not the intent. Rule (a) is unchanged: the one-sided p over all 1,866 games is below 0.05. The tied seasons add nothing to the mean.
3. **Coverage guard (the run is void otherwise).** The share of tune games with a non-missing value is checked per column and per season, both on the feature before the window is authorised and on the walked frame. Required: 2009 = 0; 2010 at least 0.95; each of 2011-2015 at least 0.99. A frame built without the injury reports would otherwise give an all-missing column and a silent false null.
4. **Era diagnostic (reported only; it cannot change the decision and adds no variant).** In the 2011-2015 training rows, the missingness indicator is about 1 for 1999-2009 and 0 afterwards, so it can act as an era dummy. A gain could then come from the era shift rather than from injury information. For each fold, C is refitted by hand on the same frame and must reproduce the walk's C predictions. The standardised coefficients of the two value columns and of the indicator columns are then reported. If C is promising, the proposal to the owner carries these coefficients and states whether the gain can be credited to the injury values.
5. **Accepted deviations of the feature from the text above (immaterial; the code is not changed):**
   - D1: a team-game whose only usable rows are quarterbacks is missing rather than 0. That is 3 sides in 2010-2015.
   - D2: the 0.3 weight covers the whole special-teams group, including KR, PR and H. That is 17 raw KR/PR rows in 2010-2015.
   - D3: when two rows of one player have the same `known_at`, the smaller weight is kept. There are 0 such ties in 2010-2015.
6. **Replay check as implemented.** The run script adds back, scrambled, every raw report row of a 2009-2015 game known at or after that game's cutoff, or with no verifiable time: 4,885 rows in the dry run. It also adds an at-cutoff copy of every usable row (30,250). The feature must not move; a negative control must move it. In addition, the Phase 2 harness runs invariance, replay and sensitivity at three Saturdays, and a check with every cutoff moved 54 hours earlier is run on the real rows.

## Result (run `f022801fd561`, 2026-12-15; final as run, not to be re-run)

Run from commit `4782c05`, which holds the amendment, the review fixes and the run script. The tune window was authorised once and recorded completed. There were 1,866 non-tie games. One variant was logged; the cumulative count is now 123.

**Validity checks**
- B0 and B0+F1 re-walked from the same frames reproduced the saved Phase 2 files to 1.1e-16.
- Coverage passed on the feature and on the walked frame:
  - 2009: 0
  - 2010: 0.959
  - 2011-2015: 0.992 to 1.0
- Point-in-time checks, all passed:
  - per-game replay: 4,885 late or untimed rows and 30,250 at-cutoff copies added back, and the feature did not move; the negative control moved it;
  - the harness at three Saturdays: invariance, replay and sensitivity;
  - the 54-hour early cutoff: 17,837 rows between the moved and the real cutoff.
- The ledgers and the lockbox log are unchanged.

| model | log loss | accuracy | Brier | minus B0+F1 (95% cluster CI) | minus B0 (95% cluster CI) |
|---|---|---|---|---|---|
| B0 | 0.6213 | 65.86% | 0.2164 | +0.0028 (+0.0006, +0.0049) | 0 |
| B0+F1 (incumbent shadow) | 0.6184 | 65.59% | 0.2151 | 0 | -0.0028 (-0.0050, -0.0007) |
| **C: B0+F1+injury_burden** | **0.6173** | **65.92%** | **0.2147** | **-0.0011 (-0.0049, +0.0026)** | -0.0039 (-0.0082, +0.0005) |

- **Rule (a): not met.** The one-sided p of (C minus B0+F1) is 0.286; it needed to be below 0.05.
- **Rule (b): met.** C was better in 4 of the 5 seasons 2011-2015.
  - Per season, C minus B0+F1:
    - 2011: -0.0031
    - 2012: -0.0047
    - 2013: +0.0058
    - 2014: -0.0015
    - 2015: -0.0043
  - 2009 and 2010 were exact ties, as expected.
- **Decision: not promising.** The line stops. Nothing is proposed, and no variant of this feature will be tried on tune.

**Era diagnostic (reported only):**
- The per-fold refits reproduce the walk exactly.
- The standardised coefficient of the away side's burden is +0.06 to +0.10 in every fold, which is the expected sign: more away injuries, more home wins.
- The home side's coefficient is close to 0 (+0.002 to +0.014), which is not the expected negative.
- The missing-indicator coefficients are of the same size (home +0.06 to +0.08, away -0.03 to -0.06). The two indicators are missing on almost the same games, so they are nearly collinear and only their sum (about +0.02 to +0.04) is meaningful.
- So even the small point gain could not be credited to injury information alone.

**Reading:**
- C's point estimate is close to R1's C1 (-0.0012 vs F1). Its interval is three times wider, and it is not distinguishable from the incumbent.
- The non-quarterback injury report, as fixed here, adds nothing detectable on 2009-2015.
- The run script's final console print referred to a key that the review fixes had renamed. It raised after `main()` had finished and written every output. That one line was corrected afterwards; nothing else in the script changed, and the run was not repeated.
