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
