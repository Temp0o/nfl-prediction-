# Pre-registration R1: do the two flagged Phase 2 groups combine? (written and committed before any run)

Status: PRE-REGISTERED by the lead on 2026-12-15, after the owner's directive to keep improving the model under all restrictions. Nothing below has been run when this file is committed.

## Why this experiment

- Phase 2 flagged two feature groups individually, though neither passed the family-wise screen:
  - F1 (score-margin ridge rating): -0.0028 log loss against B0 on tune;
  - F9 (QB expected value from the expected-starter model and timestamped injury reports): -0.0018.
- They measure different things (team strength from scores, quarterback availability), so their gains may add.
- F1 is already the frozen shadow model, judged prospectively (plan section 8). The question is whether a model with both groups is worth registering as a challenger for the 2027 prospective evaluation (evaluation design decision 8).
- A tune result can only propose a challenger. It cannot validate one.

## Candidates (family K = 2; nothing else is run)

- **C1, joint fit.** `B0+score_ridge+qb_expected_value`: one logistic classifier on B0's features plus both groups' columns (`game_model.with_groups`), walk-forward on tune exactly as Phase 2 walked its ladder.
- **C2, zero-parameter blend.** The average, on the logit scale, of the walk-forward probabilities of B0+F1 and B0+F9. Nothing is fitted.

Also run, as checks and not candidates:
- B0, B0+F1 and B0+F9 from the same frames. They must reproduce the saved Phase 2 run files (`data/runs/phase2/*tune-final*`) to 1e-9, or the run is void.

## Data, window, metric

- **Window:** tune 2009-2015 only, final cutoff, the 1,866 non-tie games, walk-forward with Phase 2's protocol. Frames are built only through 2015, so no later season is loaded.
- **Inputs:** exactly Phase 2's inputs (`rating_study.load_inputs`, `qb_study.load_qb_inputs`): no actual starters, no market, missing injury report = unknown.
- **Primary metric:** per-game log loss.
- **Comparator:** B0+F1, the existing frozen shadow candidate. The question is whether anything beats what is already registered.
- **Interval:** paired difference (candidate minus B0+F1), 95% cluster bootstrap over (season, week), 4,000 resamples. Holm across the K = 2 candidates, using the bootstrap's one-sided p, taken as the share of resamples with difference >= 0.
- **Secondary, never decisive:** accuracy, Brier, calibration slope, the difference against B0, per-season differences.

## Decision rule

- A candidate is **promising** only if both hold:
  - (a) its Holm-adjusted one-sided p against B0+F1 is below 0.05;
  - (b) it beats B0+F1 in at least 5 of 7 seasons.
- If one candidate is promising: propose it to the owner as a 2027 prospective challenger. The owner decides whether to register it and freeze it before the season. B0 stays the headline.
- If both are promising: propose the one with the lower log loss.
- If neither is promising: this line stops. A null result is reported as such and is not followed by variants of C1 or C2 on tune.

## Known biases, stated in advance

- F1 and F9 were picked for this experiment because they looked best on the same tune games. Both candidates therefore inherit selection optimism against B0. The comparison against B0+F1 shares that optimism, which is why it is the primary comparator.
- At most 2 new real-data variants are added to `experiments/phase3/variants_log.jsonl`. The reproduction checks re-run existing variants and add 0.
- The tune authorisation is recorded in `experiments/phase3/window_use.jsonl`. Phase 2's authoriser is also called, as its walk-forward requires.

## Script

`experiments/phase3/r1/combined_groups.py` (written after this file and committed with its output).
