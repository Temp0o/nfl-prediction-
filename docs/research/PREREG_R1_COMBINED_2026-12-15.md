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

## Result (added after the run; run `97b38c3b81dd`, `experiments/phase3/r1/combined_groups.json`)

- **Validity check passed.** B0, B0+F1 and B0+F9, re-walked from frames built only through 2015, reproduce the saved Phase 2 files to within 3e-16.
- **Outcomes** (tune, 1,866 games; differences are candidate minus comparator; 95% cluster bootstrap):

| model | log loss | accuracy | Brier | vs B0+F1 (frozen shadow) | seasons better than B0+F1 | one-sided p / Holm | vs B0 |
|---|---|---|---|---|---|---|---|
| B0 | 0.6213 | 65.9% | 0.2164 | +0.0028 (+0.0006 to +0.0049) | 1 of 7 | | 0 |
| B0+F1 (comparator) | 0.6184 | 65.6% | 0.2151 | 0 | | | -0.0028 (-0.0050 to -0.0007) |
| B0+F9 | 0.6194 | 66.0% | 0.2155 | +0.0010 (-0.0013 to +0.0034) | 2 of 7 | | -0.0018 (-0.0034 to -0.0003) |
| **C1 joint B0+F1+F9** | **0.6172** | 66.0% | 0.2146 | **-0.0012 (-0.0024 to +0.0000)** | **6 of 7** | 0.028 / **0.056** | **-0.0040 (-0.0068 to -0.0013)** |
| C2 logit blend | 0.6186 | 66.2% | 0.2152 | +0.0002 (-0.0010 to +0.0014) | 3 of 7 | 0.61 / 0.61 | -0.0027 (-0.0042 to -0.0012) |

- **Decision under the pre-registered rule: neither candidate is promising.**
  - C1 meets the season condition (6 of 7) but misses the Holm threshold: 0.056 against the required 0.05.
  - That verdict is within resampling noise of the threshold. At 4,000 resamples a one-sided p near 0.028 has a Monte Carlo standard error of about 0.003. It was deliberately NOT re-run with more resamples or another seed: that would be the forking path the pre-registration exists to block.
  - C2 is no better than B0+F1.
- As pre-registered, this line stops here. No further variant of C1 or C2 is run on tune.
- **Reading (not a decision):**
  - C1 is the lowest tune log loss of any model in this project: 0.0040 better than B0, whose gap to the market is about 0.0135. The two differences are on slightly different game sets (1,866 and 1,852), so no exact share is given.
  - It is still a tune-window result with selection optimism (F1 and F9 were picked on these games), and its edge over the already-frozen F1 is not established.
  - Accuracy does not move: 66.0% against B0's 65.9%.
  - The owner may still choose to register C1 as a 2027 prospective challenger, but the rule written before the run does not recommend it, and the lead does not override that rule.
- **Variants:** 2 added (cumulative 122). Tune authorisation recorded in the window-use log; the lockbox access log is unchanged (5 lines).
