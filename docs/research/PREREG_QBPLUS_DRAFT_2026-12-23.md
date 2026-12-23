# QB+ challenger: DRAFT pre-registration (not registered)

Status: **draft**. Nothing is registered, served or scored. Registering it, or not, is the owner's decision (`docs/OWNER_DECISIONS.md`, E4).

## What it is (every setting fixed in `STATS_MEMO_ROUND3_2026-12-16.md`, without looking at any result)

1. Base: C1 as frozen in R1 (B0 + F1 + F9, `logreg_factory`, C = 0.05, B0's imputer). **C1 did not meet R1's pre-registered rule**, so
   registering QB+ would not be a promotion.
2. Expected starter inside F9's existing step: "QB1 on the last timestamped depth-chart snapshot before the cutoff, unless that player is
   listed Out or Doubtful at the cutoff, in which case QB2." No new column. Without a snapshot, F9's own rule stands.
   One detail the memo does not cover, fixed here: on a side with a chart, a player listed Out or Doubtful is never offered as the
   replacement candidate either.
3. Home advantage: fit with equal weights, then refit only the classifier's intercept with season weights 2^(-k/4).
4. Nothing else: no recalibration, no change of C, no team-specific home advantage.

Code: `nflpred/features/qb_chart.py`, `nflpred/models/qb_plus.py`, `tests/test_qb_plus.py`.

## The go/no-go check, run before any registration

`experiments/phase3/qbplus/outcome_free_gate.py` (result: `outcome_free_gate.json`). No outcome of a predicted game was fitted or compared.

| On the 224 games of 2026 played so far | Value |
|---|---|
| Team-games where the chart names a different quarterback | 51 of 448 |
| Movement caused by the override alone (sigma against C1 with the same intercept) | 0.037 (rule: keep if about 0.02 or more) |
| QB+ against B0 (sigma) | 0.089 |
| Picks that differ from B0 | 13 of 224 |
| Picks the override changes, against the same model without it | 4 of 224 (3 of them back to B0's pick) |

So the override stays. Most of the 0.089 is C1's own movement, not the override's: C1 alone is at 0.079 against B0, also with 13 differing
picks.

**This is not a measured gain.** The memo's expected gain is 0.1 to 0.25 accuracy points, and who won the games where the picks differ has
not been looked up and must not be used. On the chance of detecting it at Look-2:

- The memo's table gives about 0.6 (log loss) or 0.7 (margin CRPS) at sigma 0.089, **only if the whole movement is right** (a gain of about
  0.004 log loss, more than the memo expects).
- At a gain of 0.0025 the same arithmetic gives about 0.3 (log loss) and 0.4 (margin CRPS).
- The CRPS figures are further optimistic: they use the classifier's sigma, which includes an offset the margin head does not get.

## Known limits

- How often the expected starter starts is estimated mostly from seasons without depth charts, so it understates the chart's reliability.
  Adding 2025's chart rows moves that shared estimate by up to 0.035, which is why every 2026 quarterback value moves a little.
- The Out/Doubtful clause has not run on real data: it moved 0 team-games, because 2025-2026 injury reports have no usable timing. It depends
  on regular captures (decision C3).
- Depth charts are timestamped only from 2025.
- "Out" follows F9's frozen category, which also counts a practice status of Out.
- A chart has no maximum age: in live serving an old snapshot would still override.
- A player on injured reserve who is still listed first on a chart, and no longer on the weekly report, would be expected to start (not checked).
- The depth-chart table is accepted or rejected as a whole by a data check that compares charts with actual starters, 2026 included. It has no
  effect on single games.

## To decide before registering

1. **The margin head gets no home-advantage offset** (the memo specifies one only for the classifier), yet the proposed primary metric (E2)
   is margin CRPS. Either accept that, or specify the margin offset now, before any shadow result exists.
2. The primary metric (E2) and the Look-2 rule, which are then fixed with the model's hash.

## Not built yet (needed only if registered, before 2027 week 1)

- A distinct identity: QB+'s feature specification and its hash equal C1's, so registration must also hash the override and the offset.
- A depth-chart reader for an arbitrary `as_of`: `depth_asof("final")` can return a snapshot taken after a live issue time.
- Shadow serving: `fit-live` and the shadow extracts know only B0 and F1. The intercept correction can be added into the artifact's existing
  intercept, so the artifact format does not change.
