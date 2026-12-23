# QB+ challenger: DRAFT pre-registration (not registered)

Status: **draft**. Nothing is registered, served or scored. Registering it, or not, is the owner's decision (`docs/OWNER_DECISIONS.md`, E4).

## What it is (every setting fixed in `STATS_MEMO_ROUND3_2026-12-16.md`, without looking at any result)

1. Base: C1 as frozen in R1 (B0 + F1 + F9, `logreg_factory`, C = 0.05, B0's imputer).
2. Expected starter inside F9's existing step: "QB1 on the last timestamped depth-chart snapshot before the cutoff, unless that player is
   listed Out or Doubtful at the cutoff, in which case QB2." No new column. Without a snapshot, F9's own rule stands.
   One detail the memo does not cover, fixed here: a quarterback ruled out this way is not offered as the replacement candidate.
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
| Picks that differ from B0 | 13 of 224 (4 of them due to the override) |

So the override stays. At sigma 0.089 the memo's table gives a chance of roughly 0.6 (log loss) or 0.7 (margin CRPS) of detecting a real
effect of the planned size at Look-2. **This is not a measured gain.** The memo's expected gain is 0.1 to 0.25 accuracy points, and who won
the games where the picks differ has not been looked up and must not be used.

## Known limits

- How often the expected starter starts is estimated mostly from seasons without depth charts, so it understates the chart's reliability.
  Adding 2025's chart rows moves that shared estimate by up to 0.035, which is why every 2026 quarterback value moves a little.
- The Out/Doubtful clause has not run on real data: it moved 0 team-games, because 2025-2026 injury reports have no usable timing. It depends
  on regular captures (decision C3).
- Depth charts are timestamped only from 2025.

## To decide before registering

1. **The margin head gets no home-advantage offset** (the memo specifies one only for the classifier), yet the proposed primary metric (E2)
   is margin CRPS. Either accept that, or specify the margin offset now, before any shadow result exists.
2. The primary metric (E2) and the Look-2 rule, which are then fixed with the model's hash.

## Not built yet (needed only if registered, before 2027 week 1)

- A depth-chart reader for an arbitrary `as_of`: `depth_asof("final")` can return a snapshot taken after a live issue time.
- Shadow serving: `fit-live` and the shadow extracts know only B0 and F1. The intercept correction can be added into the artifact's existing
  intercept, so the artifact format does not change.
