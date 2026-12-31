# Round 7, the taught model: rules written before the run (2026-12-31)

Written before any figure below was computed on 2009-2021. Runner: `experiments/phase3/round7/taught.py`. Comparison id: `R7_taught_2009_2021`. One run.

**Label: market-informed by training.** At prediction time the model reads football facts only. The closing spreads of earlier seasons decided how much each fact counts. It is not a football-only model and may not be called one.

## The idea

A game result lies about 13.5 points around any forecast; the closing spread is a far quieter teacher. So the same number of games can support many more facts without fitting noise. The 185 earlier variants learned from results.

## The model (fixed)

1. **Facts:** 91 columns, home minus away where that makes sense, all known 90 minutes before kickoff: Elo; margin, points, passing, rushing and other efficiency ratings at several memory lengths; this season's and last season's record; recent form; quarterback value (both versions), change, experience and certainty; rest, byes, travel, home splits, coach; standings late in the season (already locked in, or out of the playoffs); how strengths count early in the season and in the playoffs.
2. **Injuries** by position group (from 2010) and playing time lost (from 2014) are in as well. They do not exist in 1999-2008, so they could **not** be screened; they enter with the same penalty. A missing report means "no difference known".
3. **Learner:** ridge regression of the closing spread, penalty 300, on seasons 2000 up to the one before the forecast. Home field corrected towards recent seasons (half-life 4 seasons, as in N1h).
4. **Probability:** logit = scale x forecast spread. One scale, fitted on results of earlier seasons, using forecasts made before those seasons.

Not in the facts: betting lines, the actual starter, observed weather, roof, referee.

## Variants (3)

| id | what | judged against |
|---|---|---|
| **taught_average (primary)** | mean of the logits of `taught` and N1h, half each | N1h |
| taught | the taught model alone | N1h |
| second_opinion | the betting line plus w x (taught minus line). w between 0 and 1, fitted on earlier seasons from 2006, pulled towards 0 (prior sd 0.2) | `market`, as defined in round 6 |

Why the average is primary: it differs half as much from N1h, so chance moves it half as much, and two forecasts with partly separate errors average well.

## Rules

1. Walk-forward, 2009-2021, 13 seasons, 3,481 games without ties: lines, results and facts of earlier seasons only.
2. Measure: log loss, paired on the same games, whole weeks resampled 4,000 times (seed 20261231). Accuracy, Brier score and calibration are shown and decide nothing.
3. The primary is adopted if its one-sided 95% upper bound is below 0 **and** it is better in at least 9 of 13 seasons.
4. A secondary is adopted if its upper bound, corrected for both secondaries at once, is below 0 **and** it is better in at least 9 of 13 seasons. A season in which nothing changed is not a better one.
5. If both `taught_average` and `taught` pass, `taught_average` is taken.
6. A better average that misses the rule is reported as "not shown". Nothing is changed and rerun.
7. **What adoption means:** the model may be offered as a third, separately labelled forecast. It does not replace the football-only live model, and it does not replace the betting line, unless `second_opinion` passes.
8. Also printed, decides nothing: the factor that results give to "taught minus line" beside the line, with an interval. Around 0 means that the taught model knows nothing the line does not.

## What 1999-2008 showed (settings were chosen here)

Settings were chosen by the error against the **spread** on 2002-2008, not by results: six sets of facts, six penalties, two first seasons, three recency weightings, eight LightGBM versions. Error in points, same seasons, each at its best penalty unless stated:

| learner | nine facts of N1h | wide facts |
|---|---|---|
| learned from results | 2.80 | 2.68 at its best penalty (3,000); 3.41 at penalty 300 |
| **learned from the spread** | 2.71 | **2.43** |

Boosting alone was worse (2.55 against 2.47 for the ridge on the same facts); on top of the ridge it gained 0.01. The standings facts were added after seeing that weeks 16-17 had the largest errors, and took the ridge from 2.47 to 2.43.

Results on 2003-2008, 1,601 games (`--training` prints all but the fourth row), log loss minus N1h:

| forecast | winners | log loss | difference (95%) | better seasons |
|---|---|---|---|---|
| N1h | 63.3% | 0.6315 | reference | |
| **taught_average** | 64.3% | 0.6272 | -0.0043 (-0.0072, -0.0017) | 6 of 6 |
| taught | 64.7% | 0.6257 | -0.0059 (-0.0115, -0.0008) | 6 of 6 |
| nine facts, taught by the spread | 63.4% | 0.6312 | -0.0004 (-0.0039, +0.0032) | 3 of 6 |
| betting line | 67.2% | 0.6142 | -0.0173 (-0.0268, -0.0083) | 5 of 6 |

- **Most of the gain comes from the extra facts with heavy shrinkage, not from the teacher.** The same wide facts learned from *results* with a penalty of 3,000 gave -0.0044 (-0.0097 to +0.0010) and 64.8% winners. The teacher's own share is about 0.0015 and is not shown. Teaching the nine old facts by the spread changed almost nothing.
- That results-taught version would be football-only. It is not in this round: it is close to `wide_logit`, which failed on 2009-2015 in round 4.
- Leaving out one season at a time, so that both models learn from about 2,000 games, gives the same: -0.0042 (average) and -0.0059 (taught), better in 8 of 8 seasons.
- **Beside the line there is no sign that the taught model adds anything:** `second_opinion` +0.0002 (-0.0005, +0.0011) against the line, resting on 2007 and 2008 alone, because its weight is 0 before by construction. Factor of "taught minus line" on all six seasons: 0.07 (-0.26, +0.41), a wide interval.
- These figures are flattering: facts and penalty were settled on these seasons, and the primary was named after seeing them. Fixed blends of 10% and 25% taught with the line were looked at too (+0.0001 and +0.0007).

## What to expect

- N1h learns from far more games in 2009-2021 and has injury reports there; a wide model learned from results did *worse* on 2009-2015 (round 4). The training figures are flattered by selection. My estimate for the primary: **about -0.002 log loss, plausibly anywhere from 0 to -0.003; at -0.002, a fifth of the distance to the betting line, and perhaps half a point of accuracy, too small to see in 3,481 games.**
- The forecasts of a model taught on 1999-2008 only differ from N1h's on 2009-2021 by 0.109 (weighted logits), and pick another winner in 9% of games. That was computed without results. It gives a standard error of about 0.0009 for the primary and 0.0018 for `taught`.
- Chance that the primary passes: about 4% if there is no gain, 40% for a gain of 0.0015, 60% for 0.002, 80% for 0.0025. `taught` alone would need about 0.004 and will probably miss.
- Averaging two different, equally good forecasts lowers log loss by itself, here by about 0.0015. **A pass therefore does not show that the taught model alone beats N1h.**
- `second_opinion`: expected 0. The taught model imitates the line, so it can hardly correct it. It is in the round because the question matters to the owner.

## Limits

- All of 2009-2021 has been used before (185 variants). This is development evidence.
- The lines are the last listed ones, near kickoff, from an unnamed bookmaker.
- Lines of 1999-2008 are read directly from the table, cut at 2008, because the guarded reader issues no permission for seasons that are never scored under a rule. Lines of 2009-2021 come only from the guarded reader, after the window use is logged.
- N1h's rating settings were chosen on 2009-2015; the wide facts reuse them.

## Checks done before the run

- Rehearsed with results of 2009-2021 shuffled within season and lines of 2009-2021 invented; the end of the real path was run with a stand-in for the guard. In the rehearsal `second_opinion` shows ADOPT: shuffled results make the invented line worthless, so moving away from it helps. It means nothing.
- N1h for 2009 reproduces its saved forecasts to 5e-9; 48 older columns match round 4 to 1e-14. The real run repeats the N1h check for 2009 and 2021 and stops if it fails.
- Leak check: with every score, statistic, coach and quarterback from 2012-12-23 on corrupted, none of the 91 facts moved in the 3,687 games with an earlier cutoff, 16 of them corrupted games themselves. Not exercised: playing time lost (it starts in 2014) and the injury reports, which were not corrupted; they rest on the filter "known before the cutoff" alone.

## Before it can run

`R7_taught_2009_2021` must be added to `[family] comparisons` in `config/phase3.toml` and committed, on a named branch, with the window log fully committed. Count: 3 variants, added to the 185 before round 7.
