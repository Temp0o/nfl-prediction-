# Round 7, corrections to the betting line: rules written before the run (2026-12-31)

> **Not run on 2009-2021 (lead's decision, 2026-12-31, before any figure there was seen).** The screen on 1999-2008 picked no more winners than the line (-0.12 points), and repeating the choice inside 2006-2008 was worse than the line (+0.0013). It is therefore not declared in `config/phase3.toml`, and the guard refuses to run it. The practice run read the lines of 2009-2021 directly, with invented results. Figures for and against: `ROUND7_2026-12-31.md`.

Market-informed (it sees the closing line), registered as `R7_residual_2011_2021`. Runner: `experiments/phase3/round7/residual.py`. While this was written no forecast was compared with a result of 2009-2021: the runner blanks each game's own result from 2009 on, and it was only rehearsed with invented ones. Earlier results, 2009-2020 included, enter only as pregame history for later games (Elo, ratings, last season's margin). All seasons here have been used before, so whatever comes out is development evidence.

**Question.** Are there situations, known before kickoff, in which the closing line is systematically off, so that a small correction gives better probabilities or more winners?

**Expected answer: no gain in winners.** The reasons are in the next two sections. This run is a check, not a hope.

## What 1999-2008 showed (2,644 games, spread as the line)

Fourteen situations, their definitions and the expected direction were written down before any was compared with a result (file saved 2026-12-31 04:40 UTC, sha256 `03c7ccbc4d08bf47d1606cf2149dd01780da06512f90f185691c0ef1ac4a9f42`; not in git, so this rests on our word). Each was added on its own to a fitted home constant and a fitted slope of the line. A situation "holds" if |z| is at least 2 (weeks as clusters), the direction is the expected one, both halves of the period agree, and a shrunk correction fitted on earlier seasons lowered the log loss. These thresholds were also fixed beforehand.

| situation | expected | z | log loss, walk-forward | holds |
|---|---|---|---|---|
| last season's margin, weeks 1-4 (line leans on it too much) | - | -2.46 | -0.0002 | yes |
| travel, visitors minus home team | + | +2.40 | -0.0005 | yes |
| home advantage in division games | - | -1.82 | -0.0002 | no |
| home advantage from week 14 | + | +1.48 | +0.0002 | no |
| drift of home advantage over the years | - | -0.94 | 0.0000 | no |
| football model against the line, spread of 3 or less (2002-2008) | + | **-0.78** | +0.0001 | no |
| bye | + | +0.70 | +0.0001 | no |
| total (a point is worth less in high-scoring games) | - | -0.46 | 0.0000 | no |
| division games less predictable | - | -0.30 | 0.0000 | no |
| home underdog | + | -0.24 | 0.0000 | no |
| days of rest | + | -0.20 | +0.0002 | no |
| favourite-longshot | + | -0.14 | 0.0000 | no |
| quarterback change | either | -0.04 | +0.0001 | no |
| home advantage | either | -0.04 | +0.0004 | no |

**What chance alone gives** (the whole screen repeated 1,000 times on results drawn from the line itself): a largest |z| of 2.01 in the middle and 3.00 at the 95% mark. At least 2.46 came up in 21% of the runs, and a sum of squared z as large as ours in 17%. Two or more situations holding came up in 5%. So the screen is unremarkable on two measures and borderline on the third. Repeating the choice inside the period (2006-2008, choosing on the seasons before) made the forecast worse: +0.0013.

The travel effect is also suspiciously large: taken at face value, 660 extra miles would be worth almost a whole point that the bookmakers overlooked.

## Why winners can hardly move

If a correction were **exactly right in every game**, it would be worth this much (real lines of 2011-2021, no results):

| typical size of the correction | winners | log loss | picks changed of 2,947 |
|---|---|---|---|
| 0.5 points of spread | +0.03 points | -0.0004 | 42 |
| 1.0 | +0.11 | -0.0015 | 90 |
| 1.7 | +0.33 | -0.0042 | 161 |
| 2.6 | +0.78 | -0.0093 | 252 |
| 3.5 | +1.41 | -0.0164 | 342 |

A pick only changes when the line is near even, and there both teams win about half the time. One more point of winners needs a known error of about 3 points of spread in the typical game. Nothing in the screen comes near that. With its 1999-2008 coefficients the primary below would change about 28 of the 2,947 picks, and 10 of those are games in which the line is exactly even.

## Variants (2)

Both are the line's logit plus a correction. The correction is a logistic regression with the line as a fixed offset, refitted for each season on all earlier seasons since 1999, with a normal prior of 0.03 logit per standard deviation (about a quarter of a point of spread; set before the screen). Without a correction the line comes out exactly.

1. **`two_corrections` (primary):** travel and last season's margin in weeks 1-4, the two that held.
2. **`all_corrections` (secondary):** all fourteen, no choosing. It is there because choosing proved unreliable. It contains the football model (N1h) in close games. **On 1999-2008 it gave nothing** (0.0000 on the spread, +0.0007 on `market`).

Reference: `market`, exactly as in `round6_market.py` (moneylines without the margin; the spread through 13.86 points where one is missing). The runner checks it against the saved column.

**Left out, with the reason:**
- *Spread and total with a fitted scale, averaged with the moneyline.* It correlates 0.9999 with round 6's `lines_average` (which was +0.0007 worse) and changes no pick against it. The moneyline also already leans the expected way with the total.
- *Football model only when the line is close to even.* The sign was wrong on 2002-2008, so a weight that may not be negative would be zero.

## Rules

1. Measure: log loss paired with `market` on the same games, 2011-2021, whole weeks resampled (4,000 times). Winners picked, Brier score and calibration are shown beside it.
2. The primary is adopted if its one-sided 95% upper bound is below 0 **and** it is better in at least 8 of 11 seasons.
3. The secondary is adopted if its upper bound (two-sided 95%, as for a family) is below 0 **and** it is better in at least 8 of 11 seasons.
4. Otherwise the market track stays the plain line. A lower average that misses the rule is "not shown".
5. Whatever happens to the log loss, "picks more winners" may be said only if the interval for winners lies above 0.
6. The report lists the changed picks: how many, how many right before and after, and separately the games in which the line is exactly even (17 of 2,947). `market` counts those as a pick for the visitors, so any nudge toward the home team changes them.
7. One run. Every result is published.

## What the run can and cannot show

From 300 invented histories each:

| truth | adopted | average log loss | average change in winners |
|---|---|---|---|
| the line is right | 1% | +0.0002 | -0.01 points |
| half the 1999-2008 effect | 18% | -0.0004 | +0.04 |
| the full effect, as found | 69% | -0.0012 | +0.08 |

The effect found is flattered by the choice, so half of it or less is the realistic case. Even at full size the winners would move by about two to four games in eleven seasons, against a chance spread of about six.

## Limits

- The screen used the spread; the forecast corrects the moneyline from 2006 on. Checked without results on 2009-2021: beside the spread, the moneyline does not move with travel (-0.001 logit per standard deviation, t -0.8). It moves slightly **toward** last season's better team in weeks 1-4 (+0.005, t +3.5), the opposite of our correction. So neither is priced in, and on the second the bookmaker disagrees with us.
- Decided after seeing the screen: measuring travel from its average at home, so that it says nothing about home advantage itself. The screen had a home constant beside it, so this keeps the meaning; it also improved 2003-2008 (-0.0006 against -0.0003 with `market`). That figure uses the same seasons as the choice. On those 1,601 games six picks changed: two were right after, four before.
- Also looked at on 1999-2008: each of the two alone, and a prior twice as wide. Neither led to a change.
- `qb_change` was found on 2009-2015, so `all_corrections` is not blind to those seasons.
- 2020 was played almost without spectators and with unusual travel. It is not left out.
- The lines are the last listed ones. A correction of a Tuesday line is a different question.
- The shared report labels the first period "2009-2015"; here it holds 2011-2015.

## Before the real run (for the lead)

- Add `R7_residual_2011_2021` to the family list in `config/phase3.toml`, raise its version, and commit that together with this file and the runner.
- Run from a named branch with a committed window log. The guard refuses otherwise.

## Count

2 variants, added to the 185 on record. The 14 situations were looked at on training seasons only.
