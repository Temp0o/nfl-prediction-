# Round 8, older games: rules written before the tests (2026-12-31)

> **Not run on 2009-2021 (lead's decision, 2026-12-31).** On the fresh seasons 1990-1998 the improved rating picked 1,420 of 2,177 winners, the project's own ratings 1,422, the betting line 1,462.5. The chance of passing on 2009-2021 was put at about 10%. The comparison is not registered, so the guard refuses it. The live football model stays as it is.

Runner: `experiments/phase3/round8/older.py`. Football-only. Old games: Spreadspoke "NFL scores and betting data" (CC BY-NC-SA 4.0, non-commercial, credit required); its rows are not stored in this project.

## Stage 1: the method, fixed before 1990-1998 was opened

**The rating.** A state-space (Kalman) model of the score margin: every team has a strength with an uncertainty, the league has one home field, all of them move over time. Scores are used from the next morning on.

| setting | value | in words |
|---|---|---|
| movement per week | 0.002 | in units of one game's variance (13.5 points squared) |
| movement between seasons | 0.05 | on top of the carry-over |
| carry-over between seasons | 0.72 | the rest goes back to average |
| home field | starts at 2.7 points, drifts 0.00015 a season | |
| new team | 6.75 points below average | |
| margin | bent at 27 points (27 counts as 20.6), a win adds 2 | |

Every number is the middle of the best region on 1970-1989, not its lowest point.

**The fresh test.** 1990-1998, one run. Rating against the project's Elo + ridge margin rating (with neutral site and playoffs), each turned into a probability by the same logistic regression on earlier seasons since 1967, and both against the betting line (normal curve, 13.86 points). Log loss and winners, whole weeks (Tuesday to Monday, by date) resampled 4,000 times. Whatever comes out is reported.

## Stage 2: rules fixed before any figure on 1999-2008 was computed

1. The candidate for the primary is (a): N1h with `score_margin_edge` replaced by the new rating's edge, started in 1999 like the present one, everything else in N1h untouched, quarterback facts included. Others tried: new rating in place of both score ratings; new rating as an extra column.
2. (b) old and modern games weighted together, (c) a start in 1966, (d) settings learned from the spreads of 1979-1998 (market-informed by training) are each tried once and described.
3. Seasons 2003-2008, walk-forward, 1,601 games, as in round 7. Second look: every season 2001-2008 forecast from all the other training seasons, which is closer to the number of games available in 2009-2021.
4. **Go or no-go:** the run on 2009-2021 is advised only if the primary is better than N1h by at least 0.003 on 2003-2008, better in at least 4 of 6 seasons, **and** has at least a 30% chance of passing when its effect is cut in half (round 7's primary shrank from -0.0043 to -0.0016).
5. If run: the primary is adopted if the one-sided 95% upper bound of its log loss difference to N1h is below 0 **and** it is better in at least 9 of 13 seasons. Secondaries need the same with an upper bound corrected for their number.

*Everything above was written before the fresh test and before any figure on 1999-2008. Everything below was added afterwards.*

---

# What came out

**Advice: do not spend the run on 2009-2021.** The rule in point 4 is not met: the primary gained 0.0003 where 0.003 was asked, and its chance of passing is about 10% where 30% was asked.

## The old data

7,095 games, no duplicates, scores complete, every favourite is one of the two teams. The three 1987 weeks with replacement players are not in the file, so nothing had to be weighted down. Pauses count as at most two weeks. Week numbers of 1990 are wrong in places; weeks were built from dates. Franchises are followed through their moves; the old Browns continue as the Ravens, the Browns of 1999 are a new team. Ties update the ratings and are not scored.

## Stage 1

| seasons | games | new rating | Elo + ridge | betting line | new minus Elo + ridge, log loss (95%) | better seasons |
|---|---|---|---|---|---|---|
| 1970-1989, settings chosen here | 4,146 | 66.11%, 0.6144 | 65.97%, 0.6159 | | -0.0016 (-0.0033, +0.0002) | 13 of 20 |
| of these 1979-1989 | 2,405 | 63.41%, 0.6329 | 63.41%, 0.6330 | 63.83%, 0.6308 | -0.0001 (-0.0020, +0.0019) | 6 of 11 |
| **1990-1998, fresh, one run** | 2,177 | 65.23%, 0.6187 | 65.32%, 0.6194 | 67.18%, 0.6103 | **-0.0007 (-0.0030, +0.0014)** | 4 of 9 |

- **The gain was not confirmed.** In the fresh test the new rating picked 0.09 points *fewer* winners (-0.88, +0.70). It is 0.0084 (0.0029 to 0.0137) and 1.95 points of winners behind the line.
- Helped on 1970-1989: bending large margins, a small bonus for the win itself, starting new teams low. Each was worth less than 0.001 and lies within chance.
- Uncertainty of the strengths as an extra fact gained about 0.0007 on the rating before margins were bent, also within chance. It was not tried again after bending and was left out. This is a loose end, not a finding.
- Did not help there: rest days, playoffs, uncertainty multiplied with the rating, a slow and a fast rating together, stacking or averaging with Elo and the ridge rating.
- Tried: 1,561 settings of the rating (1,540 of them random draws), 7 extra facts, 7 combinations. Another 319 random settings were drawn for variant (d) below.

## Stage 2: 1999-2008, quarterback facts always included

Log loss minus N1h (N1h: 63.34%, 0.6315 on 2003-2008). Nine variants, each looked at in two ways.

| variant | 2003-2008, walk-forward, 1,601 games | winners, points | better | 2001-2008, trained on the other seasons, 2,126 games |
|---|---|---|---|---|
| **a: new rating for the ridge rating (primary)** | -0.0003 (-0.0014, +0.0008) | +0.19 (-0.53, +0.94) | 4 of 6 | -0.0004 (-0.0013, +0.0005) |
| a: new rating for both score ratings | +0.0006 (-0.0008, +0.0021) | +0.56 | 2 of 6 | +0.0000 |
| a: new rating as an extra column | -0.0001 (-0.0004, +0.0003) | +0.19 | 3 of 6 | -0.0001 |
| a: new rating for Elo | +0.0010 (-0.0005, +0.0027) | +0.62 | 2 of 6 | +0.0005 |
| average of N1h and "both replaced" | +0.0002 (-0.0005, +0.0009) | +0.12 | 2 of 6 | -0.0001 |
| b: old games (1967-1998, weight one quarter) and modern games together | -0.0005 (-0.0022, +0.0012) | +0.69 | 5 of 6 | -0.0011 (-0.0033, +0.0009) |
| c: primary, started in 1966 | -0.0004 (-0.0018, +0.0009) | +0.37 | 3 of 6 | -0.0005 |
| c: both replaced, started in 1966 | +0.0006 (-0.0008, +0.0020) | +0.37 | 2 of 6 | -0.0003 |
| d: settings learned from the spreads of 1979-1998, **market-informed by training** | -0.0010 (-0.0024, +0.0003) | +0.50 | 4 of 6 | -0.0009 (-0.0018, +0.0001) |

- No walk-forward interval excludes zero, in log loss or in winners. The best of nine looks good partly because it is the best of nine.
- **For it:** in the second look (d) picked 0.66 points more winners (+0.05, +1.28) and was better in 7 of 8 seasons; the primary picked 0.52 points more (0.00, +1.04) and was better in 5 of 8. This does not change the advice: that look also trains on later seasons, these are two of 18 looks, the log loss intervals still include zero, and (d) is not football-only.
- `--training` prints the primary and (d) on 2003-2008. The other seven variants and the whole last column came from a one-off script that is not kept in the project.
- Why there is so little to gain: the new rating agrees with the present ones almost completely (correlation 0.98 with the ridge rating, 0.97 with Elo). Without quarterback facts it equals Elo + ridge (+0.0001).
- (c) cannot matter later: a start in 1966 instead of 1999 changes a forecast by at most 0.25 points in 2003 and 0.1 from 2005 on.
- (b) helps where modern games are few; by 2009-2021 there are 2,600 to 6,000 of them. It is not in the runner because the real run would need the licensed rows.

## If the run is made anyway

Two variants: `older` (primary, football-only) and `older_spread_taught` (secondary, market-informed by training). Rule as in point 5. The real run takes about 10 seconds. Before it: commit the runner and this file, add `R8_older_games_2009_2021` to `[family] comparisons` in `config/phase3.toml` (version 6) and to the list in `tests/test_phase3_config.py`. Without that the guard refuses.

**Expectation:** log loss -0.0002, winners +0.1 points (about 3 games in 3,481), both within chance. Chance that the primary passes: 18% if the effect seen on 2003-2008 is fully real, **10%** at half, 4% if there is none. The secondary was not simulated.

## Limits

- The ridge rating's settings were tuned on 2009-2015, so N1h has a home advantage in 7 of the 13 test seasons.
- 1990-1998 is used up as a fresh test. The fresh test measured scores alone; the old games hold no quarterback facts, so nothing here says what older *quarterback* data would do.
- The old file has no kickoff times (a score counts as known the next morning), and its spreads come from one source.
- `--rehearse` built its inputs from real games through 2021 and compared forecasts with shuffled results only. The real path itself has not been run.
