# Correcting the starter chance when the depth chart and the last game disagree (registered 2026-12-30, before running)

> **Result (added after the run): NOT adopted.** On the 47 team-games of 2026 the corrected chances (62% chart, 33% last starter, 5% other, against 90/5/5) had a better
> mean log score by 0.232, but the one-sided 95% lower bound was -0.032, so the rule below was not met. The chart was right 32 times, the last starter 12, somebody else 3.
> QB2 stays as it is and the page keeps its warning. Files: `experiments/qb2/starter_chance.py`, `.json`, `qb_chance.py`. Everything below was written before the run.

**Problem.** QB2 takes the expected quarterback from the depth chart but keeps the chance that was estimated for "the same quarterback as last game", about 90%.
When the chart names somebody else, that chance is too high (`experiments/qb2/chart_check.json`).

**No game result is read anywhere here.** The only facts used are the chart before kickoff and who then started.

**Rule.** It applies to a team-game where all of these hold; everything else stays as in QB2:

1. there is a depth chart from before the cutoff, and the quarterback it gives (after QB2's Out/Doubtful step) is not the last game's starter;
2. it is not the team's first game of the season;
3. the last starter is not listed Out or Doubtful.

There, the chances of "chart quarterback", "last starter" and "somebody else" are the shares seen in such team-games in **completed earlier seasons**, with one
added to each of the three counts. For 2026 that is 2025 only. The charts start in 2025, so 2025 itself keeps QB2's chance.

**Check.** On 2026 to date: the mean log score of the starter forecast over those team-games, new minus QB2, with a bootstrap over teams (10,000 draws, seed 20261230).

**Adoption.** Adopt if the new forecast is better and the one-sided 95% bound agrees. Otherwise keep QB2 and record the failure. One version is tried, no variants.

**What was already known.** The 2025 and 2026 counts together (127 disagreements: chart right 90, last starter 31, neither 6; without season openers 104, 68 and 31) were
seen before this was written. The check is therefore a confirmation of a known direction, not a blind test. It says the starter chance is better; it does **not** say
that more games are picked correctly, and it will not be tested on game results here.

**If adopted.** The result is called **QB3**: QB2's saved coefficients unchanged, with the corrected chance in the two quarterback inputs. QB2 stays frozen and is
saved beside it in every forecast file. The page shows QB3 from its first saved week. The backtest numbers do not change, because no depth charts exist for 2009-2015 or 2024
and 2025 keeps QB2's chance.
