# NFL prediction system: handoff and next steps

Updated 2026-12-31. Written so that a person or an AI advisor who has not seen the work can continue it. Repository: https://github.com/Temp0o/nfl-prediction-, branch `claude/serene-gauss-rviang` (`main` is the old version and has been left alone). Site: https://temp0o.github.io/nfl-prediction-/. Full report: `docs/FINAL_REPORT_2026-12-31.md`.

**The short version.** The football-only model picks about **63 to 65 of 100 winners**. On the 2,181 games of 2016-2023, which tested it and never tuned it, it picked 64.6%; the older baseline 62.4%; the betting favorite 66.1%. 65% is about where it stands, **not something it has shown it beats**. Twenty-five more ideas were tested on 2026-12-31 (better quarterback ratings, injuries weighted by playing time, boosted trees, a neural net, averages, blends with the betting line). None helped by more than luck, so none was adopted. A later round of three (a model that learns from the betting line) gave slightly better percentages and no more winners (`docs/research/ROUND7_2026-12-31.md`). Everything runs without a person on GitHub.

---

## A. What the owner has to do

**1. Done on 2026-12-31:** `claude/serene-gauss-rviang` is the default branch, so GitHub starts the timed runs by itself (it asks every half hour, because GitHub starts them hours late; `scripts/run_due.py` skips the ones with nothing to do), and the free key for fresh betting lines is stored as the secret `ODDS_API_KEY`. `main` was not changed.

**2. Once a year, after the Super Bowl:** fit next season's model (`python -m nflpred ui fit --season 2027`), check it, commit it. The routine never trains by itself. Until this is done there are no forecasts for the new season, and the page says so.

---

## B. How it works

Before each game it saves a home-win probability, a projected margin, the reasons and the context (quarterback, form, injuries). Each game gets an early, a midweek and a final version; the last one before kickoff counts. Results are filled in and scored by themselves.

| track | name | what it uses | version |
|---|---|---|---|
| A, football only | QB2 | nine facts, never betting odds | `qb2-80f92bb7045b`, frozen for 2026 |
| A, older model | B0 | Elo rating and schedule facts | `mdl-af84bea4ab0af6973ade`, frozen for good |
| B, market-informed | betting line | the middle price of at least three bookmakers, read by the routine (`nflpred/market/odds.py`, since 2026-12-31); one listed line when that is missing | `market-2`, else `market-1` |
| C, combined | Both combined | nine tenths betting line, one tenth football model; nothing fitted | `combined-2` on a `market-2` line, else `combined-1` |

**The site lets the visitor choose** between the three (A, B or C). On the same 2,947 games of 2011-2021 they picked 65.5%, 66.1% and 66.2% of the winners: C is level with B, not shown to be better, and was not scored on 2022-2023. C was added on 2026-12-31 at the owner's request. Picks are grouped by how sure they are: 70% or more was right 80 times in 100 for C, 60 to 70% 63 times, below that 54 times.

**Shown for information, not used by any of the three:** the National Weather Service forecast for kickoff (`nflpred/live/weather.py`), injuries other than the quarterback's, season figures with ranks, leading players, past meetings and every score since 1999 (`nflpred/ui/facts.py`).

**QB2** is a regularized logistic regression on: Elo difference; margin-rating difference; value of the expected quarterback; how far that differs from the quarterbacks who earned the team's rating; rest; neutral field; playoffs; division game; dome. A ridge regression on the same facts gives the margin. Two live additions: the starter comes from the dated depth chart, and the home edge leans on recent seasons. "N1" is QB2 without both, "N1h" without the first; those are what past seasons can test.

**Flow:** `nflpred/data` (free nflverse files, tables, the time each fact became known) → `nflpred/features` (only facts known 90 minutes before kickoff) → `nflpred/models` → `nflpred/ui/forward.py` (saves to `experiments/forward/`), `nflpred/market/live.py` (saves to `experiments/forward_market/`) and `nflpred/combined/live.py` (saves to `experiments/forward_combined/`) → `nflpred/ui/page.py` (`site/index.html`). `nflpred/live/run.py` runs all of it; `.github/workflows/live.yml` runs that on GitHub. `src/` is the original project, frozen. `nflpred/serving/` is an official ledger, switched off by the owner.

**Run it yourself**

```bash
git clone -b claude/serene-gauss-rviang https://github.com/Temp0o/nfl-prediction-.git && cd nfl-prediction-
pip install -r requirements-lock.txt -r requirements-live.txt && pip install -e . --no-deps      # Python 3.13; do not add pyarrow
python -m nflpred live run          # everything: download (about 770 MB the first time), check, forecast, page
python -m nflpred live status       # what the last run did
python -m nflpred ui serve          # http://127.0.0.1:8000
```

**Start it on GitHub by hand:** Actions, "live", Run workflow. Or change `experiments/live/run_request.txt` on the branch and push.

---

## C. Results

Keep the kinds of evidence apart.

| seasons | games | football only | B0 | original Elo (a) | betting favorite | kind of evidence |
|---|---|---|---|---|---|---|
| **2022-2023** | 567 | **63.5%** (59.4-67.5) | 61.6% | 62.6% | 66.8% | frozen, scored once |
| 2016-2021 | 1,615 | 64.5% (62.1-66.8) | 62.8% | 64.5% | 65.7% | registered test, once |
| 2009-2015 | 1,866 | 66.1% (63.9-68.3) | 65.9% | 66.4% | 66.7% | used to choose the model |
| 2024-2025 | 569 | 67.0% (62.9-70.8) | 65.6% | | 68.4% | looked at before; description |
| 2026, weeks 14-16 | 46 | | 60.9% (28 right) | | 71.7% (33) | saved before kickoff; far too few |

Quality of the percentages (log loss, lower is better): football only 0.6449 / 0.6252 / 0.6153 / 0.6230 in the first four rows; betting line 0.6160 / 0.6097 / 0.6074 / 0.5978.

(a) It knew the actual starting quarterbacks, which a real forecast cannot.

- **Against B0,** 2016-2023 pooled: +2.2 points of winners (+1.0 to +3.3) and better percentages. In 2022-2023 alone the gain in the percentages was close to zero.
- **Against the original Elo model:** +0.6 points (-0.7 to +2.0), so ahead but not shown.
- **Against the betting line:** behind by 1.5 points (0.0 to 3.0), and clearly behind in the percentages.
- **Calibration:** good on 2016-2023 together (picks at 70 to 80% were right 74% of the time); too sure of itself in 2022-2023.

Reports: `docs/research/RESULTS_N1_2016_2021_2026-12-31.md`, `ROUND6_2026-12-31.md`, `FINAL_TEST_2022_2023_2026-12-31.md`, `RESULTS_ROUND4_5_2026-12-30.md`. Which seasons may still be used for what: `SEASON_POLICY_2026-12-31.md`.

---

## D. What was learned

- **The method is not the bottleneck.** Logistic, Bayesian, boosted trees, a neural net and averages end within about 0.002 log loss of each other.
- **What carries the forecast:** results (Elo), margins, home field, then the quarterback. Everything else is small.
- **A better quarterback rating** predicted offences better (8.6% against 7.8% explained) and winners not at all: the team ratings already hold it.
- **Other injuries** did not help, even weighted by playing time.
- **Ceilings:** knowing the real starter beforehand would gain about 0.002 log loss; knowing the real weather nothing for winners.
- **No public football-only model was found that beats the closing line.** Self-reported figures are mostly 64 to 65%.
- **Weak spot:** games after a large quarterback change (59.5% of 163 games in 2022-2023).

Tested and not used, 188 variants in total: form over 3 to 10 games, home and road splits, strong and weak opponents, head-to-head, coaching changes, travel, late-season weighting, third downs, red zone, pressure, special teams, success rate, close-game efficiency, expected points on top of margins, state-space ratings, turnover luck, injuries (two ways), recent seasons only, recalibration, averages, stacking, boosted trees, neural nets, market blends, weights learned from the closing spread, a correction of the line by that model. Looked at on 1999-2008 only: corrections of the line by situation. Learned from 7,095 older games (1966-1998, `docs/research/PREREG_ROUND8_older.md`): a better-tuned score rating picked 1,420 of 2,177 winners of 1990-1998, the present ratings 1,422.

---

## E. Known limits

1. **All past seasons are used up.** Any further tuning on them would only fit noise. New evidence comes only from games not yet played.
2. **2025 and most of 2026 have no dated injury reports.** Since 2026-12-30 the routine records when it first sees each row, so this heals from now on.
3. **The depth-chart starter gets a fixed 90% chance.** When chart and last game disagree, the chart was right in 90 of 127 cases. The page then shows both quarterbacks.
4. **The betting lines** come from one unnamed bookmaker through nflverse and are often a day old. How much weaker an early-week line is has not been measured; every forecast now keeps its line and its time, so the record will show it.
5. **ESPN and NFL.com forbid automated reading of their sites,** so the page uses nflverse and a republished, dated ESPN list instead. Reports reach nflverse about once a day; the inactive list 90 minutes before kickoff does not arrive in time.
6. **GitHub often starts timed jobs 5 to 30 minutes late.** Runs are placed one to five hours before every kickoff time in use.
7. **Projected points per team** are not shown: the totals model has not passed its test.

---

## F. Improvements, ranked

| # | what | expected gain | evidence | difficulty | risk |
|---|---|---|---|---|---|
| 1 | **Let the forward record run,** and compare football only, B0 and the line on games saved before kickoff | none by itself; the only clean proof left | certain: about 270 games a season | none | none |
| 2 | **Learn the starter chance** from 2025-2027 depth charts instead of the fixed 90% | small overall, several points in about one team-game in ten | right direction on 47 cases, not proven | easy (`experiments/qb2/qb_chance.py`) | low: score starters, not games |
| 3 | **A source for the inactive list** and late quarterback news before kickoff | up to about 0.002 log loss | the ceiling was measured | medium; no free permitted source found | licensing |
| 4 | **Resting starters in weeks 17-18** from standings | small overall, large in a few games | only tried inside the wide model of round 7, never on its own | medium | few games, easy to overfit |
| 5 | **Averaging six models** (best of round 6) | 0.0007 log loss, no winners | not separable from luck on 3,481 games | easy | more to maintain |
| 6 | **Rookie quarterbacks** by draft position | about 5% of games | the present single starting value is crude | easy | low |
| 7 | **Totals and team points** | none for winners | an extra output | medium | low |

Not worth more time on current evidence: weather, travel, coaching, head-to-head, larger tree or neural models, any more variants on 2009-2023.

**If the only goal is the most right picks,** use the betting line: the site shows it beside every pick. No blend beat it.

---

## G. Rules for whoever continues

- B0, QB2 and saved forecasts are never changed. A new model gets a new name and runs beside the old one for a season.
- No betting data in the football-only model. No actual starters as inputs. A missing report means unknown, not healthy.
- 2022-2023 are used up: never score or choose anything on them again. 2024-2025 prove nothing.
- Write the rule before the test, count every variant (`experiments/phase3/variants_log.jsonl`), report failures.
- Only the GitHub routine writes to `experiments/live/injuries/`. To start a run, push a change to `experiments/live/run_request.txt`; do not run it elsewhere and commit the result.
- Official ledger issuance stays off unless the owner decides otherwise (`docs/OWNER_DECISIONS.md`, C1).

---

## H. Prompt for the next session

> Read `NFL_NEXT_STEPS.md` and `docs/FINAL_REPORT_2026-12-31.md` on branch `claude/serene-gauss-rviang`. First check that the live routine is healthy: the last runs of the "live" workflow, `site/status.json`, and that every finished game since week 17 has a forecast saved before its kickoff. Then report the forward record of the football-only model, B0, the betting line and the combined option with intervals, and say plainly that it is too small to judge if it is. Do not tune anything on 2009-2025. If the season is over, fit and commit the next season's model with `python -m nflpred ui fit`. Then propose the single most valuable next step from section F, write its rule down, and wait for my yes before scoring anything.

---

## I. Instructions for ChatGPT

“ChatGPT: You are now acting as an independent NFL prediction system research advisor. Review this entire handoff document carefully. Evaluate the algorithm’s current state, its actual performance, its methodology, and the remaining opportunities for improvement.

Do not simply agree with the development decisions made by the previous AI.

Independently assess whether the model is genuinely good, whether its reported accuracy is trustworthy, and whether there are important improvements that have been overlooked.

Your objective is to help determine the highest-value next steps for making this NFL prediction system as accurate and reliable as possible.

Prioritize improvements based on evidence, expected predictive value, and implementation feasibility.

Ask me questions only when important information is genuinely missing.

Give me a clear, prioritized development plan that I can take back to Claude Opus to continue improving the project.”
