# Final report, 2026-12-31

What was asked: the most accurate and reliable NFL prediction system reasonably achievable, honest about its accuracy, always on current data, on a usable website, running by itself. This report has the twenty requested points. Next steps and commands: `NFL_NEXT_STEPS.md`.

**In four lines**
- The football-only model picks about **63 to 65 of 100 winners**. The betting line picks one or two more. 65% is about where the model stands, not something it has shown it beats.
- On eight seasons that tested it and never tuned it, it beats the project's older baseline beyond luck (+2.2 points; pooled after both tests). The registered test on 2016-2021 confirmed the gain; 2022-2023 alone was too small to show it.
- Twenty-five new ideas were tested. None helped beyond luck, so none was adopted, and there is no combined model. *(Added later that day at the owner's request: a combined option, `combined-1`, shown as level with the betting line, not better. See `docs/OWNER_DECISIONS.md`.)*
- The routine refreshes, forecasts, scores and publishes without a person. **It starts on a timer only after the owner makes this branch the default one.**

## 1. What was investigated

The existing code and every earlier figure; data coverage for each season from 1999; dozens of data sources (statistics, injuries, rosters, betting lines, weather); how public systems work (FPI, 538, nfelo, TeamRankings, SportsLine, ELWAY, papers, community projects); six kinds of learning method; market blends; the automation. Four research tasks (injuries and rosters, statistics, odds and weather, competing models) and three reviews (leakage and validation, automation, website) went to separate Sonnet agents that had not written the code. The request named more reviewers: the leakage and validation audit also covered the learning methods and the test figures; statistics, players and competitors got research reports, not a second review; the source data themselves had no separate review this time.

Reports, in `docs/research/`: `COVERAGE`, `SOURCE_INVENTORY_STATS`, `INJURY_ROSTER_SOURCES`, `ODDS_WEATHER_SOURCES`, `MODEL_RESEARCH` (it answers the eight questions about other systems), each dated 2026-12-31, and `COMPETITORS_2026-12-30`.

## 2. What was changed

- **Seasons:** a written policy (`SEASON_POLICY_2026-12-31.md`), then 2016-2021 and 2022-2023 were tested, each once.
- **Tracks:** a separate market-informed forecast with its own code, files and version.
- **Routine:** one command does everything; GitHub runs it; every run leaves a status and a log.
- **Saved forecasts:** early, midweek and final versions, with the inputs, sources, their times, warnings and what changed. Never overwritten.
- **Website:** both forecasts side by side, how a pick moved, five injury states, a scoreboard, the new test results, age of the data.
- **Not changed:** the original project, its Elo model, frozen B0, QB2, the ledgers, all earlier forecasts, `main`.

## 3. Data sources added

| source | used for | status |
|---|---|---|
| nflverse weekly rosters | active, injured reserve, released | shown, and used for the injury states; not a model input |
| ESPN's injury list, republished with dates by sportsdataverse (CC BY 4.0) | second opinion on injuries and quarterbacks | shown, not a model input |
| nflverse betting lines (already downloaded, now with fetch time and file hash) | track B | in use |

Looked at and left out: NOAA forecasts (even the real weather did not help pick winners), tracking and charting data (start in 2016 to 2022, some published only after the season), The Odds API and other keyed services (cost or limits), direct ESPN and NFL.com pages (their terms forbid automated reading).

## 4. Data coverage by season

Full table: `docs/research/COVERAGE_2026-12-31.md`.

| data | seasons |
|---|---|
| schedules, scores, spreads | 1999-2026, all games |
| play-by-play | 1999-2026, 3 games missing |
| moneylines | 2006-2026; 253 of 267 games in 2009, nearly all since 2010 |
| injury reports | 2009-2026; dated 2010-2024, undated 2025 and most of 2026, dated by our own first sight since 2026-12-30 |
| snap counts | 2013-2026 (2012 upstream) |
| depth charts | 2001-2026; dated since 2025 |

**Why testing had stopped at 2015:** by choice. Later seasons were kept closed for an honest test. They were always in the data.

## 5. Freshness now

As of the run finished 2026-12-31 02:46 UTC: results through Monday night of week 16; play-by-play, injuries, depth charts and rosters published 2026-12-30; ESPN's list of 2026-12-30; lines read at 02:43 UTC. The site shows these ages, worked out in the reader's browser, and warns when a run failed, when nothing was updated for 20 hours, or when a source is older than it should be.

## 6. Models developed

- **QB2** (track A, live): unchanged this round. Its recipe is what the tests below call N1 and N1h.
- **market-1** (track B): moneylines without the bookmaker's cut, spread as a fallback.
- **25 trial models:** better quarterback value, success rate, close-game efficiency, snap-weighted injuries, recent seasons only, XGBoost, LightGBM and CatBoost (on top and alone), a neural net, Bayesian logistic, two recalibrations, average, stack; and eight ways to use the line.

## 7. Models rejected, and why

All 25. The rule, written first: better percentages than the live model with an upper bound below zero after allowing for the number of tries, and better in 9 of 13 seasons. The best was an average of six models: -0.0007 log loss (-0.0015 to +0.0001), no more winners. Boosted trees alone were worse. One recalibration (isotonic) was clearly worse. Table: `docs/research/ROUND6_2026-12-31.md`. Over the whole project about 185 variants were tried.

## 8. Best football-only performance

QB2's recipe. 2022-2023, frozen and scored once: **63.5%** of 567 games (59.4-67.5), log loss 0.6449. 2016-2021, registered: 64.5% of 1,615 (65.0% with the live home adjustment), 0.6252. 2016-2023 together: **64.6%** (62.6-66.6). 2009-2015, which chose the model: 66.1%.

## 9. Best market-informed performance

The plain line. 2022-2023: **66.8%** (62.8-70.7), log loss 0.6160. 2016-2021: 65.7%, 0.6097. These are the last listed lines; an early-week line is weaker by an amount not measured.

## 10. Best ensemble performance

None is offered. The best blend (10% football) improved the line's log loss by 0.0003 (-0.0010 to +0.0003) and its winners from 66.1% to 66.2%. Choosing the blend season by season came out slightly worse than the line.

## 11. Against the original Elo model, B0 and QB2

2016-2023, the same 2,181 games:

| | winners | log loss |
|---|---|---|
| betting line | 66.1% | 0.6114 |
| **football only (N1h)** | **64.6%** | **0.6305** |
| original Elo (knew the actual starters) | 64.0% | 0.6342 |
| B0 | 62.4% | 0.6382 |

Football only minus B0: **+2.2 points (+1.0 to +3.3)**, log loss -0.0078 (-0.0124 to -0.0032). Minus original Elo: +0.6 (-0.7 to +2.0). Minus the line: -1.5 (-3.0 to 0.0), log loss +0.019 (worse). QB2 itself differs from N1h only by the depth-chart starter, which exists since 2025: 67.0% on 2024-2025, a description, not a test.

## 12. How reliable these numbers are

- Accuracy over 567 games is known to about 4 points either way, over 2,181 games to about 2.
- 2016-2023 are not untouched. The original project had scored its own models there, and one part of this model, the margin rating, had been checked against Elo on 2016-2021 in an earlier phase (tuned on 2009-2015, kept after that check). So 2016-2021 lean slightly toward the model. Nothing was tuned on either period, and 2022-2023 decided nothing.
- The gain over B0 was clear in 2016-2021 and close to zero in the percentages of 2022-2023.
- 2026 so far: 28 of 46 saved picks right, by the older model. Far too few.
- The run logs' "no uncommitted changes" mark does not cover the test scripts themselves. Git shows the final-test script identical before and after its run, and round 6's scripts changed only in the order they open the seasons, before anything was scored.
- No past season is left for a clean test. Only forecasts saved before kickoff can now prove anything.

## 13. How the tests were done

Each season is forecast by a model trained on earlier seasons only, from 1999 on. Inputs are what was known 90 minutes before kickoff. Rules and candidates were committed before each run; a guard lets each comparison run once and logs it in public (`experiments/phase3/window_use.jsonl`). Differences are paired by game, intervals resample whole weeks, and bounds allow for the number of tries. An independent agent corrupted the data from one date in 2022 on: no earlier input moved. It scrambled results from 2012 on: no earlier forecast moved (checked for that one season). It also recomputed the figures from the saved forecasts. It took the sources' own time stamps as given.

## 14. Limits

See section E of `NFL_NEXT_STEPS.md`. The main ones: injury news reaches the free sources about once a day, so late scratches are missed; the starter chance is a fixed 90%; weak after large quarterback changes; the listed lines of 2020 and early 2021 may include prices from after kickoff, which would flatter the line in those weeks; expected points come from the publisher's own model, fitted on later seasons too.

## 15. Website

https://temp0o.github.io/nfl-prediction-/, one page that works on phones and computers, in light and dark, and can be added to a home screen. Games, reasons, both forecasts, how the pick moved, quarterbacks and what-ifs, injuries, last five games; track record by period and season, calibration, scoreboard with the last 50, 100 and 200 (each appears once there are that many); team ratings; method. It loads nothing from other sites.

## 16. Automation

`.github/workflows/live.yml`, about three and a half minutes a run. In the season three timed runs on a quiet day and up to nine on a Sunday, placed so that every kickoff time in use has one between one and five hours before it. Each run: restore the injury record, download with retries, build, validate, forecast, save only if something changed, betting line apart, score finished games, rebuild and test the page, commit, publish. On failure the page keeps the last good picks and says so; GitHub marks the run red and mails the owner by its own default.

**Observed:** four runs started by a push: the first failed in the table build and reported it, the other three succeeded. One of them saved new football forecasts, two saved the betting lines, and the last found no change in the picks and said so. **Not observed:** a timed run, because the default branch is still `main`.

## 17. Tests

Run in the main folder on 2026-12-31. The product code is that of `efeff98`; only the page template changed after it, and the page tests were run again.

**All 77 test files: 1,153 passed, 1 failed (known, explained below).**

| check | result |
|---|---|
| 75 files, everything except the page | 1,126 passed, 1 failed |
| page, as text and in a real browser, on the published copy | 27 passed |
| page, routine and betting-line tests again on freshly downloaded data | 58 passed |
| frozen baseline (`baseline verify`) | 28 of 28 original configurations reproduced exactly |
| ledger audit (`predict audit`) | 0 errors, 0 warnings; both ledger files unchanged |
| frozen files compared in git | original project, frozen models, reference results and ledgers unchanged; saved forecasts only added, none edited |

The suite ran in several groups because one run takes too long; a first attempt at `baseline verify` hit a time limit while other tests ran, and the result above is from the complete second run.

**One known failure.** `test_final_cutoff_features_equal_v0_for_every_game` fails in the main folder: its tables were built on 2026-12-23 and stamp the week 14 results with that day, later than the week 15 games. It passes on freshly downloaded data. The live routine builds fresh tables each time and is not affected.

**Not run or not checked:** a real iPhone, Safari and Firefox; a screen reader; an installed home-screen copy; a full season change (only simulated in tests). The fixes made after the automation review (two of its findings were critical) and after the website review were tested, but not reviewed again.

## 18. Commits and branch

Branch `claude/serene-gauss-rviang`, pushed without force. `main` untouched (`4388a70`). Main commits: `f7cb848` season policy, `3401c41` 2016-2021 result, `bf47b95` and `d18adce` routine, `6bb8bae` and `50300ab` round 6, `90f97bd` registration of the final test, `9ed2220` its result, `efeff98` website and fixes after review, `09f79df` first automatic save of both tracks, `0b01244` website fixes after its review and updated documents, `8a57be6` the routine's save with the rebuilt page.

## 19. Deployment

The site is built by GitHub Pages from this branch. Checked on 2026-12-31 at 03:13 UTC, for the routine's commit `8a57be6`: the build succeeded; the public address opens at desktop and phone size with all 16 games, no script errors and no requests to other sites; the page, its status file, manifest and icons are byte for byte the committed ones. The routine is installed and works when started by a push. **No timed run has been observed:** GitHub starts timers only from the default branch, which is still `main`.

## Commands

On your own computer (Python 3.13):

```bash
git clone -b claude/serene-gauss-rviang https://github.com/Temp0o/nfl-prediction-.git && cd nfl-prediction-
pip install -r requirements-lock.txt -r requirements-live.txt && pip install -e . --no-deps   # do not add pyarrow
python -m nflpred live run        # refresh, check, forecast, rebuild the page
python -m nflpred live status     # how the last run went
python -m nflpred ui serve        # http://127.0.0.1:8000
```

Start it on GitHub by hand: Actions, "live", Run workflow (needs the default branch switched first). Before that, push any change to the request file:

```bash
echo "run please, $(date -u +%FT%TZ)" >> experiments/live/run_request.txt
git commit -am "Start a live run" && git push origin claude/serene-gauss-rviang
```

## 20. Recommended next improvements

Ranked by expected value, evidence, difficulty and risk in section F of `NFL_NEXT_STEPS.md`. First three: let the forward record run; learn the starter chance from dated depth charts; find a permitted source for the inactive list. **None of these is done.**
