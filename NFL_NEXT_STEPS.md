# NFL prediction system: handoff and next steps

Written 2026-12-30 for an AI advisor (ChatGPT) that has not seen the work. Repository: https://github.com/Temp0o/nfl-prediction-, branch `claude/serene-gauss-rviang` (`main` is the old version and has been left alone).

**The short version.** The system picks about 66% of NFL winners in honest backtests. The betting favorite picks about 67%. On the development seasons the newest model (QB2) gives better *probabilities* than the frozen baseline (B0), partly because it was chosen on those seasons; it does not pick measurably more winners: on the same 1,866 games the original project's Elo model had 66.4%, B0 65.9% and the new model 66.1%, all within luck of each other. No unseen sample has been scored. Of 38 new ideas tried in this session, one was kept, and even that one is not statistically proven.

---

## A. Project overview

**What it does.** Before each NFL week it gives every game a home-win probability, a projected margin, the reasons, and the context (quarterback, form, injuries). It saves them in a file before kickoff, shows them on a web page, and later marks them right or wrong.

**The current algorithm, QB2.** A regularized logistic regression (C = 0.05, standardized inputs, median fill plus missing-value flags) on nine inputs known before kickoff. A ridge regression on the same inputs gives the margin.

| input | meaning |
|---|---|
| `elo_diff` | Elo rating difference (wins, margin-damped) |
| `score_margin_edge` | difference in a ridge rating of point margins (half-life 180 days, four seasons back) |
| `qb_exp_value_diff` | value of the *expected* quarterback (shrunk, decayed efficiency per dropback), averaged over who might start |
| `qb_change_diff` | **new:** expected quarterback's value minus the value of the quarterbacks who started the games behind the team's rating |
| `rest_diff`, `neutral_site`, `is_playoff`, `div_game`, `indoor_prior` | schedule facts |

The live version adds two things that could not be tested on 2009-2015: the expected starter comes from the time-stamped depth chart (2025 on), and the intercept is refitted with recent seasons counting more (falling home advantage). "N1" below is the same model without those two.

**Names used in this repository.** B0 = frozen baseline (first and last rows of the table: Elo and schedule facts). F1 = B0 + margin rating (shadow only). C1 = F1 + expected-quarterback value. N1 = C1 + quarterback change. QB2 = live N1.

**Architecture and data flow.**

1. `nflpred/data/`: downloads free nflverse files (schedules, play-by-play, snaps, injuries, depth charts), builds tables, and stamps every fact with the time it became known. Betting lines go to a separate table.
2. `nflpred/features/`: point-in-time builder (`pit.py`). A game's inputs use only facts known 90 minutes before its kickoff. Ratings in `ratings.py`, quarterbacks in `qb.py`, `qb_chart.py`, `qb_change.py`.
3. `nflpred/models/`: `game_model.py` (B0 and the ladder), `qb2.py` (the current model as plain numbers, saved in `experiments/qb2/qb2_2026.json`).
4. `nflpred/evaluation/`: walk-forward engine, bootstrap, window guards (`phase3_splits.py`), market reader (benchmark only).
5. `nflpred/ui/`: `forward.py` saves the week's forecasts to `experiments/forward/`, `page.py` + `template.html` build `site/index.html`.
6. `nflpred/serving/`: an append-only, hash-chained ledger for official predictions. Official issuance is switched **off** by the owner; it holds B0 and F1 provisional entries only.

**Run it:** `scripts/weekly.sh`, then open `site/index.html`. Guide: `docs/OPERATOR_GUIDE.md`. `src/` is the original project, frozen.

---

## B. What was accomplished in this session

- **Saved forecasts before kickoff** for week 17 of 2026 (`experiments/forward/`), and scored the 46 picks recorded earlier for weeks 14-16.
- **Research:** the recent misses (`docs/research/RECENT_GAMES_2026-12-30.md`), competing models and data sources (`docs/research/COMPETITORS_2026-12-30.md`).
- **Experiments:** two rounds registered before running, 32 + 5 variants (`docs/research/PREREG_ROUND4_...`, `PREREG_ROUND5_...`, results in `RESULTS_ROUND4_5_2026-12-30.md`).
- **One more registered experiment, not adopted:** a corrected starter chance (`docs/research/PREREG_STARTER_CHANCE_2026-12-30.md`).
- **Two independent reviews** (method; page), by agents that wrote none of the code. The method review refitted the seven test seasons and 2024-2025, matched the model figures, and found no leakage in what it tested. It did not check the 2009-2015 market figures, the margin error or whether the source's time stamps are true. Its criticisms are fixed or listed in E. The fixes themselves were not reviewed again.
- **New feature:** `qb_change_diff` (`nflpred/features/qb_change.py`). **New model:** QB2 (`nflpred/models/qb2.py`), stored as plain numbers with a content hash, never refitted in-season.
- **Web page** (new; there was none; prepared for GitHub Pages at https://temp0o.github.io/nfl-prediction-/ once the owner switches Pages on): weekly games with probability bars, projected margin, reasons, quarterback what-ifs, last five games and injuries; track record with comparison, seasons, calibration and error scores; team ratings; how it works. Works on phones and in dark mode, needs no server and loads nothing from other sites.
- **Weekly pipeline:** `scripts/weekly.sh` (refresh, build, validate, save forecasts, save lines apart, rebuild page). Commands: `python -m nflpred ui fit|capture|build|serve`.
- **Files changed:** new files above; small edits to `nflpred/cli.py`, `README.md` and the docs. **New dependencies: none.** New data source: none (only free nflverse data is used). One bundled open-license font.

---

## C. Actual performance results

Three kinds of evidence. Do not mix them.

### C1. Real predictions, saved before the games

| model | when | games | result |
|---|---|---|---|
| B0 | saved 2026-12-10 for weeks 14-16 | 46 (1 tie not counted) | 28 right = 60.9% (95% CI 45.4-74.9), log loss 0.6147, Brier 0.2143; the betting favorite had 33 right |
| QB2 | saved 2026-12-30 for week 17 | 16 | not played yet |

31 of the 46 were saved one or more weeks early. The sample is far too small to judge anything.

### C2. Walk-forward backtest on 2009-2015 (1,866 games; development data)

Each season is predicted by a model trained only on earlier seasons (from 1999), with inputs as known 90 minutes before kickoff. **These seasons were used to choose the model (160 recorded variants over the project), so the figures lean in its favor.**

| model | accuracy (exact 95% CI) | log loss | Brier | calibration slope |
|---|---|---|---|---|
| Always home | 57.0% | 0.6835 | | |
| Original project's Elo model (its flags used the actual starter) | 66.4% | 0.6211 | | |
| B0 (frozen baseline) | 65.9% (63.7-68.0) | 0.6213 | 0.2164 | 1.06 |
| **N1 (= QB2 without the parts that need 2025+ data)** | **66.1% (63.9-68.3)** | **0.6153** | **0.2138** | **1.09** |
| Betting favorite | 66.7% (64.5-68.8) | 0.6074 (1,852 games) | 0.2101 | |

- N1 minus B0: log loss -0.0060 (95% CI -0.0095 to -0.0025); accuracy +0.3 points (-0.7 to +1.3). The interval is not corrected for having chosen N1's parts on these seasons, so the true gain is probably smaller.
- The newest step alone (N1 minus C1): -0.0020 (-0.0037 to -0.0001) before correction. After correcting for 32 tries, p is about 0.30: **not proven**. The method reviewer puts the likely true gain of this step at about 0.001.
- N1 by season, 2009 to 2015: 68.2, 63.3, 67.4, 62.4, 67.7, 68.8, 65.2. B0: 70.0, 61.4, 64.4, 63.2, 66.5, 68.8, 66.7. Market: 68.9, 65.9, 66.3, 64.7, 70.7, 67.3, 62.9.
- By confidence (N1 claimed, then actual): 52%/53% (344 games), 57%/61% (342), 63%/61% (313), 68%/71% (290), 75%/73% (421), 84%/88% (156).
- Projected margin: off by 10.8 points on average.

### C3. One retrospective report on 2024-2025 (569 games; contaminated)

Run once after the model was fixed. The original project had already looked at these seasons, so it is a description, not proof.

| model | accuracy (95% CI) | 2024 | 2025 | log loss | Brier |
|---|---|---|---|---|---|
| Always home | 54.1% | | | | |
| B0 | 65.6% (61.5-69.5) | 66.7% | 64.4% | 0.6286 | 0.2196 |
| **QB2** | **67.0% (62.9-70.8)** | 69.8% | 64.1% | **0.6230** | **0.2167** |
| Betting favorite (567) | 68.4% (64.4-72.2) | 70.8% | 66.1% | 0.5978 | 0.2058 |

The 2025 half ran without usable injury reports (the source has no dates for them), so the model did not know when a listed starter was out.

QB2 minus B0: log loss -0.0056 (-0.0169 to +0.0054), accuracy +1.4 points (-0.8 to +3.5). QB2 minus market: log loss +0.0253 (+0.0119 to +0.0389), so the market's probabilities are clearly better.

### C4. Not scored

**2016-2023 has never been scored with B0's, N1's or QB2's win probabilities.** It is the project's remaining final test. It is not perfectly clean: the original project's models were tuned on 2016-2019 and scored on all of 2016-2023, and in an earlier phase the margin rating's point error and the starter model's calibration were checked on 2016-2021. 2022-2023 is to stay closed after that.

**Statement on 65%:** the point estimates are above 65%, but the lower ends of the intervals are not, and no clean unseen sample exists yet. 65% is not demonstrated.

---

## D. What was discovered

- **Most predictive:** team strength from results (Elo) and from margins; home field; then the quarterback. Everything else is small.
- **What seemed to help:** margin rating, expected-quarterback value and quarterback change, together -0.006 log loss (before allowing for selection).
- **What did not help** (all tested): form over 3, 5 and 8 games; home/road splits; record against strong and weak teams; head-to-head; coaching changes; travel and time zones; late-season weighting; third-down, red-zone and pressure rates; special teams; EPA ratings on top of points; a Bayesian state-space rating; turnover-luck and backup-game corrections; non-quarterback injuries; training only on recent seasons; averaging models. Form over 10 games looked slightly useful (-0.0015, 4 of 7 seasons) but failed the rule.
- **Complex learners lost:** gradient boosting and random forests had *worse* log loss than logistic regression (by 0.004 to 0.008). About 250 games a season is too little data for them.
- **Ceilings:** knowing the real starter in advance improves log loss by only another 0.0018 and accuracy not at all. Knowing the real weather adds nothing for winners.
- **Weaknesses of the original project:** it used the actual starting quarterback (not known beforehand) and, in its best version, the betting spread as an input.
- **Competitors:** no public model without betting lines was found that beats the closing line. Self-reported walk-forward results of similar models are 64% to 65%, with the line at 66% to 67%. nfelo's 66.8% leans on the line. Many repositories use the actual starter without saying so. Most of these figures come from search summaries.
- **Recent games:** in 8 of the 18 misses of weeks 14-16 the picked team was without its main quarterback, and 12 of the 18 also beat the betting favorite. This anecdote suggested the new feature, so weeks 14-16 can never count as evidence for it.
- **Depth charts:** over 1,050 team-games in 2025-2026 they named the real starter 92-94% of the time, against 87-88% for "same as last week". When the two disagreed, the chart was right in 90 of 127 cases, but **the model assumes 90%**. Replacing that with the 2025 record was better on 2026 on average, but its lower bound was just below zero on 47 cases, so it was not adopted under the registered rule.

---

## E. Current state

- **Working and tested:** data pipeline, B0, QB2, weekly saving of forecasts, page, ledger and audit (provisional entries only). About 1,100 automated tests; `python -m nflpred baseline verify` reproduces the original project's 28 results exactly.
- **Partly done:** the official ledger is built but switched off by the owner. QB2 is not in the ledger; its record is the files in `experiments/forward/` plus the push time on GitHub.
- **Not done:** projected scores for each team (a totals model exists but has not passed its test, so the page shows only the margin); automatic unattended runs (deliberately not enabled).
- **Known problems:**
  1. The 90% chance given to a depth-chart starter who did not start last week is too high (see D). In week 17 this affects NE, NO, PIT and MIA; the page flags them and shows both cases. When chart and last game agree, the model is a little too unsure instead (89% against 95-97%).
  2. If a weekly refresh is skipped, the data check fails until the data folder is rebuilt (`docs/OPERATOR_GUIDE.md`; owner decision F1). The development machine's main data folder is in that state, so two data tests fail there and pass on a clean download.
  3. Injury reports have no usable time stamps for 2025 and about 99% of 2026. Missing means unknown, so the live model rarely knows that a listed starter is out, although the 2009-2015 test had that information. **Live inputs are therefore weaker than tested ones.**
  4. The data tables are not in git. Each saved forecast now holds its own inputs, so it can be rebuilt from git with the saved model; refitting the model needs a fresh download, whose source files may have been corrected since.
  5. Team ratings do not know about trades, injuries other than the quarterback, or resting starters in weeks 17-18.
- **Rules set by the owner that any next step must respect:** B0 stays frozen; no actual starters as inputs; no betting data in the independent model; protected seasons are opened only with permission; no paid services.

---

## F. Best opportunities for improvement

Ranked by likely effect on accuracy, then by confidence, difficulty and data. Effects are the author's estimates unless a number is cited. For scale: on 2009-2015 the market leads B0 by 0.014 log loss and 0.8 points of accuracy; on 2024-2025 it leads QB2 by 0.025 and 1.4 points.

| # | improvement | effect on accuracy | confidence that it will help | difficulty | data available? |
|---|---|---|---|---|---|
| 1 | **A second, clearly separate model that blends in the betting line.** The only step with strong evidence of a gain: the line leads by 0.008 (2009-2015) and 0.025 (2024-2025) log loss | +0.5 to +1.5 points, never above the line by much | **High:** the line beat every version in every window tested | easy | yes, free. **Needs the owner's permission** and must be labeled as not independent |
| 2 | **Correct the starter chance** when chart and last game disagree (90% down to about 65-70%), and raise it when they agree. First attempt: right direction, not proven on 47 cases | small overall; several points of probability in about one team-game in ten | **Medium-high** for the starter forecast (right direction in 2025 and 2026, not yet proven); **low** for more winners | easy (code exists: `experiments/qb2/qb_chance.py`) | yes, 2025 on; needs more weeks |
| 3 | **Better quarterback availability:** weekly roster status (injured reserve, released), practice reports saved several times a week, inactives list 90 minutes before kickoff | at most about 0.002 log loss (the "real starter known" ceiling) | **Medium:** 8 of 18 recent misses involved a quarterback absence, but even a perfect starter list gained little in the tests | medium | live yes; history without time stamps |
| 4 | **Resting starters and motivation** in weeks 17-18, from standings (seed locked, eliminated) | small overall, large in a few games | **Medium-low:** plausible and well known, untested here; bookmakers move lines a lot for it | medium | yes, computable for every season; not tested yet |
| 5 | **Player-level value beyond the quarterback:** snap-weighted absences with position values, offensive line and pass rush together. A simple version gave -0.0011 and failed | up to 0.002 | **Low:** the simple version failed its test; the published value of single players other than quarterbacks is small | hard | snaps from 2012, injuries 2010-2024 |
| 6 | **Garbage-time-weighted, opponent-adjusted efficiency** instead of raw EPA (weights fixed from outside, not tuned here) | 0 to 0.002 | **Low-medium:** raw EPA added nothing over points; a cleaner version might add a little | medium | play-by-play from 1999 |
| 7 | **Form over the last 10 games** (`form10`): the runner-up of round 4 | 0 to 0.001 on top of the new model | **Low:** better in only 4 of 7 seasons, and nothing on top of N1 | done; needs a fresh sample to judge | yes |
| 8 | **Early-season priors:** roster and coach continuity, new starter's history, last season's luck | weeks 1-4 only | **Low-medium:** early ratings rest on last season, but the size of the problem was not measured here and the season carry-over already covers part of it | medium | mostly |
| 9 | **Rookie and new quarterbacks:** a starting value by draft position instead of one value for all | small, about 5% of games | **Low-medium:** the current single starting value is clearly crude, but few games are affected | easy | yes |
| 10 | **Home advantage that changes over time,** estimated directly instead of refitting the intercept | near 0 on old seasons; protects against drift (home teams won 52% in 2026) | **High** that it protects against drift; **low** that it adds winners | easy | yes |
| 11 | **Totals model and projected scores:** finish the test of the existing model | none on winners | **None** for winners: it is an extra output | medium | yes; needs 2016-2021 opened |
| 12 | **Same-period comparison with other systems** (PredictionTracker 2009-2015 archive) | none directly; shows how much is left to gain | **None** directly: a yardstick only | easy | web access to thepredictiontracker.com needed |

Low value on current evidence: weather (for winners), travel, coaching, head-to-head, neural networks, larger tree models.

---

## G. Recommended next actions

**1. Save forecasts every week, twice, and find a dated source of quarterback news.** *Why:* forward games are the only truly clean evidence, and each skipped week is lost for good; and the live model currently runs almost without injury information. *Evidence:* injury status was unknown for 100% of 2025 and 99% of 2026 team-games; the chart was wrong in 37 of 127 disagreements. *Test next:* save the injury report with the time it was fetched on every run (the pipeline already does this when it is run); after the season, learn the starter chance from 2025 and 2026 together, write the rule first, and score the *starter* forecast (not game results) on the first weeks of 2027. Run any new version beside QB2, not in place of it.

**2. Open 2016-2021 once for N1 against B0 and the market.** *Why:* it is the only existing sample that can say whether the 0.006 gain is real. *Evidence:* with about 1,600 games the interval would be about ±0.004, so a true gain of 0.006 would very probably show and one of 0.002 would not (author's calculation from the 2009-2015 spread). It cannot prove a gain of 0.3 points in winners. *Before running:* write down the comparison, the pass mark and what happens on failure; get the owner's yes; keep 2022-2023 closed.

**3. Decide whether a market-assisted model is wanted.** *Why:* if the goal is the highest share of right picks, this is the largest gain available; if the goal is an independent model, it is out of bounds. *Evidence:* the market beats every version in every window tested. *Test next:* a fixed blend of two logits on 2009-2015 with weights chosen season-forward, using lines from the same moment as the forecast (the saved lines in `experiments/forward/`), since closing lines flatter the result.

**Before changing the model in use:** write the rule first; count the variant in the log; require better log loss in most seasons and on data not used to choose it; keep the old model running beside the new one for a season; never rewrite saved forecasts.

---

## H. Instructions for ChatGPT

“ChatGPT: You are now acting as an independent NFL prediction system research advisor. Review this entire handoff document carefully. Evaluate the algorithm’s current state, its actual performance, its methodology, and the remaining opportunities for improvement.

Do not simply agree with the development decisions made by the previous AI.

Independently assess whether the model is genuinely good, whether its reported accuracy is trustworthy, and whether there are important improvements that have been overlooked.

Your objective is to help determine the highest-value next steps for making this NFL prediction system as accurate and reliable as possible.

Prioritize improvements based on evidence, expected predictive value, and implementation feasibility.

Ask me questions only when important information is genuinely missing.

Give me a clear, prioritized development plan that I can take back to Claude Opus to continue improving the project.”
