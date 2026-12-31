# NFL Game Prediction

> **Status (2026-12-31).** Weekly picks with win probabilities and reasons: **https://temp0o.github.io/nfl-prediction-/**
> Two separate forecasts: **QB2** (football facts only) and the **betting line**. The frozen baseline is **B0**. To pick up the work, read [NFL_NEXT_STEPS.md](NFL_NEXT_STEPS.md);
> the full report is [docs/FINAL_REPORT_2026-12-31.md](docs/FINAL_REPORT_2026-12-31.md). The original pipeline in `src/` is kept unchanged (the "Legacy v0 pipeline" section below).

## Get this week's picks

Open the page above. GitHub refreshes it (workflow "live") once this branch is the default one; see section A of [NFL_NEXT_STEPS.md](NFL_NEXT_STEPS.md). On your own computer:

```bash
git checkout claude/serene-gauss-rviang      # until this work is merged into main
pip install -r requirements-lock.txt -r requirements-live.txt && pip install -e . --no-deps   # verified on Python 3.13; do not add pyarrow
python -m nflpred live run  # refresh the data (about 770 MB the first time), check it, save the picks before kickoff, rebuild the page
python -m nflpred ui serve  # then open http://127.0.0.1:8000
```

`scripts/picks.sh` still prints the frozen baseline's picks in the terminal and saves nothing.

## How accurate it is

| test | games | football only | B0 (baseline) | betting favorite |
|---|---|---|---|---|
| **2022-2023**, frozen, scored once | 567 | **63.5%** (59.4-67.5) | 61.6% | 66.8% |
| 2016-2021, registered test, once | 1,615 | 64.5% (62.1-66.8) | 62.8% | 65.7% |
| 2009-2015, also used to choose the model | 1,866 | 66.1% (63.9-68.3) | 65.9% | 66.7% |
| 2024-2025, looked at before; description only | 569 | 67.0% (62.9-70.8) | 65.6% | 68.4% |

- **Expect 63 to 65 right picks in 100.** 65% is about where the model stands, not something it has shown it beats.
- On 2016-2023, seasons that tested the model and never tuned it, it is better than B0 beyond luck (+2.2 points, +1.0 to +3.3). The betting line is better than both.
- Details: [docs/PERFORMANCE_COMPARISON.md](docs/PERFORMANCE_COMPARISON.md), [docs/research/FINAL_TEST_2022_2023_2026-12-31.md](docs/research/FINAL_TEST_2022_2023_2026-12-31.md).

Decisions waiting for the owner: [docs/OWNER_DECISIONS.md](docs/OWNER_DECISIONS.md). Working record: [docs/PROGRESS_LOG.md](docs/PROGRESS_LOG.md).

## Repository map

```
nflpred/            new package: data (snapshots, as-of), models, evaluation, tracking, cli
  data/             content-addressed snapshots, point-in-time helpers, legacy adapter;
                    Phase 1: sources, download, tables/, build, validate, pregame accessors (see docs/DATA_SOURCES.md)
  models/           ModelSpec (+ market-use flag), baseline_v0 (frozen original model), game_model (B0 and the Phase 2 ladder), joint (margin/total)
  features/         point-in-time feature builder: availability rules, Elo, team ratings, QB expected starter, team points (T1), provenance
  evaluation/       walk-forward engine, metrics, bootstrap, window authorisers (phase2/phase3), placebos, distribution scores,
                    market benchmark reader (isolated), straight_up (the 65% report)
  predictions/      model artifacts, prediction engine, input guard, scenarios
  serving/          prospective ledger (append-only, hash-chained), issuance eligibility, audit, data horizon
  live/             one unattended run: refresh, check, forecast, page, status (GitHub runs it: .github/workflows/live.yml)
  market/           the market-informed forecast (betting line only), kept apart from the football models
  ui/               the web page: saved weekly forecasts (forward.py), the yearly model file (model_store.py), the page (page.py, template.html)
config/default.toml season splits, evaluation + promotion rules, as-of cutoffs
config/data.toml    Phase 1 data-layer settings (download, result availability, validation limits)
config/phase2.toml, phase3.toml, serving.toml   Phase 2 windows and features; Phase 3 pre-declared rules and gates; serving roles (official issuance off)
tests/              pytest suite; tests/golden/ = frozen original v0 results
site/               the built web page (one self-contained file)
experiments/        forward/ = forecasts saved before kickoff; qb2/ = the model file and track record; run records + snapshot manifests (committed); lockbox access log
docs/ARCHITECTURE.md approved architecture, rules and roadmap
docs/PHASE1_PLAN.md approved Phase 1 plan; DATA_SOURCES.md (coverage, limits, timing); DATA_DICTIONARY.md (generated)
src/                legacy v0 pipeline (FROZEN, hash-guarded; do not edit)
data/               NOT in git: raw downloads, derived tables, snapshot blobs, run predictions
```

## Quick start (new package)

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps   # newer versions do not reproduce every baseline number
python -m pytest                                  # unit tests (no data needed)

# v0 baseline: needs the frozen v0 snapshot in the local store. If missing, rebuild it from git history:
python -m nflpred snapshot restore-legacy
python -m nflpred baseline verify                 # re-run v0 through the new engine; must reproduce the original numbers
python -m nflpred baseline run                    # log v0 + benchmarks to experiments/runs/ with confidence intervals
python -m nflpred runs                            # list logged runs
python -m nflpred compare --candidate RUN_ID --reference RUN_ID   # paired test + promotion rule
```

Data is not stored in git. The original v0 inputs are recoverable from commit `463ef60`
(`snapshot restore-legacy` does this and verifies every file against its recorded SHA-256).

## Phase 1 data layer

Free nflverse data, stored under the git-ignored `data/v1/` (raw files kept unmodified with SHA-256 sidecars; processed tables
as deterministic CSV.gz with explicit schemas). Details: [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) and
[docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md).

```bash
python -m nflpred data update                     # download / conditionally refresh raw files (~770 MB first time); old versions are kept
python -m nflpred data build                      # raw -> processed tables (incremental; --full ignores the cache)
python -m nflpred data validate                   # structure, timing, missing-vs-zero, reconciliation; report in data/v1/reports/<UTC>/
python -m nflpred data snapshot --note "..."      # freeze the validated tables in the Phase 0 snapshot store
python -m nflpred data status                     # what is on disk
python -m nflpred data prune-superseded --keep 2 --yes   # explicit deletion of replaced raw versions (dry run without --yes)
python -m nflpred data docs                       # regenerate docs/DATA_DICTIONARY.md
python -m pytest -m "not data"                    # tests that need no local data; plain `pytest` also runs the real-data checks
```

Rules the data layer enforces (each has tests): a prediction may use only information known strictly before its cutoff; a missing
value is never filled with zero; historical depth charts and untimed injury rows are research-only; market data lives in its own
table and is unreachable from the independent pipeline.

## Legacy v0 pipeline (frozen)

The original pipeline, kept unchanged as the v0 baseline. It predicts NFL games from historical results. Its model with the betting
spread is not independent of the market.

Data comes from the public [nflverse](https://github.com/nflverse) project:
game results/schedules (1999–present), per-game team stats (1999+), and injury reports (2009+).

### Quick start

```bash
pip install -r requirements.txt

python src/collect.py          # games            -> data/raw/games.csv
python src/clean.py            # clean games      -> data/processed/games_clean.csv, games_upcoming.csv
python src/collect_extra.py    # team stats, injuries -> data/raw/stats_team/, data/raw/injuries/
python src/clean_extra.py      # merge            -> data/processed/games_enriched.csv
```

Run the scripts in that order. Re-running `collect*.py` pulls the latest data, which is
how you pick up new weeks of the season.

### Project layout

```
src/
  collect.py          download game results and schedules
  clean.py            clean games, split completed vs upcoming
  collect_extra.py    download per-game team stats and injury reports
  clean_extra.py      build team/injury tables and merge into games
data/
  raw/                downloaded files, untouched
  processed/          cleaned, model-ready tables
```

### Output files (`data/processed/`)

| File | Rows | Description |
|------|------|-------------|
| `games_clean.csv` | ~7,470 | Completed games with targets and pre-game context |
| `games_upcoming.csv` | ~80 | Scheduled games with no result yet — the ones to predict |
| `team_game_stats.csv` | ~14,900 | One row per team per game: offense, opponent-derived defense |
| `injuries_team_week.csv` | ~9,600 | Injury counts per team per week |
| `games_enriched.csv` | ~7,470 | `games_clean` plus home/away game stats and injury counts |

#### Key columns

- **Targets:** `home_win` (1/0), `margin` (home − away points), `total_points`, `tie`
- **Context:** `season`, `week`, `game_type`, `gameday`, `home_team`, `away_team`,
  `neutral_site`, `home_rest`/`away_rest` (days), `div_game`
- **Stadium/weather:** `roof`, `surface`, `indoor`, `temp`, `wind`, `temp_missing`
- **Market:** `spread_line`, `total_line`, `home_moneyline`, `away_moneyline`
- **People:** starting QBs and head coaches for each side
- **Team stats (enriched):** `home_*` / `away_*` for yards, TDs, EPA, first downs, sacks,
  penalties, turnovers; `*_allowed_*` is what the opponent did against that team
- **Injuries (enriched):** `home_inj_out`, `*_inj_questionable`, `*_inj_out_qb`,
  `*_inj_out_skill`, `*_inj_out_ol`; `injury_data_available` flags 2009+

### Cleaning decisions

- Dedupe by `game_id`; games without scores go to `games_upcoming.csv`.
- Franchise moves unified so team history is continuous: OAK→LV, SD→LAC, STL→LA.
- Indoor games (dome/closed roof) get neutral weather (70°F, 0 mph). Other missing
  weather is filled with the season median and flagged by `temp_missing`.
- Rest days clipped to 3–21; roof and surface text normalised.
- Stat tables are joined on season/week/team, not `game_id`, because IDs differ for
  some relocated teams.
- Validation checks run on every clean: unique games, no missing scores, 32 teams.

### Known limitations

- **Leakage:** all stats in `games_enriched.csv` are *post-game*. Do not feed a game's own
  stats into a model predicting that game; use rolling averages of previous games only.
- Moneylines are ~25% missing (mostly older games). Spread and total are complete.
- 19 games (e.g. Jacksonville home games 2001–02) lack team stats upstream and are null.
- Injury data is null before 2009. A team with no report in a week counts as zero injuries.
- Baseline to beat: home teams win ~56% of games.

### Modelling

```bash
python src/features.py         # leak-free pre-game features -> features.csv
python src/backtest.py dev     # walk-forward, seasons 2010-2019 (used for tuning)
python src/backtest.py holdout # walk-forward, seasons 2020-latest (scored once)
cd src && python predict.py    # predictions for scheduled games -> predictions.csv
```

Features use only information available before kickoff: Elo ratings, a per-QB rating,
rest, QB changes, and optionally the betting spread. Backtests are **walk-forward**: to
predict season S the model is trained only on earlier seasons.

#### Results (accuracy picking the winner)

| | Dev 2010-19 | Holdout 2020-26 |
|---|---|---|
| Always pick home team | 56.9% | 53.8% |
| Elo only | 65.0% | 63.7% |
| **Model without betting data** (Elo + QB rating) | 65.5% | 64.8% |
| Vegas spread favorite | 66.3% | 66.7% |
| **Model with spread** (Elo + QB + spread) | 66.3% | **67.1%** |

- The model is well calibrated: games it rates 80%+ are won ~82% of the time. (Legacy figure from the original pipeline's reports; no saved per-game file reproduces it, per the 2026-12-16 QA recomputation. The legacy holdout overlaps the protected 2020-2023 seasons, so it is not recomputed.)
- The edge over Vegas (+0.4 pts, about 8 games out of 1,880) is **not statistically
  significant**. Realistically the model matches the betting market. NFL outcomes have a
  hard ceiling near 67-70% because single games are noisy; "always correct" is not possible.

#### What was tried
- Tuning Elo (K, home advantage, season reversion): negligible gain, so defaults kept.
- Rolling team stats (EPA, yards, turnovers) and injury counts: **did not help**; they
  added noise (dev accuracy fell 0.5-1 pt), so they are excluded from the final model.
- QB rating: small but consistent gain without the spread.
- Gradient boosting vs logistic regression: logistic regression was as good or better.
- Tuning was done on 2010-2019 only; 2020+ was scored once to avoid overfitting.

### Next steps
Ideas that could add real signal: weather forecasts, player-level QB stats, snap counts,
and opening-vs-closing line movement. Expect small gains at best.
