# NFL Game Prediction

> **Status:** the project is being rebuilt as a proper package (`nflpred/`) following [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
> Phase 0 (foundation + evaluation harness) and Phase 1 (data layer) are complete. The original pipeline in `src/` is the
> frozen **v0 baseline** and still works exactly as documented in the "Legacy v0 pipeline" section below.

## Repository map

```
nflpred/            new package: data (snapshots, as-of), models, evaluation, tracking, cli
  data/             content-addressed snapshots, point-in-time helpers, legacy adapter;
                    Phase 1: sources, download, tables/, build, validate, pregame accessors (see docs/DATA_SOURCES.md)
  models/           ModelSpec (+ market-use flag), baseline_v0 (frozen original model)
  evaluation/       walk-forward engine, metrics, bootstrap, lockbox guard, leakage tests, promotion rule
  features/ predictions/   reserved for later phases
config/default.toml season splits, evaluation + promotion rules, as-of cutoffs
config/data.toml    Phase 1 data-layer settings (download, result availability, validation limits)
tests/              pytest suite; tests/golden/ = frozen original v0 results
experiments/        run records + snapshot manifests (committed); lockbox access log
docs/ARCHITECTURE.md approved architecture, rules and roadmap
docs/PHASE1_PLAN.md approved Phase 1 plan; DATA_SOURCES.md (coverage, limits, timing); DATA_DICTIONARY.md (generated)
src/                legacy v0 pipeline (FROZEN, hash-guarded; do not edit)
data/               NOT in git: raw downloads, derived tables, snapshot blobs, run predictions
```

## Quick start (new package)

```bash
pip install pandas numpy scikit-learn pytest      # or: pip install -e ".[dev]"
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

Predict the outcome of NFL games from historical results. This repo currently covers
**data collection and cleaning**; feature engineering and modelling are the next steps.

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

- The model is well calibrated: games it rates 80%+ are won ~82% of the time.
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
