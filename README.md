# NFL Game Prediction

Predict the outcome of NFL games from historical results. This repo currently covers
**data collection and cleaning**; feature engineering and modelling are the next steps.

Data comes from the public [nflverse](https://github.com/nflverse) project:
game results/schedules (1999–present), per-game team stats (1999+), and injury reports (2009+).

## Quick start

```bash
pip install -r requirements.txt

python src/collect.py          # games            -> data/raw/games.csv
python src/clean.py            # clean games      -> data/processed/games_clean.csv, games_upcoming.csv
python src/collect_extra.py    # team stats, injuries -> data/raw/stats_team/, data/raw/injuries/
python src/clean_extra.py      # merge            -> data/processed/games_enriched.csv
```

Run the scripts in that order. Re-running `collect*.py` pulls the latest data, which is
how you pick up new weeks of the season.

## Project layout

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

## Output files (`data/processed/`)

| File | Rows | Description |
|------|------|-------------|
| `games_clean.csv` | ~7,470 | Completed games with targets and pre-game context |
| `games_upcoming.csv` | ~80 | Scheduled games with no result yet — the ones to predict |
| `team_game_stats.csv` | ~14,900 | One row per team per game: offense, opponent-derived defense |
| `injuries_team_week.csv` | ~9,600 | Injury counts per team per week |
| `games_enriched.csv` | ~7,470 | `games_clean` plus home/away game stats and injury counts |

### Key columns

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

## Cleaning decisions

- Dedupe by `game_id`; games without scores go to `games_upcoming.csv`.
- Franchise moves unified so team history is continuous: OAK→LV, SD→LAC, STL→LA.
- Indoor games (dome/closed roof) get neutral weather (70°F, 0 mph). Other missing
  weather is filled with the season median and flagged by `temp_missing`.
- Rest days clipped to 3–21; roof and surface text normalised.
- Stat tables are joined on season/week/team, not `game_id`, because IDs differ for
  some relocated teams.
- Validation checks run on every clean: unique games, no missing scores, 32 teams.

## Known limitations

- **Leakage:** all stats in `games_enriched.csv` are *post-game*. Do not feed a game's own
  stats into a model predicting that game; use rolling averages of previous games only.
- Moneylines are ~25% missing (mostly older games). Spread and total are complete.
- 19 games (e.g. Jacksonville home games 2001–02) lack team stats upstream and are null.
- Injury data is null before 2009. A team with no report in a week counts as zero injuries.
- Baseline to beat: home teams win ~56% of games.

## Next steps

1. Rolling team-strength features (Elo, last-N points for/against, EPA, QB), built only
   from games before each kickoff.
2. Baseline models (logistic regression, gradient boosting) validated by training on
   earlier seasons and testing on later ones.
3. Compare against the Vegas spread and the home-win baseline.
