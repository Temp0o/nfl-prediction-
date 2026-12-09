# NFL game prediction

Predict NFL game outcomes from historical games (1999–present, via the public
[nflverse](https://github.com/nflverse/nfldata) schedules dataset).

## Pipeline
```
pip install pandas
python src/collect.py   # -> data/raw/games.csv
python src/clean.py     # -> data/processed/games_clean.csv, games_upcoming.csv
python src/collect_extra.py   # -> data/raw/stats_team/, data/raw/injuries/
python src/clean_extra.py     # -> team_game_stats.csv, injuries_team_week.csv, games_enriched.csv
```

## Cleaning steps
- Dedupe by `game_id`; split completed games from not-yet-played ones
- Franchise moves unified (OAK→LV, SD→LAC, STL→LA)
- Targets: `home_win`, `margin` (home − away), `total_points`; ties flagged (`tie`)
- Indoor games (dome/closed roof) get neutral weather (70°F, 0 mph); other missing
  weather is filled with the season median plus a `temp_missing` flag
- Rest days clipped to 3–21; `neutral_site` flag; stadium roof/surface normalised
- Betting lines (`spread_line`, `total_line`) kept: full coverage. Moneylines are
  ~25% missing (mostly older games) and left as null.

## Extra data (games_enriched.csv)
- **Team game stats (1999+)**: passing/rushing yards, TDs, EPA, first downs, sacks,
  penalties, turnovers; defense = opponent's offense (`*_allowed_*`), takeaways.
  19 games (JAX home games 2001-02, a few others) are missing upstream and left null.
- **Injuries (2009+)**: per team-week counts of Out/Doubtful and Questionable players,
  plus QB / skill / offensive-line outs. Null before 2009 (`injury_data_available`=0).
- Stats columns describe the game itself, so they are **post-game**: use only as rolling
  averages of previous games, never for the game being predicted.

## Next steps
Rolling team-strength features (Elo, recent points for/against, QB), computed
using only games *before* each kickoff to avoid leakage, then a baseline model
validated by training on past seasons and testing on later ones.
