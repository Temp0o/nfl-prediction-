# NFL game prediction

Predict NFL game outcomes from historical games (1999–present, via the public
[nflverse](https://github.com/nflverse/nfldata) schedules dataset).

## Pipeline
```
pip install pandas
python src/collect.py   # -> data/raw/games.csv
python src/clean.py     # -> data/processed/games_clean.csv, games_upcoming.csv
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

## Next steps
Rolling team-strength features (Elo, recent points for/against, QB), computed
using only games *before* each kickoff to avoid leakage, then a baseline model
validated by training on past seasons and testing on later ones.
