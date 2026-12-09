"""Clean raw NFL games into model-ready tables.

Outputs (data/processed/):
  games_clean.csv     completed games, with target `home_win`
  games_upcoming.csv  scheduled games with no result yet (to predict)
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "games.csv"
OUT = ROOT / "data" / "processed"

# Franchise moves -> current abbreviation, so a team's history is continuous.
TEAM_MAP = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

KEEP = [
    "game_id", "season", "game_type", "week", "gameday", "gametime",
    "away_team", "home_team", "away_score", "home_score",
    "neutral_site", "away_rest", "home_rest", "div_game",
    "roof", "surface", "temp", "wind", "indoor",
    "spread_line", "total_line", "away_moneyline", "home_moneyline",
    "away_qb_name", "home_qb_name", "away_coach", "home_coach",
]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates("game_id").copy()

    # Normalise team codes (also inside the game_id string)
    for col in ("home_team", "away_team"):
        df[col] = df[col].replace(TEAM_MAP)

    df["gameday"] = pd.to_datetime(df["gameday"])
    df["neutral_site"] = (df["location"] == "Neutral").astype(int)

    # Standardise stadium categories
    df["roof"] = df["roof"].str.lower().str.strip()
    df["surface"] = df["surface"].str.lower().str.strip().replace({"": np.nan})
    df["surface"] = df["surface"].replace({"grass ": "grass"})
    df["indoor"] = df["roof"].isin(["dome", "closed"]).astype(int)

    # Weather: indoor games have no weather -> neutral values; others imputed
    # with the season-wide median, with a flag so the model knows.
    df["temp_missing"] = (df["temp"].isna() & (df["indoor"] == 0)).astype(int)
    df.loc[df["indoor"] == 1, ["temp", "wind"]] = [70.0, 0.0]
    for c in ("temp", "wind"):
        df[c] = df[c].fillna(df.groupby("season")[c].transform("median"))
        df[c] = df[c].fillna(df[c].median())

    # Rest days: clip absurd values (bye weeks ~14, season openers 7)
    for c in ("home_rest", "away_rest"):
        df[c] = df[c].clip(3, 21)

    played = df["home_score"].notna() & df["away_score"].notna()
    done, upcoming = df[played].copy(), df[~played].copy()

    done["home_score"] = done["home_score"].astype(int)
    done["away_score"] = done["away_score"].astype(int)
    done["margin"] = done["home_score"] - done["away_score"]   # home perspective
    done["total_points"] = done["home_score"] + done["away_score"]
    done["tie"] = (done["margin"] == 0).astype(int)
    done["home_win"] = (done["margin"] > 0).astype(int)

    cols = KEEP + ["temp_missing"]
    done = done[cols + ["margin", "total_points", "tie", "home_win"]]
    upcoming = upcoming[cols]
    done = done.sort_values(["gameday", "game_id"]).reset_index(drop=True)
    upcoming = upcoming.sort_values(["gameday", "game_id"]).reset_index(drop=True)
    return done, upcoming


def validate(done: pd.DataFrame) -> None:
    assert done["game_id"].is_unique
    assert not done[["home_score", "away_score", "home_win"]].isna().any().any()
    assert (done[["home_score", "away_score"]] >= 0).all().all()
    assert done["home_team"].ne(done["away_team"]).all()
    assert len(set(done.home_team) | set(done.away_team)) == 32, "expected 32 teams"
    assert not done["temp"].isna().any() and not done["wind"].isna().any()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW)
    done, upcoming = clean(raw)
    validate(done)
    done.to_csv(OUT / "games_clean.csv", index=False)
    upcoming.to_csv(OUT / "games_upcoming.csv", index=False)

    print(f"raw rows:        {len(raw)}")
    print(f"completed games: {len(done)}  ({done.season.min()}-{done.season.max()})")
    print(f"upcoming games:  {len(upcoming)}")
    print(f"home win rate:   {done.home_win.mean():.3f}  (ties: {done.tie.sum()})")
    print(f"spread coverage: {done.spread_line.notna().mean():.1%}")
    print("remaining nulls in completed games:")
    print(done.isna().sum()[lambda s: s > 0].to_string())


if __name__ == "__main__":
    main()
