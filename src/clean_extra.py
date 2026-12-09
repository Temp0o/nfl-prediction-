"""Build team-game stats and injury features, merged onto the cleaned games.

Outputs (data/processed/):
  team_game_stats.csv  one row per team per game (offense + opponent-derived defense)
  injuries_team_week.csv  injury counts per team per week
  games_enriched.csv   games_clean + home_/away_ post-game stats + pre-game injury counts

NOTE: the stats columns describe what happened IN that game. Using them directly to
predict the same game is leakage. Next step: turn them into rolling averages of
*previous* games before modelling.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"

OFF = ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
       "sacks_suffered", "passing_epa", "passing_first_downs", "carries", "rushing_yards",
       "rushing_tds", "rushing_epa", "rushing_first_downs", "penalties", "penalty_yards",
       "fumbles_lost_total"]
SKILL_POS = {"QB", "RB", "WR", "TE"}
OL_POS = {"T", "G", "C", "OL"}


def team_game_stats() -> pd.DataFrame:
    t = pd.concat(pd.read_csv(f) for f in sorted((RAW / "stats_team").glob("*.csv")))
    t = t[["season", "week", "season_type", "game_id", "team", "opponent_team"] + OFF].copy()
    t["fumbles_lost_total"] = t["fumbles_lost_total"].fillna(0)
    # Defense = what the opponent's offense did against this team
    opp = t[["game_id", "team"] + OFF].rename(columns={"team": "opponent_team"})
    opp = opp.rename(columns={c: f"allowed_{c}" for c in OFF})
    t = t.merge(opp, on=["game_id", "opponent_team"], how="left")
    t["turnovers"] = t["passing_interceptions"] + t["fumbles_lost_total"]
    t["takeaways"] = t["allowed_passing_interceptions"] + t["allowed_fumbles_lost_total"]
    t["yards_per_attempt"] = t["passing_yards"] / t["attempts"].where(t["attempts"] > 0)
    t["yards_per_carry"] = t["rushing_yards"] / t["carries"].where(t["carries"] > 0)
    return t.drop_duplicates(["season", "week", "team"])


def injuries_team_week() -> pd.DataFrame:
    i = pd.concat(pd.read_csv(f) for f in sorted((RAW / "injuries").glob("*.csv")))
    i = i.drop_duplicates(["season", "week", "team", "gsis_id"])
    i["out"] = i["report_status"].isin(["Out", "Doubtful"])
    i["questionable"] = i["report_status"].eq("Questionable")
    g = i.groupby(["season", "week", "team"])
    res = pd.DataFrame({
        "inj_out": g["out"].sum(),
        "inj_questionable": g["questionable"].sum(),
        "inj_out_qb": i[i.out & (i.position == "QB")].groupby(["season", "week", "team"]).size(),
        "inj_out_skill": i[i.out & i.position.isin(SKILL_POS)].groupby(["season", "week", "team"]).size(),
        "inj_out_ol": i[i.out & i.position.isin(OL_POS)].groupby(["season", "week", "team"]).size(),
    }).fillna(0).astype(int).reset_index()
    return res


def main():
    games = pd.read_csv(OUT / "games_clean.csv")
    stats, inj = team_game_stats(), injuries_team_week()
    stats.to_csv(OUT / "team_game_stats.csv", index=False)
    inj.to_csv(OUT / "injuries_team_week.csv", index=False)

    side_cols = [c for c in stats.columns if c not in ("season", "week", "season_type", "game_id", "team", "opponent_team")]
    df = games
    for side in ("home", "away"):
        # Join on season/week/team, not game_id: ids differ for some relocated teams
        s = stats[["season", "week", "team"] + side_cols].rename(columns={"team": f"{side}_team", **{c: f"{side}_{c}" for c in side_cols}})
        df = df.merge(s, on=["season", "week", f"{side}_team"], how="left")
        j = inj.rename(columns={"team": f"{side}_team", **{c: f"{side}_{c}" for c in inj.columns if c.startswith("inj_")}})
        df = df.merge(j, on=["season", "week", f"{side}_team"], how="left")
    inj_cols = [c for c in df.columns if "inj_" in c]
    has_inj = df["season"] >= 2009
    df["injury_data_available"] = has_inj.astype(int)
    df[inj_cols] = df[inj_cols].fillna(0).astype(int).where(has_inj)   # null before 2009
    df.to_csv(OUT / "games_enriched.csv", index=False)

    print(f"team-game rows: {len(stats)}  injury team-weeks: {len(inj)}")
    print(f"enriched games: {df.shape}")
    print(f"stats coverage:  {df['home_passing_yards'].notna().mean():.1%}")
    print(f"injury coverage: {df.loc[has_inj, 'home_inj_out'].notna().mean():.1%} of 2009+ games")
    print(f"unmatched stats rows: {df['home_passing_yards'].isna().sum()}")


if __name__ == "__main__":
    main()
