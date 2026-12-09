"""Dimension tables: teams, aliases, players, and the isolated market table."""
from __future__ import annotations

import pandas as pd

from ..ids import CANONICAL_TEAMS, team_alias_table
from ..schema import Col, TableSchema

DIM_TEAM = TableSchema("dim_team", (
    Col("team", "string", "canonical franchise code (current code across all eras)", "static", False),
    Col("team_name", "string", "current franchise name", "static", False),
    Col("conference", "string", "current conference", "static", False),
    Col("division", "string", "current division", "static", False),
), key=("team",), description="the 32 franchises")

DIM_TEAM_ALIAS = TableSchema("dim_team_alias", (
    Col("alias", "string", "historical code used by some sources", "static", False),
    Col("team", "string", "canonical code it maps to", "static", False),
    Col("first_season", "Int64", "first season the alias is valid", "static", False),
    Col("last_season", "Int64", "last season the alias is valid", "static", False),
), key=("alias",), description="aliases are valid only inside their season window; elsewhere they are errors")

DIM_PLAYER = TableSchema("dim_player", (
    Col("gsis_id", "string", "canonical player id", "static", False),
    Col("pfr_id", "string", "Pro Football Reference id (crosswalk for snap counts)", "static"),
    Col("display_name", "string", "name", "static"),
    Col("first_name", "string", "first name", "static"),
    Col("last_name", "string", "last name", "static"),
    Col("birth_date", "string", "ISO date of birth", "static"),
    Col("college_name", "string", "college", "static"),
    Col("draft_year", "Int64", "draft year (null for undrafted or unknown)", "static"),
    Col("draft_round", "Int64", "draft round", "static"),
    Col("draft_pick", "Int64", "overall pick", "static"),
    Col("draft_team", "string", "team that drafted the player", "static"),
    Col("rookie_season", "Int64", "first NFL season", "static"),
), key=("gsis_id",), description=(
    "static attributes only. players.csv also carries current-state columns (status, latest_team, last_season, "
    "years_of_experience, jersey_number, height, weight, position): they describe *today*, not the past, and are never "
    "joined to history."))

# Whitelist: anything not listed here is dropped on purpose.
PLAYER_STATIC = ["gsis_id", "pfr_id", "display_name", "first_name", "last_name", "birth_date", "college_name",
                 "draft_year", "draft_round", "draft_pick", "draft_team", "rookie_season"]

MARKET_LINES = TableSchema("market_game_lines", (
    Col("game_id", "string", nullable=False, timing="meta"),
    Col("season", "Int64", nullable=False, timing="meta"),
    Col("week", "Int64", nullable=False, timing="meta"),
    Col("spread_line", "Float64", "home spread as published by nfldata (capture time unknown)", "meta"),
    Col("total_line", "Float64", "over/under line", "meta"),
    Col("home_moneyline", "Float64", "home moneyline", "meta"),
    Col("away_moneyline", "Float64", "away moneyline", "meta"),
    Col("home_spread_odds", "Float64", "price on the home spread", "meta"),
    Col("away_spread_odds", "Float64", "price on the away spread", "meta"),
    Col("over_odds", "Float64", "price on the over", "meta"),
    Col("under_odds", "Float64", "price on the under", "meta"),
), key=("game_id",), group="market", description=(
    "ISOLATED betting-market data. Never read by the independent pipeline (a test enforces it). Timestamps of line "
    "capture are not provided by the source, so these are benchmark data only until Phase 6 collects its own snapshots."))


def build_dim_team() -> pd.DataFrame:
    return pd.DataFrame([{"team": t, "team_name": n, "conference": c, "division": d}
                         for t, (n, c, d) in CANONICAL_TEAMS.items()])


def build_dim_team_alias() -> pd.DataFrame:
    return team_alias_table()


def build_dim_player(players_raw: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in PLAYER_STATIC if c not in players_raw.columns]
    if missing:
        raise ValueError(f"players.csv lacks expected columns {missing}")
    df = players_raw[PLAYER_STATIC].copy()
    df = df[df["gsis_id"].notna()]
    return df


def build_market(games_raw: pd.DataFrame) -> pd.DataFrame:
    cols = [c.name for c in MARKET_LINES.columns]
    return games_raw[cols].copy()
