"""Final team_game and qb_game: per-season parts joined with dim_game context and the mirrored defensive view."""
from __future__ import annotations

import pandas as pd

from ..schema import Col, TableSchema
from .pbp import QB_GAME_PART, TEAM_GAME_PART

_OFF = [c for c in TEAM_GAME_PART.columns if c.name.startswith("off_")]
_PEN = [c for c in TEAM_GAME_PART.columns if c.name in ("penalties", "penalty_yards")]


def _mirror(c: Col) -> Col:
    return Col("def_" + c.name[4:], c.dtype, "defense view: " + c.doc.replace("offense: ", "") + " (the opponent's offense against this team)",
               c.timing, c.nullable, c.null_semantics, c.available_from_season)


TEAM_GAME = TableSchema("team_game", tuple([
    Col("game_id", "string", nullable=False, timing="meta"),
    Col("team", "string", "canonical team", "meta", False),
    Col("season", "Int64", nullable=False, timing="meta"),
    Col("week", "Int64", nullable=False, timing="meta"),
    Col("game_type", "string", nullable=False, timing="meta"),
    Col("opponent", "string", "canonical opponent", "meta", False),
    Col("is_home", "boolean", "home team", "pre_game", False),
    Col("neutral_site", "boolean", "neutral-site game", "pre_game", False),
    Col("rest_days", "Int64", "days since this team's previous game (schedule-derived)", "pre_game"),
    Col("points_for", "Int64", "points scored (final)", "post_game", False),
    Col("points_against", "Int64", "points allowed (final)", "post_game", False),
] + _PEN + _OFF + [_mirror(c) for c in _OFF]), key=("game_id", "team"),
    description=("one row per team per game that has play-by-play. off_* is what the team's offense did; def_* is what "
                 "the opponent's offense did against it. Sums and counts only. All columns describe that game (post_game): "
                 "usable for a later game only once dim_game.result_available_at has passed."))

QB_GAME = TableSchema("qb_game", tuple([
    Col("season", "Int64", nullable=False, timing="meta"), Col("week", "Int64", nullable=False, timing="meta"),
] + list(QB_GAME_PART.columns)), key=QB_GAME_PART.key, description=QB_GAME_PART.description)


def assemble_team_game(part: pd.DataFrame, dim_game: pd.DataFrame) -> pd.DataFrame:
    dg = dim_game[dim_game["has_pbp"] & dim_game["is_played"]]
    home = pd.DataFrame({"game_id": dg["game_id"], "team": dg["home_team"], "opponent": dg["away_team"], "is_home": True,
                         "rest_days": dg["home_rest"], "points_for": dg["home_score"], "points_against": dg["away_score"]})
    away = pd.DataFrame({"game_id": dg["game_id"], "team": dg["away_team"], "opponent": dg["home_team"], "is_home": False,
                         "rest_days": dg["away_rest"], "points_for": dg["away_score"], "points_against": dg["home_score"]})
    ctx = pd.concat([home, away], ignore_index=True).merge(
        dg[["game_id", "season", "week", "game_type", "neutral_site"]], on="game_id")
    pairs = set(zip(part["game_id"], part["team"]))
    want = set(zip(ctx["game_id"], ctx["team"]))
    if pairs - want:
        raise ValueError(f"play-by-play has team-games that dim_game does not know: {sorted(pairs - want)[:5]}")
    # A team with no scrimmage play in a game that has play-by-play cannot be summarised; it must not be silently dropped.
    absent = want - pairs
    if absent:
        raise ValueError(f"{len(absent)} team-games in dim_game have play-by-play but no scrimmage plays: {sorted(absent)[:5]}")
    out = ctx.merge(part, on=["game_id", "team"], how="left", validate="1:1")
    off_names = [c.name for c in _OFF]
    opp = part[["game_id", "team"] + off_names].rename(columns={"team": "opponent", **{n: "def_" + n[4:] for n in off_names}})
    out = out.merge(opp, on=["game_id", "opponent"], how="left", validate="1:1")
    return out


def assemble_qb_game(part: pd.DataFrame, dim_game: pd.DataFrame) -> pd.DataFrame:
    gm = dim_game[["game_id", "season", "week", "home_team", "away_team"]]
    out = part.merge(gm, on="game_id", how="left", validate="m:1")
    bad = ~((out["team"] == out["home_team"]) | (out["team"] == out["away_team"]))
    if bad.any():
        raise ValueError(f"{int(bad.sum())} qb_game rows whose team did not play in the game")
    return out.drop(columns=["home_team", "away_team"])
