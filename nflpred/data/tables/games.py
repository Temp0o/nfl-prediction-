"""dim_game: one row per scheduled or played game, with explicit timing for every column.

Timing classes (see schema.py): schedule facts are `pre_game`; the actual starting QBs, head coaches, referee,
observed weather and roof state are `at_kickoff` (they are confirmed only around kickoff, so never pregame features);
scores are `post_game`. No betting-market column lives here.

Result availability (the conservative rule from docs/PHASE1_PLAN.md section 5):
    game_end_utc        last play timestamp when the implied duration is plausible, else a labelled fallback
    result_available_at = game_end_utc + buffer           basis: rule_game_end_plus_buffer | rule_kickoff_plus_fallback
                        = max(first_seen, game_end_utc)    basis: observed_ingest   (only for games first seen in a refresh)
"""
from __future__ import annotations

import pandas as pd

from ...config import Config
from ..asof import kickoff_utc, snapshot_cutoff
from ..ids import map_teams
from ..schema import Col, TableSchema
from ..settings import DataCfg

DIM_GAME = TableSchema("dim_game", (
    Col("game_id", "string", "nflverse game id (YYYY_WW_AWAY_HOME; may embed a historical team code)", "static", False),
    Col("season", "Int64", "season", "static", False),
    Col("week", "Int64", "week (playoff weeks continue the numbering)", "static", False),
    Col("game_type", "string", "REG | WC | DIV | CON | SB", "static", False),
    Col("gameday", "string", "scheduled local date (ISO)", "pre_game", False),
    Col("home_team", "string", "canonical home team", "static", False),
    Col("away_team", "string", "canonical away team", "static", False),
    Col("neutral_site", "boolean", "neutral-site game", "pre_game", False),
    Col("div_game", "boolean", "divisional game", "pre_game", False),
    Col("stadium_id", "string", "stadium id", "pre_game"),
    Col("stadium", "string", "stadium name", "pre_game"),
    Col("surface", "string", "playing surface as listed by the schedule source", "pre_game"),
    Col("home_rest", "Int64", "days since the home team's previous game (schedule-derived)", "pre_game"),
    Col("away_rest", "Int64", "days since the away team's previous game (schedule-derived)", "pre_game"),
    Col("kickoff_utc", "datetime", "scheduled kickoff", "pre_game", False),
    Col("kickoff_estimated", "boolean", "true when the source had no kick time and a default was assumed", "pre_game", False),
    Col("cutoff_early_utc", "datetime", "early prediction cutoff (Tuesday 09:00 ET of game week)", "pre_game", False),
    Col("cutoff_final_utc", "datetime", "final prediction cutoff (kickoff - 90 min)", "pre_game", False),
    Col("roof", "string", "roof type/state as recorded (retractable roofs are decided on game day)", "at_kickoff"),
    Col("temp", "Float64", "observed temperature (F); null for domes and unrecorded games", "at_kickoff"),
    Col("wind", "Float64", "observed wind (mph); null for domes and unrecorded games", "at_kickoff"),
    Col("referee", "string", "referee", "at_kickoff"),
    Col("home_coach", "string", "head coach of record", "at_kickoff"),
    Col("away_coach", "string", "head coach of record", "at_kickoff"),
    Col("home_qb_id", "string", "actual starting QB (confirmed ~90 min before kickoff)", "at_kickoff"),
    Col("away_qb_id", "string", "actual starting QB", "at_kickoff"),
    Col("home_qb_name", "string", "actual starting QB name", "at_kickoff"),
    Col("away_qb_name", "string", "actual starting QB name", "at_kickoff"),
    Col("home_score", "Int64", "final home score (null until played)", "post_game", null_semantics="unavailable_at_cutoff"),
    Col("away_score", "Int64", "final away score (null until played)", "post_game", null_semantics="unavailable_at_cutoff"),
    Col("overtime", "boolean", "went to overtime", "post_game", null_semantics="unavailable_at_cutoff"),
    Col("is_played", "boolean", "scores are present", "meta", False),
    Col("has_pbp", "boolean", "play-by-play exists for the game", "meta", False),
    Col("has_snaps", "boolean", "snap counts exist for the game", "meta", False),
    Col("pbp_n_plays", "Int64", "play rows in play-by-play", "meta"),
    Col("game_end_utc", "datetime", "estimated end of the game", "meta", null_semantics="unavailable_at_cutoff"),
    Col("game_end_basis", "string", "pbp_last_play | fallback_kickoff_plus_duration | fallback_estimated_kickoff | not_played", "meta", False),
    Col("result_available_at", "datetime", "when this game's result and play-by-play statistics may be used", "meta", null_semantics="unavailable_at_cutoff"),
    Col("result_available_basis", "string", "rule_game_end_plus_buffer | rule_kickoff_plus_fallback | observed_ingest | not_played", "meta", False),
), key=("game_id",), description="one row per game; every column has a timing class")

GAME_SOURCE_COLS = ["game_id", "season", "game_type", "week", "gameday", "gametime", "away_team", "away_score", "home_team",
                    "home_score", "location", "overtime", "away_rest", "home_rest", "div_game", "roof", "surface", "temp",
                    "wind", "away_qb_id", "home_qb_id", "away_qb_name", "home_qb_name", "away_coach", "home_coach",
                    "referee", "stadium_id", "stadium"]


def build_dim_game(games_raw: pd.DataFrame, pbp_game: pd.DataFrame, snap_game_ids: set, first_seen: pd.DataFrame,
                   cfg: Config, dcfg: DataCfg) -> pd.DataFrame:
    g = games_raw.copy()
    missing = [c for c in GAME_SOURCE_COLS if c not in g.columns]
    if missing:
        raise ValueError(f"games.csv lacks expected columns {missing}")
    g = g.reset_index(drop=True)
    out = pd.DataFrame({"game_id": g["game_id"], "season": g["season"], "week": g["week"], "game_type": g["game_type"],
                        "gameday": g["gameday"]})
    out["home_team"] = map_teams(g["home_team"], g["season"], what="games.home_team")
    out["away_team"] = map_teams(g["away_team"], g["season"], what="games.away_team")
    out["neutral_site"] = g["location"].astype("string").eq("Neutral")
    out["div_game"] = g["div_game"].astype("boolean")
    for c in ("stadium_id", "stadium", "surface", "home_rest", "away_rest", "roof", "temp", "wind", "referee",
              "home_coach", "away_coach", "home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name",
              "home_score", "away_score"):
        out[c] = g[c]
    out["overtime"] = g["overtime"].astype("Float64").eq(1).astype("boolean").where(g["overtime"].notna(), pd.NA)

    ko = kickoff_utc(g["gameday"], g["gametime"], cfg.asof)
    out["kickoff_utc"] = ko["kickoff_utc"].reset_index(drop=True)
    out["kickoff_estimated"] = ko["kickoff_estimated"].reset_index(drop=True)
    out["cutoff_early_utc"] = snapshot_cutoff(out["kickoff_utc"], "early", cfg.asof)
    out["cutoff_final_utc"] = snapshot_cutoff(out["kickoff_utc"], "final", cfg.asof)

    out["is_played"] = g["home_score"].notna() & g["away_score"].notna()
    out["overtime"] = out["overtime"].where(out["is_played"], pd.NA)  # a post-game fact is unknown, not False, until played
    pg = pbp_game.set_index("game_id")
    out["has_pbp"] = out["game_id"].isin(pg.index)
    out["has_snaps"] = out["game_id"].isin(snap_game_ids)
    out["pbp_n_plays"] = out["game_id"].map(pg["n_plays"]).astype("Int64")

    # --- game end and result availability
    last = pd.to_datetime(out["game_id"].map(pg["last_time_utc"]), utc=True)
    dur_h = (last - out["kickoff_utc"]).dt.total_seconds() / 3600
    plausible = last.notna() & dur_h.between(dcfg.min_game_hours, dcfg.max_game_hours)
    fb_h = pd.Series(dcfg.fallback_game_hours, index=out.index).where(~out["kickoff_estimated"], dcfg.estimated_kickoff_fallback_hours)
    fallback_end = out["kickoff_utc"] + pd.to_timedelta(fb_h, unit="h")
    played = out["is_played"]
    end = last.where(plausible, fallback_end).where(played)
    out["game_end_utc"] = end
    basis = pd.Series("not_played", index=out.index, dtype="object")
    basis[played & plausible] = "pbp_last_play"
    basis[played & ~plausible & ~out["kickoff_estimated"]] = "fallback_kickoff_plus_duration"
    basis[played & ~plausible & out["kickoff_estimated"]] = "fallback_estimated_kickoff"
    out["game_end_basis"] = basis

    avail = end + pd.Timedelta(hours=dcfg.result_buffer_hours)
    rbasis = pd.Series("not_played", index=out.index, dtype="object")
    rbasis[played & plausible] = "rule_game_end_plus_buffer"
    rbasis[played & ~plausible] = "rule_kickoff_plus_fallback"
    if len(first_seen):
        fs = first_seen.drop_duplicates("game_id").set_index("game_id")
        seen_at = pd.to_datetime(out["game_id"].map(fs["first_seen_at"]), utc=True)
        live = seen_at.notna() & played & out["has_pbp"]
        # Observed ingestion replaces the rule: we really had the data at first_seen_at (never earlier than game end).
        avail = avail.mask(live, pd.concat([seen_at, end], axis=1).max(axis=1))
        rbasis[live] = "observed_ingest"
    out["result_available_at"] = avail.where(played)
    out["result_available_basis"] = rbasis
    return out
