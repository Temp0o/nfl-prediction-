"""player_game_snaps (2013+): offensive / defensive / special-teams snaps per player per game. All post_game.

Snap counts are keyed by Pro Football Reference ids; we map them to GSIS through players.csv. A row that cannot be
mapped keeps a null gsis_id and says so in `id_match_method`; there is no fuzzy name matching.
Coverage starts in 2013: the 2012 source file is empty and earlier years do not exist (a coverage fact, not zeros).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..ids import map_teams
from ..schema import Col, TableSchema
from ..settings import DataCfg
from .positions import to_group

PLAYER_GAME_SNAPS = TableSchema("player_game_snaps", (
    Col("game_id", "string", nullable=False, timing="meta"),
    Col("team", "string", "canonical team", "meta", False),
    Col("pfr_player_id", "string", "Pro Football Reference id", "meta", False),
    Col("season", "Int64", nullable=False, timing="meta"),
    Col("week", "Int64", nullable=False, timing="meta"),
    Col("game_type", "string", nullable=False, timing="meta"),
    Col("opponent", "string", "canonical opponent", "meta", False),
    Col("gsis_id", "string", "canonical player id (null when unmatched)", "meta"),
    Col("id_match_method", "string", "pfr_crosswalk | unmatched", "meta", False),
    Col("player_name", "string", "name as listed by the snap-count source", "post_game"),
    Col("position_raw", "string", "listed position (may be a combination such as 'DE/DT')", "post_game"),
    Col("position_group", "string", "standard group of the first listed position", "post_game"),
    Col("offense_snaps", "Int64", "offensive snaps", "post_game", False),
    Col("offense_pct", "Float64", "share of team offensive snaps (as published)", "post_game", False),
    Col("defense_snaps", "Int64", "defensive snaps", "post_game", False),
    Col("defense_pct", "Float64", "share of team defensive snaps (as published)", "post_game", False),
    Col("st_snaps", "Int64", "special-teams snaps", "post_game", False),
    Col("st_pct", "Float64", "share of team special-teams snaps (as published)", "post_game", False),
), key=("game_id", "team", "pfr_player_id"), description=(
    "per player per game, 2013+. Every column describes that game. A row means the player was in the source; absence of a "
    "row is not a zero-snap observation."))

SNAP_PATTERN = r"snap_counts_(\d{4})\.csv"
COLS = ["game_id", "season", "game_type", "week", "player", "pfr_player_id", "position", "team", "opponent",
        "offense_snaps", "offense_pct", "defense_snaps", "defense_pct", "st_snaps", "st_pct"]


def snap_files(dcfg: DataCfg) -> dict[int, Path]:
    from ..build import raw_files
    return raw_files(dcfg, "snap_counts", SNAP_PATTERN)


def game_ids(dcfg: DataCfg) -> set[str]:
    out: set[str] = set()
    for p in snap_files(dcfg).values():
        out |= set(pd.read_csv(p, usecols=["game_id"], dtype=str)["game_id"].dropna())
    return out


def build_snaps(dcfg: DataCfg, dim_player: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for season, p in snap_files(dcfg).items():
        d = pd.read_csv(p, dtype={"game_id": "string", "pfr_player_id": "string", "player": "string", "position": "string",
                                  "team": "string", "opponent": "string", "game_type": "string"})
        if d.empty:
            continue
        missing = [c for c in COLS if c not in d.columns]
        if missing:
            raise ValueError(f"{p.name}: lacks expected columns {missing}")
        frames.append(d[COLS])
    raw = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame({"game_id": raw["game_id"], "team": map_teams(raw["team"], raw["season"], what="snaps.team"),
                        "pfr_player_id": raw["pfr_player_id"], "season": raw["season"], "week": raw["week"],
                        "game_type": raw["game_type"], "opponent": map_teams(raw["opponent"], raw["season"], what="snaps.opponent")})
    xwalk = dim_player.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id", keep=False).set_index("pfr_id")["gsis_id"]
    out["gsis_id"] = out["pfr_player_id"].map(xwalk)
    out["id_match_method"] = pd.Series("unmatched", index=out.index).where(out["gsis_id"].isna(), "pfr_crosswalk")
    out["player_name"] = raw["player"]
    out["position_raw"] = raw["position"]
    out["position_group"] = to_group(raw["position"], what="snaps.position", first_token=True)
    for c in ("offense_snaps", "offense_pct", "defense_snaps", "defense_pct", "st_snaps", "st_pct"):
        out[c] = raw[c]
    return out
