"""depth_chart: both source regimes in one table, with timing stated per row.

  weekly_2001_2024      one chart per team per week. NO timestamp: we cannot show these snapshots existed before the
                        prediction cutoff, so they are RESEARCH ONLY. No pregame accessor returns them, not even
                        lagged by a week (approved decision 2).
  timestamped_2025plus  daily snapshots with a source timestamp `dt`; known_at = dt. Usable for pregame features only
                        after validation records `depth_charts_2025plus: passed` (validate.py).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..ids import map_teams
from ..schema import Col, TableSchema
from ..settings import DataCfg
from .positions import to_group

REGIMES = ("weekly_2001_2024", "timestamped_2025plus")

DEPTH_CHART = TableSchema("depth_chart", (
    Col("regime", "string", "weekly_2001_2024 | timestamped_2025plus", "meta", False),
    Col("season", "Int64", nullable=False, timing="meta"),
    Col("source_row", "Int64", "row number within the source file (surrogate: the source has duplicate natural keys)", "meta", False),
    Col("team", "string", "canonical team", "meta", False),
    Col("week", "Int64", "week of the weekly chart (null for timestamped snapshots)", "meta"),
    Col("game_type", "string", "weekly regime only; includes SBBYE", "meta"),
    Col("known_at", "datetime", "source snapshot timestamp (timestamped regime only)", "pre_game",
        null_semantics="unavailable_at_cutoff"),
    Col("known_at_basis", "string", "source_snapshot_timestamp | none", "meta", False),
    Col("timing_quality", "string", "untimed_weekly (research only) | timestamped_snapshot", "meta", False),
    Col("unit", "string", "Offense | Defense | Special Teams (weekly) or formation/package (timestamped)", "pre_game"),
    Col("slot", "string", "source slot label (free text in the weekly regime: not validated)", "pre_game"),
    Col("depth_rank", "Int64", "depth ordering within the slot (1 = starter)", "pre_game"),
    Col("gsis_id", "string", "canonical player id", "pre_game"),
    Col("espn_id", "string", "ESPN id (timestamped regime only)", "pre_game"),
    Col("player_name", "string", "name as listed", "pre_game"),
    Col("position_group", "string", "standard group of the player's listed position", "pre_game"),
), key=("regime", "season", "source_row"), description=(
    "research-only until validated; see module docstring. Weekly rows carry known_at = null on purpose."))

DEPTH_PATTERN = r"depth_charts_(\d{4})\.csv"


def _s(d: pd.DataFrame, c: str) -> pd.Series:
    s = d[c].astype("string").str.strip()
    return s.where(s != "", pd.NA)


def build_depth(dcfg: DataCfg) -> pd.DataFrame:
    from ..build import raw_files
    first_ts = dcfg.depth_timestamped_from
    frames = []
    for season, p in raw_files(dcfg, "depth_charts", DEPTH_PATTERN).items():
        d = pd.read_csv(p, dtype="string", keep_default_na=False, na_values=[""])
        n = len(d)
        base = {"season": pd.Series(season, index=d.index), "source_row": pd.Series(range(n), index=d.index)}
        if season < first_ts:
            need = ["club_code", "week", "game_type", "depth_team", "formation", "depth_position", "gsis_id", "full_name", "position"]
            missing = [c for c in need if c not in d.columns]
            if missing:
                raise ValueError(f"{p.name}: weekly depth chart lacks {missing}")
            f = pd.DataFrame({**base, "regime": "weekly_2001_2024",
                              "team": map_teams(_s(d, "club_code"), pd.Series(season, index=d.index), what=f"depth_{season}.club_code"),
                              "week": pd.to_numeric(d["week"], errors="coerce"), "game_type": _s(d, "game_type"),
                              "known_at": pd.NaT, "known_at_basis": "none", "timing_quality": "untimed_weekly",
                              "unit": _s(d, "formation"), "slot": _s(d, "depth_position"),
                              "depth_rank": pd.to_numeric(d["depth_team"], errors="coerce"),
                              "gsis_id": _s(d, "gsis_id"), "espn_id": pd.NA, "player_name": _s(d, "full_name"),
                              "position_group": to_group(d["position"], what=f"depth_{season}.position")})
        else:
            need = ["dt", "team", "player_name", "espn_id", "gsis_id", "pos_grp", "pos_abb", "pos_rank"]
            missing = [c for c in need if c not in d.columns]
            if missing:
                raise ValueError(f"{p.name}: timestamped depth chart lacks {missing}")
            ts = pd.to_datetime(d["dt"], utc=True, errors="raise")
            f = pd.DataFrame({**base, "regime": "timestamped_2025plus",
                              "team": map_teams(_s(d, "team"), pd.Series(season, index=d.index), what=f"depth_{season}.team"),
                              "week": pd.NA, "game_type": pd.NA, "known_at": ts, "known_at_basis": "source_snapshot_timestamp",
                              "timing_quality": "timestamped_snapshot", "unit": _s(d, "pos_grp"), "slot": _s(d, "pos_abb"),
                              "depth_rank": pd.to_numeric(d["pos_rank"], errors="coerce"), "gsis_id": _s(d, "gsis_id"),
                              "espn_id": _s(d, "espn_id"), "player_name": _s(d, "player_name"),
                              "position_group": to_group(d["pos_abb"], what=f"depth_{season}.pos_abb")})
        frames.append(f)
    return pd.concat(frames, ignore_index=True)
