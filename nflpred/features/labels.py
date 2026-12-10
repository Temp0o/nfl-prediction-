"""Outcomes and actual starters: LABELS ONLY.

This is the one module allowed to read post-game results and the actual starting QBs. Feature modules must never
import it (tests/test_phase2_architecture.py enforces that with an AST scan). Evaluation code attaches labels
after the feature frame is built; `oracle_starters` exists solely for explicitly marked diagnostics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def attach_labels(frame: pd.DataFrame, dim_game: pd.DataFrame, *, played_only: bool = True) -> pd.DataFrame:
    """Add home_score, away_score, margin, total, home_win, tie. Ties have home_win 0 and tie 1, as in v0 (the
    evaluation engine drops tie rows)."""
    res = dim_game[["game_id", "home_score", "away_score", "is_played"]].copy()
    out = frame.merge(res, on="game_id", how="left", validate="1:1")
    played = out["is_played"].fillna(False).astype(bool)
    hs = out["home_score"].astype("Float64").astype("float64")
    as_ = out["away_score"].astype("Float64").astype("float64")
    out["home_score"], out["away_score"] = hs, as_
    out["margin"] = hs - as_
    out["total"] = hs + as_
    out["home_win"] = np.where(played, (hs > as_).astype("float64"), np.nan)
    out["tie"] = np.where(played, (hs == as_).astype("float64"), np.nan)
    out = out.drop(columns=["is_played"])
    return out[played.to_numpy()].reset_index(drop=True) if played_only else out


def oracle_starters(dim_game: pd.DataFrame) -> pd.DataFrame:
    """Actual starters (at-kickoff information). Diagnostics only: columns are named oracle_* so a ModelSpec can refuse them."""
    return dim_game[["game_id", "home_qb_id", "away_qb_id"]].rename(
        columns={"home_qb_id": "oracle_home_qb_id", "away_qb_id": "oracle_away_qb_id"})


def actual_starters(qb_game: pd.DataFrame) -> pd.DataFrame:
    """The quarterback who took the first dropback of each team-game (Phase 1 `started`): one row per (game_id, team).
    LABELS ONLY: this is the answer the expected-starter model is judged against, and the source of explicitly marked
    `oracle_*` diagnostics. Raises if a team-game does not have exactly one starter, so an ambiguity can never pass silently."""
    s = qb_game[qb_game["started"].fillna(False).astype(bool)][["game_id", "team", "qb_id"]]
    dup = s.duplicated(["game_id", "team"], keep=False)
    if dup.any():
        raise ValueError(f"{int(dup.sum())} team-games have more than one starter")
    return s.rename(columns={"qb_id": "actual_qb_id"}).reset_index(drop=True)
