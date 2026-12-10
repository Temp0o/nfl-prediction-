"""Leakage checks for the point-in-time builder, usable by every feature group.

Invariance: take a time T. Results that are not yet available at T (per tier) are scrambled; features of every game
whose cutoff is <= T must not move. Replay: delete every game that kicked off at or after T; features of games whose
cutoff is < T must be identical. Sensitivity (the negative control of the harness itself): scrambling results that
WERE available must move some features, otherwise the invariance test proves nothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import AsOfCfg
from ..data.asof import LeakageError
from .availability import PHASE1_RULE, ScoreRule, game_availability
from .config import Phase2Cfg
from .pit import FeatureFrame, build_frame, make_context

SCORE_COLS = ["home_score", "away_score"]
STATS_ONLY_COLS = ["roof", "temp", "wind", "overtime"]   # recorded facts that follow the stats tier


def _scramble(dg: pd.DataFrame, rows: np.ndarray, cols: list[str], seed: int) -> pd.DataFrame:
    out = dg.copy()
    if len(rows) < 2:
        return out
    perm = np.random.default_rng(seed).permutation(rows)
    present = [c for c in cols if c in out.columns]
    out.loc[out.index[rows], present] = dg.loc[dg.index[perm], present].to_numpy()
    return out


def scramble_results(dim_game: pd.DataFrame, p2: Phase2Cfg, T: pd.Timestamp, *, available: bool, seed: int = 0,
                     rule: ScoreRule = PHASE1_RULE) -> pd.DataFrame:
    """Scramble results whose availability is >= T (available=False) or < T (available=True), per tier."""
    dg = dim_game.reset_index(drop=True)
    av = game_availability(dg, rule, p2)
    played = dg["is_played"].fillna(False).astype(bool).to_numpy()
    s_mask = (av["score_available_at"] < T) if available else (av["score_available_at"] >= T)
    t_mask = (av["stats_available_at"] < T) if available else (av["stats_available_at"] >= T)
    # unplayed games have no result to scramble; the target's own result is in the "not yet available" set
    out = _scramble(dg, np.flatnonzero(played & s_mask.fillna(False).to_numpy()), SCORE_COLS, seed)
    return _scramble(out, np.flatnonzero(played & t_mask.fillna(False).to_numpy()), STATS_ONLY_COLS, seed + 1)


def scramble_team_game(team_game: pd.DataFrame, dim_game: pd.DataFrame, p2: Phase2Cfg, T: pd.Timestamp, *, available: bool,
                       seed: int = 0, rule: ScoreRule = PHASE1_RULE) -> pd.DataFrame:
    """Permute the statistic columns (off_*/def_*) among team-game rows whose game's stats tier is >= T (available=False)
    or < T (available=True). Identity/schedule columns stay put, because those are known before the game."""
    av = game_availability(dim_game.reset_index(drop=True), rule, p2).set_index("game_id")["stats_available_at"]
    t = team_game.reset_index(drop=True)
    when = t["game_id"].map(av)
    mask = (when < T) if available else (when >= T)
    rows = np.flatnonzero(mask.fillna(False).to_numpy())
    cols = [c for c in t.columns if c.startswith(("off_", "def_"))]
    return _scramble(t, rows, cols, seed + 2)


def scramble_qb_game(qb_game: pd.DataFrame, dim_game: pd.DataFrame, p2: Phase2Cfg, T: pd.Timestamp, *, available: bool, seed: int = 0,
                     rule: ScoreRule = PHASE1_RULE) -> pd.DataFrame:
    """Permute who played and every statistic among quarterback rows whose game's stats tier is >= T (available=False) or < T
    (available=True). Starters are permuted among starter rows and relievers among reliever rows, so every team-game keeps exactly one
    starter row (the data guarantee `labels.actual_starters` enforces); only the game_id/team/season/week keys and the flag stay put."""
    av = game_availability(dim_game.reset_index(drop=True), rule, p2).set_index("game_id")["stats_available_at"]
    q = qb_game.reset_index(drop=True)
    when = q["game_id"].map(av)
    mask = ((when < T) if available else (when >= T)).fillna(False).to_numpy()
    keys = {"game_id", "team", "season", "week", "started"}
    cols = [c for c in q.columns if c not in keys]
    flag = q["started"].fillna(False).astype(bool).to_numpy()
    out = _scramble(q, np.flatnonzero(mask & flag), cols, seed + 3)
    return _scramble(out, np.flatnonzero(mask & ~flag), cols, seed + 5)


def scramble_injuries(injuries: tuple, T: pd.Timestamp, *, available: bool, seed: int = 0) -> tuple:
    """Permute the report content among injury rows known at/after T (available=False) or before T (available=True)."""
    status, rows = injuries
    r = rows.reset_index(drop=True)
    mask = (r["known_at"] < T) if available else (r["known_at"] >= T)
    cols = [c for c in ("gsis_id", "position_group", "report_status", "practice_status") if c in r.columns]
    return status, _scramble(r, np.flatnonzero(mask.to_numpy()), cols, seed + 4)


def _frame(dg, groups, cutoff, p2, asof, rule, team_game=None, qb_game=None, injuries=None) -> FeatureFrame:
    return build_frame(make_context(dg, cutoff, p2, asof, rule, team_game=team_game, qb_game=qb_game, injuries=injuries), groups)


def _compare(a: pd.DataFrame, b: pd.DataFrame, cols: list[str], label: str, T) -> list[str]:
    bad = []
    for c in cols:
        x, y = a[c].to_numpy(dtype="float64", na_value=np.nan), b[c].to_numpy(dtype="float64", na_value=np.nan)
        if not np.allclose(x, y, rtol=1e-9, atol=1e-12, equal_nan=True):
            bad.append(c)
    return bad


def assert_pit_invariance(dim_game, groups, cutoff, p2: Phase2Cfg, asof: AsOfCfg, T, *, rule: ScoreRule = PHASE1_RULE,
                          seed: int = 0, team_game: pd.DataFrame | None = None, qb_game: pd.DataFrame | None = None,
                          injuries: tuple | None = None) -> int:
    """Raise LeakageError if features of games with cutoff <= T depend on results unavailable at T. Returns rows checked.
    With team_game / qb_game / injuries, the statistics, starters and reports not yet available at T are scrambled as well."""
    T = pd.Timestamp(T)
    base = _frame(dim_game, groups, cutoff, p2, asof, rule, team_game, qb_game, injuries)
    tg = None if team_game is None else scramble_team_game(team_game, dim_game, p2, T, available=False, seed=seed, rule=rule)
    qg = None if qb_game is None else scramble_qb_game(qb_game, dim_game, p2, T, available=False, seed=seed, rule=rule)
    inj = None if injuries is None else scramble_injuries(injuries, T, available=False, seed=seed)
    pert = _frame(scramble_results(dim_game, p2, T, available=False, seed=seed, rule=rule), groups, cutoff, p2, asof, rule, tg, qg, inj)
    rows = (base.df["cutoff_utc"] <= T).to_numpy()
    if not rows.any():
        raise ValueError("no game has a cutoff on or before T")
    bad = _compare(base.df[rows], pert.df[rows], base.feature_columns, "invariance", T)
    if bad:
        raise LeakageError(f"features moved when results unavailable at {T} were scrambled: {bad}")
    return int(rows.sum())


def assert_replay_invariance(dim_game, groups, cutoff, p2: Phase2Cfg, asof: AsOfCfg, T, *, rule: ScoreRule = PHASE1_RULE,
                             team_game: pd.DataFrame | None = None, qb_game: pd.DataFrame | None = None, injuries: tuple | None = None) -> int:
    """Features of games whose cutoff is < T must be identical when every game kicking off at/after T is deleted."""
    T = pd.Timestamp(T)
    base = _frame(dim_game, groups, cutoff, p2, asof, rule, team_game, qb_game, injuries)
    cut = dim_game[dim_game["kickoff_utc"] < T]
    keep = cut["game_id"]
    tg = None if team_game is None else team_game[team_game["game_id"].isin(keep)]
    qg = None if qb_game is None else qb_game[qb_game["game_id"].isin(keep)]
    inj = None if injuries is None else (injuries[0][injuries[0]["game_id"].isin(keep)], injuries[1][injuries[1]["game_id"].isin(keep)])
    trunc = _frame(cut, groups, cutoff, p2, asof, rule, tg, qg, inj)
    ids = base.df.loc[base.df["cutoff_utc"] < T, "game_id"]
    ids = ids[ids.isin(trunc.df["game_id"])]
    a = base.df.set_index("game_id").loc[ids].reset_index()
    b = trunc.df.set_index("game_id").loc[ids].reset_index()
    bad = _compare(a, b, base.feature_columns, "replay", T)
    if bad:
        raise LeakageError(f"features changed when games after {T} were deleted: {bad}")
    return int(len(ids))


def assert_harness_is_sensitive(dim_game, groups, cutoff, p2: Phase2Cfg, asof: AsOfCfg, T, *, rule: ScoreRule = PHASE1_RULE,
                                seed: int = 0, team_game: pd.DataFrame | None = None, qb_game: pd.DataFrame | None = None,
                                injuries: tuple | None = None) -> list[str]:
    """Negative control: scrambling results that WERE available must move features of some game with cutoff >= T."""
    T = pd.Timestamp(T)
    base = _frame(dim_game, groups, cutoff, p2, asof, rule, team_game, qb_game, injuries)
    tg = None if team_game is None else scramble_team_game(team_game, dim_game, p2, T, available=True, seed=seed, rule=rule)
    qg = None if qb_game is None else scramble_qb_game(qb_game, dim_game, p2, T, available=True, seed=seed, rule=rule)
    inj = None if injuries is None else scramble_injuries(injuries, T, available=True, seed=seed)
    pert = _frame(scramble_results(dim_game, p2, T, available=True, seed=seed, rule=rule), groups, cutoff, p2, asof, rule, tg, qg, inj)
    rows = (base.df["cutoff_utc"] >= T).to_numpy()
    moved = _compare(base.df[rows], pert.df[rows], base.feature_columns, "sensitivity", T)
    if not moved:
        raise AssertionError("scrambling available results moved no feature: the invariance test would pass vacuously")
    return moved
