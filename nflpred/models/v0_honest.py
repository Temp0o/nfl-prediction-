"""v0-honest (decision D4): the frozen v0 pipeline fed EXPECTED starters instead of ACTUAL starters.

v0's quarterback features (`qb_diff`, `qb_exp_diff`, `elo_qb_diff`, `home_qb_changed`, `away_qb_changed`) are computed from
the name of the quarterback who actually started the game, which nobody knows at either cutoff. v0-honest runs the very
same functions from `src/features.py`, unmodified and imported from their file, with the carry-forward expected starter
(the quarterback who started the team's previous game) in place of the actual starter. Everything else in the frame is
v0's own, so the only difference between v0 and v0-honest is starter information. The honest `*_qb_changed` flag at game g
is v0's flag of the team's PREVIOUS game ("the starter changed one game ago"): that is known at the cutoff, whereas v0's own
flag ("the starter changes in THIS game") carried oracle information.

Nothing under `src/`, the v0 specification module or any v0 result is touched. The legacy module is loaded from its file
inside `warnings.catch_warnings()` because it sets a global warnings filter on import.
"""
from __future__ import annotations

import importlib.util
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd

from ..config import REPO_ROOT
from . import baseline_v0 as v0
from .base import ModelSpec

QB_COLUMNS = ["qb_home", "qb_away", "qb_diff", "qb_exp_diff", "elo_qb_diff", "home_qb_changed", "away_qb_changed"]
NAME_COLUMNS = ["game_id", "gameday", "home_team", "away_team", "home_qb_name", "away_qb_name",
                "elo_home", "elo_away", "elo_diff", "neutral_site", "home_score", "away_score"]


@lru_cache(maxsize=1)
def legacy_features():
    """The frozen v0 feature module (src/features.py), loaded read-only from its file."""
    path = REPO_ROOT / "src" / "features.py"
    with warnings.catch_warnings():
        spec = importlib.util.spec_from_file_location("legacy_v0_features", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def expected_starters(frame: pd.DataFrame) -> pd.DataFrame:
    """Carry-forward expected starter: the name of the quarterback who started the team's previous game (NaN for a team's first game).

    Uses only earlier games' starters, i.e. results already available at the final cutoff of this game, in the same
    (gameday, game_id) order that v0 itself uses."""
    long = pd.concat([
        frame[["game_id", "gameday", "home_team", "home_qb_name"]].set_axis(["game_id", "gameday", "team", "qb"], axis=1).assign(side="home"),
        frame[["game_id", "gameday", "away_team", "away_qb_name"]].set_axis(["game_id", "gameday", "team", "qb"], axis=1).assign(side="away"),
    ]).sort_values(["team", "gameday", "game_id"], kind="stable")
    long["expected"] = long.groupby("team", sort=False)["qb"].shift(1)
    out = pd.DataFrame(index=frame["game_id"].to_numpy())
    for side in ("home", "away"):
        out[f"{side}_expected_qb"] = long[long["side"] == side].set_index("game_id")["expected"].reindex(frame["game_id"].to_numpy()).to_numpy()
    return out


def _run_pipeline(frame: pd.DataFrame, home_names, away_names) -> pd.DataFrame:
    leg = legacy_features()
    g = frame[NAME_COLUMNS].copy()
    g["home_qb_name"], g["away_qb_name"] = home_names, away_names
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = leg.add_qb_rating(g)
        g = leg.add_qb_change(g)
    return g[QB_COLUMNS]


def replicate_v0(frame: pd.DataFrame) -> pd.DataFrame:
    """Run the frozen functions with the ACTUAL names: must reproduce the frame's own QB columns (the harness check)."""
    return _run_pipeline(frame, frame["home_qb_name"].to_numpy(), frame["away_qb_name"].to_numpy())


def honest_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """The v0 frame with its quarterback columns recomputed from expected starters. Row order and all other columns are v0's."""
    frame = frame.sort_values(["gameday", "game_id"], kind="stable").reset_index(drop=True)
    exp = expected_starters(frame)
    qb = _run_pipeline(frame, exp["home_expected_qb"].to_numpy(), exp["away_expected_qb"].to_numpy())
    out = frame.copy()
    for c in QB_COLUMNS:
        out[c] = qb[c].to_numpy()
    out["home_expected_qb"], out["away_expected_qb"] = exp["home_expected_qb"].to_numpy(), exp["away_expected_qb"].to_numpy()
    return out


def honest_specs(columns) -> dict[str, ModelSpec]:
    """v0's own feature sets and logistic regression, renamed: 'v0honest_elo_logreg' and 'v0honest_elo+qb_logreg'."""
    fs = v0.feature_sets(columns)
    return {f"v0honest_{k}_logreg": ModelSpec(name=f"v0honest_{k}_logreg", version="v0-honest", features=tuple(fs[k]),
                                              factory=v0.ESTIMATORS["logreg"],
                                              description=f"v0 feature set '{k}' with carry-forward expected starters instead of actual starters")
            for k in ("elo", "elo+qb")}
