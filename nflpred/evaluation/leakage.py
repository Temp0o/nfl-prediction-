"""Leakage tests that work on ANY feature pipeline.

`assert_no_lookahead` takes a function frame -> features and proves, by experiment, that a game's features
do not depend on results from that game or later:
  * shuffle test: scramble every outcome from cutoff date D onward; features for games on/before D must not move.
  * replay test: delete everything after D and mask D's own outcomes; features for games on/before D must match
    the full-data run exactly.
A pipeline that peeks (even slightly) fails. Its negative control lives in tests/.
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from ..data.asof import LeakageError


def assert_no_outcome_features(feature_names: Iterable[str], outcome_cols: Iterable[str]) -> None:
    bad = sorted(set(feature_names) & set(outcome_cols))
    if bad:
        raise LeakageError(f"features include post-game outcome columns: {bad}")


def _shuffled(frame: pd.DataFrame, cutoff, outcome_cols: Sequence[str], date_col: str, seed: int) -> pd.DataFrame:
    out = frame.copy()
    rows = np.flatnonzero((out[date_col] >= cutoff).to_numpy())
    perm = np.random.default_rng(seed).permutation(rows)
    cols = list(outcome_cols)
    out.iloc[rows, [out.columns.get_loc(c) for c in cols]] = frame.iloc[perm][cols].to_numpy()
    return out


def _replayed(frame: pd.DataFrame, cutoff, outcome_cols: Sequence[str], date_col: str) -> pd.DataFrame:
    out = frame[frame[date_col] <= cutoff].copy()
    out.loc[out[date_col] == cutoff, list(outcome_cols)] = np.nan
    return out


def _compare(base: pd.DataFrame, other: pd.DataFrame, ids, cols, rtol: float, label: str, cutoff) -> None:
    a = base.set_index("game_id").loc[ids, cols]
    b = other.set_index("game_id").loc[ids, cols]
    bad = []
    for c in cols:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if np.issubdtype(x.dtype, np.number) and np.issubdtype(y.dtype, np.number):
            same = np.isclose(x.astype(float), y.astype(float), rtol=rtol, atol=1e-12, equal_nan=True)
        else:
            same = (pd.isna(x) & pd.isna(y)) | (x == y)
        if not same.all():
            bad.append(c)
    if bad:
        raise LeakageError(f"{label} test failed at cutoff {pd.Timestamp(cutoff).date()}: features changed when "
                           f"future outcomes changed -> look-ahead in {bad[:8]}{'...' if len(bad) > 8 else ''}")


def assert_no_lookahead(feature_fn: Callable[[pd.DataFrame], pd.DataFrame], frame: pd.DataFrame, *,
                        cutoffs: Sequence, outcome_cols: Sequence[str], date_col: str = "gameday",
                        feature_cols: Sequence[str] | None = None, seed: int = 0, rtol: float = 1e-9) -> None:
    """feature_fn must return one row per game with a 'game_id' column plus feature columns."""
    base = feature_fn(frame)
    cols = list(feature_cols) if feature_cols is not None else \
        [c for c in base.columns if c != "game_id" and c not in set(outcome_cols)]
    if not cols:
        raise ValueError("no feature columns to test")
    for cutoff in cutoffs:
        cutoff = pd.Timestamp(cutoff)
        ids = frame.loc[frame[date_col] <= cutoff, "game_id"].to_numpy()
        _compare(base, feature_fn(_shuffled(frame, cutoff, outcome_cols, date_col, seed)), ids, cols, rtol,
                 "shuffle", cutoff)
        _compare(base, feature_fn(_replayed(frame, cutoff, outcome_cols, date_col)), ids, cols, rtol,
                 "replay", cutoff)
