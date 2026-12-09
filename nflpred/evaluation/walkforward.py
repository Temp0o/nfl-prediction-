"""Walk-forward engine: to predict season S, train only on seasons < S, then predict S blind."""
from __future__ import annotations

from typing import Callable

import pandas as pd

from ..models.base import ModelSpec
from .splits import ScoredSeasons, SplitError, _TOKEN


def no_ties(df: pd.DataFrame) -> pd.Series:
    return df["tie"] == 0


def walk_forward(df: pd.DataFrame, spec: ModelSpec, scored: ScoredSeasons, *, target: str = "home_win",
                 row_filter: Callable[[pd.DataFrame], pd.Series] | None = no_ties) -> pd.DataFrame:
    """Predict P(target=1) for every game in each scored season. Row order follows the input frame."""
    if not isinstance(scored, ScoredSeasons) or scored._token is not _TOKEN:
        raise TypeError("seasons must be authorised via Splits.authorize(); plain lists are rejected "
                        "so the lockbox guard cannot be bypassed")
    d = df if row_filter is None else df[row_filter(df)]
    feats = list(spec.features)
    parts = []
    for s in scored.seasons:
        train = d[d["season"] < s]
        test = d[d["season"] == s]
        if train.empty or test.empty:
            raise SplitError(f"season {s}: need both prior-season training data and games to score")
        model = spec.build()
        model.fit(train[feats], train[target])
        parts.append(pd.DataFrame({
            "game_id": test["game_id"].to_numpy(), "season": s, "week": test["week"].to_numpy(),
            "y": test[target].to_numpy(), "p": model.predict_proba(test[feats])[:, 1]}))
    return pd.concat(parts, ignore_index=True)
