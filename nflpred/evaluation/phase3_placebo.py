"""Shuffled-outcome placebos for the totals and score models (docs/PHASE3_PLAN.md sections 7.1 and 13).

Phase 2's placebo shuffled only the margin. For totals and scores the (home score, away score) PAIR of each game is permuted among the games of the SAME season
(seed derived from (seed, season, sorted game ids), so frames with different row orders but the same games agree), so the margin and the total move together and
every game's outcome is still a real NFL result of that season. Features and ratings are untouched: they describe the real game, the label belongs to another game,
so a model that has genuine skill must lose it, and one that "scores well" on the placebo has a leak or a bug."""
from __future__ import annotations

import numpy as np
import pandas as pd


def permute_score_pairs(df: pd.DataFrame, seed: int = 20261214) -> pd.DataFrame:
    """`df` needs game_id, season, home_score, away_score. Returns a copy with the pairs permuted within each season and margin, total, home_win, tie recomputed."""
    out = df.copy()
    for season, idx in out.groupby("season").groups.items():
        idx = np.asarray(idx)
        order = idx[np.argsort(out.loc[idx, "game_id"].to_numpy(), kind="stable")]
        perm = np.random.default_rng([seed, int(season)]).permutation(len(order))
        out.loc[order, "home_score"] = out.loc[order, "home_score"].to_numpy()[perm]
        out.loc[order, "away_score"] = out.loc[order, "away_score"].to_numpy()[perm]
    out["margin"] = out["home_score"] - out["away_score"]
    out["total"] = out["home_score"] + out["away_score"]
    out["home_win"] = (out["margin"] > 0).astype("float64")
    out["tie"] = (out["margin"] == 0).astype("float64")
    return out
