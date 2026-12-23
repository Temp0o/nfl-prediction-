"""The proposed "QB+" challenger: B0 + F1 + F9, the depth-chart starter override, and a recency-weighted home-advantage intercept.

PROPOSAL ONLY. Not registered, not served, never scored: registering it is the owner's decision (docs/OWNER_DECISIONS.md, E4), and it would be judged
only on games after registration. Every setting is fixed in docs/research/STATS_MEMO_ROUND3_2026-12-16.md without looking at any outcome.

The memo's intercept offset is for the classifier only. The margin head is left as C1's: it says nothing about one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import pit
from ..features.qb_chart import apply_override
from . import game_model as G

NAME = "QBplus"                          # spec() and its hash equal C1's: what differs is the input override and the intercept, so hash those too
GROUPS = ("elo", "context", "score_ridge", "qb_expected_value")
HALF_LIFE_SEASONS = 4.0                  # chosen to minimise regret over home-advantage scenarios, using no outcomes (q3_hfa.py)


def spec() -> G.LadderSpec:
    return G.with_groups("score_ridge", "qb_expected_value")


def build_frame(ctx: pit.BuildContext, depth_rows: pd.DataFrame | None) -> pit.FeatureFrame:
    """C1's frame; with `depth_rows`, QB+'s frame (the override changes only the F9 column)."""
    if depth_rows is not None:
        apply_override(ctx, depth_rows)
    return pit.build_frame(ctx, list(GROUPS))


def _season_weights(season, target_season: int, half_life: float) -> np.ndarray:
    age = (int(target_season) - 1) - np.asarray(season, dtype="float64")
    if (age < 0).any():
        raise ValueError("a training row is from the target season or later")
    return np.power(2.0, -age / float(half_life))


def recency_intercept(logit, y, season, target_season: int, half_life: float = HALF_LIFE_SEASONS) -> float:
    """The correction b added to every logit: coefficients stay as fitted with equal weights, only the intercept is refitted with recent seasons
    counting more. b solves sum(w * (y - expit(logit + b))) = 0."""
    logit, y = np.asarray(logit, dtype="float64"), np.asarray(y, dtype="float64")
    w = _season_weights(season, target_season, half_life)
    if not (np.isfinite(logit).all() and np.isin(y, (0.0, 1.0)).all()):
        raise ValueError("logits must be finite and outcomes 0 or 1")
    if not 0 < float(np.sum(w * y)) < float(np.sum(w)):
        raise ValueError("the weighted outcomes are all the same: no finite intercept")
    b = 0.0
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-(logit + b)))
        step = float(np.sum(w * (y - p)) / np.sum(w * p * (1 - p)))
        b += step
        if abs(step) < 1e-12:
            return b
    raise ValueError("the intercept did not converge")


def disagreement(p_base, p_new) -> float:
    """sigma = sqrt(mean(p(1-p) * (logit(p_new) - logit(p_base))^2)): how far one model's probabilities move from another's. No outcomes."""
    a, b = np.asarray(p_base, dtype="float64"), np.asarray(p_new, dtype="float64")
    if len(a) == 0 or a.shape != b.shape or not ((a > 0) & (a < 1) & (b > 0) & (b < 1)).all():
        raise ValueError("need two equal-length sets of probabilities strictly between 0 and 1")
    d = np.log(b / (1 - b)) - np.log(a / (1 - a))
    return float(np.sqrt(np.mean(a * (1 - a) * d * d)))
