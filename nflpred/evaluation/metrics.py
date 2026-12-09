"""Per-game losses (so any statistic can be bootstrapped or compared pairwise) and summary metrics.

Definitions match scikit-learn's: log loss on probabilities clipped to [1e-4, 1-1e-4] (as the original
v0 backtest did), Brier = mean squared error of the probability, accuracy = (p > 0.5) matches outcome.
"""
from __future__ import annotations

import numpy as np

CLIP = 1e-4


def logloss_per_game(y, p) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), CLIP, 1 - CLIP)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier_per_game(y, p) -> np.ndarray:
    return (np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2


def correct_per_game(y, p) -> np.ndarray:
    return ((np.asarray(p, dtype=float) > 0.5).astype(int) == np.asarray(y).astype(int)).astype(float)


def reliability_table(y, p, bins: int = 10) -> list[dict]:
    """Equal-width probability bins: how often did the favourite-side events actually happen?"""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append({"bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int(m.sum()),
                         "mean_p": float(p[m].mean()), "frac_positive": float(y[m].mean())})
    return rows


def expected_calibration_error(y, p, bins: int = 10) -> float:
    n = len(np.asarray(y))
    return float(sum(r["n"] / n * abs(r["mean_p"] - r["frac_positive"]) for r in reliability_table(y, p, bins)))


def rmse(y, yhat) -> float:
    d = np.asarray(y, dtype=float) - np.asarray(yhat, dtype=float)
    return float(np.sqrt(np.mean(d ** 2)))


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y, dtype=float) - np.asarray(yhat, dtype=float))))
