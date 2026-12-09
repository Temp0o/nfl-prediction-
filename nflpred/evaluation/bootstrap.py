"""Cluster bootstrap for any metric that is a mean of per-game values.

Games in the same week share conditions, so we resample whole (season, week) clusters, not single games.
This keeps confidence intervals honest. All results are deterministic for a given seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _codes(groups) -> np.ndarray:
    return pd.factorize(pd.Series(np.asarray(groups)).astype(str))[0]


def bootstrap_means(values, groups, n_boot: int, seed: int) -> np.ndarray:
    """Distribution of the mean of `values` under cluster resampling."""
    v = np.asarray(values, dtype=float)
    codes = _codes(groups)
    g = codes.max() + 1
    sums = np.bincount(codes, weights=v, minlength=g)
    counts = np.bincount(codes, minlength=g).astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    chunk = 500
    for start in range(0, n_boot, chunk):
        k = min(chunk, n_boot - start)
        idx = rng.integers(0, g, size=(k, g))
        out[start:start + k] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return out


def mean_ci(values, groups, *, n_boot: int, level: float, seed: int) -> dict:
    """Mean and percentile CI of per-game `values`. For a paired comparison pass per-game differences."""
    v = np.asarray(values, dtype=float)
    boots = bootstrap_means(v, groups, n_boot, seed)
    a = (1 - level) / 2
    lo, hi = np.quantile(boots, [a, 1 - a])
    return {"value": float(v.mean()), "ci_low": float(lo), "ci_high": float(hi), "level": level}
