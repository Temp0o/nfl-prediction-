"""Calibration beyond the reliability table: logistic calibration slope/intercept, and Gaussian forecast scores.

Calibration slope: regress the outcome on logit(p). 1 means well calibrated; <1 over-confident (predictions too extreme),
>1 under-confident. The intercept is the calibration-in-the-large offset at slope 0 of the logit.
"""
from __future__ import annotations

import math

import numpy as np

from .metrics import CLIP

_ERF = np.vectorize(math.erf, otypes=[float])


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def calibration_slope_intercept(y, p, *, iters: int = 50) -> dict:
    """Unpenalised logistic fit y ~ a + b*logit(p) by Newton iterations. NaN when the fit does not converge
    (e.g. perfect separation or a constant prediction)."""
    y = np.asarray(y, dtype=float)
    x = _logit(p)
    if len(y) < 10 or np.ptp(x) < 1e-9:
        return {"slope": float("nan"), "intercept": float("nan")}
    X = np.column_stack([np.ones_like(x), x])
    beta = np.array([0.0, 1.0])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-X @ beta))
        w = np.clip(mu * (1 - mu), 1e-9, None)
        grad = X.T @ (y - mu)
        hess = X.T @ (X * w[:, None])
        try:
            step = np.linalg.solve(hess + 1e-10 * np.eye(2), grad)
        except np.linalg.LinAlgError:
            return {"slope": float("nan"), "intercept": float("nan")}
        beta = beta + step
        if np.abs(step).max() < 1e-10:
            return {"slope": float(beta[1]), "intercept": float(beta[0])}
    return {"slope": float("nan"), "intercept": float("nan")}


def calibration_slope_ci(y, p, groups, *, n_boot: int, level: float, seed: int) -> dict:
    """Cluster-bootstrap interval for the calibration slope (clusters resampled whole, like every other interval here)."""
    import pandas as pd
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    codes, _ = pd.factorize(pd.Series(np.asarray(groups)).astype(str))
    members = [np.flatnonzero(codes == c) for c in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    slopes = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        slopes[b] = calibration_slope_intercept(y[idx], p[idx])["slope"]
    slopes = slopes[~np.isnan(slopes)]
    a = (1 - level) / 2
    est = calibration_slope_intercept(y, p)
    return {**est, "slope_ci_low": float(np.quantile(slopes, a)), "slope_ci_high": float(np.quantile(slopes, 1 - a)), "level": level}


# ------------------------------------------------------------------ Gaussian forecasts (margin / total)
def _phi(z):
    return np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def _Phi(z):
    return 0.5 * (1 + _ERF(np.asarray(z, dtype=float) / math.sqrt(2)))


def gaussian_nll_per_game(y, mu, sigma) -> np.ndarray:
    """Negative log-likelihood of y under N(mu, sigma^2); lower is better."""
    y, mu, sigma = (np.asarray(a, dtype=float) for a in (y, mu, sigma))
    return 0.5 * np.log(2 * math.pi * sigma ** 2) + (y - mu) ** 2 / (2 * sigma ** 2)


def gaussian_crps_per_game(y, mu, sigma) -> np.ndarray:
    """Closed-form CRPS of N(mu, sigma^2) at y; lower is better, in the units of y."""
    y, mu, sigma = (np.asarray(a, dtype=float) for a in (y, mu, sigma))
    z = (y - mu) / sigma
    return sigma * (z * (2 * _Phi(z) - 1) + 2 * _phi(z) - 1 / math.sqrt(math.pi))


def interval_coverage(y, mu, sigma, levels=(0.5, 0.8, 0.95)) -> dict:
    """Empirical share of outcomes inside the central Gaussian interval of each nominal level."""
    y, mu, sigma = (np.asarray(a, dtype=float) for a in (y, mu, sigma))
    out = {}
    for lv in levels:
        z = _norm_ppf(0.5 + lv / 2)
        out[str(lv)] = float(np.mean(np.abs(y - mu) <= z * sigma))
    return out


def _norm_ppf(q: float) -> float:
    """Inverse normal CDF by bisection on erf (no scipy)."""
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def normal_cdf(z) -> np.ndarray:
    return _Phi(z)
