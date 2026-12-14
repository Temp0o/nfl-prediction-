"""Scores for the joint predictive distribution (docs/PHASE3_PLAN.md sections 6.2-6.4 and 7.1): CRPS, the energy score, the interval score, coverage,
PIT, and the residual-dependence diagnostics. Everything returns PER-GAME values wherever a per-game value exists, so any statistic can be bootstrapped by
(season, week) cluster and compared pairwise on identical game sets.

Estimators (declared in config/phase3.toml before any scoring):
  * CRPS of the empirical family: exact V-statistic, mean|X - y| - 0.5 mean|X - X'|, by the sorted-sample form (O(n log n)); of the Gaussian family: closed form.
  * Energy score  ES(F, y) = E||X - y|| - 0.5 E||X - X'||  with the Euclidean norm in points on (M, T).
        empirical family: exact V-statistics over the pool (the pool IS the forecast distribution);
        Gaussian family : E||X - y|| as the mean over fixed common-random-number draws that are ANTITHETIC and WHITENED (their sample mean and covariance equal the
                          family's exactly, so the first two moments carry no Monte Carlo error), and E||X - X'|| EXACTLY: X - X' ~ N(0, 2 Sigma), and for a two-dimensional
                          normal E||N(0, A)|| = sqrt(pi/2) * mean over theta of sqrt(l1 cos^2 + l2 sin^2) (polar form, l = the eigenvalues of A), integrated by the periodic
                          trapezoid rule, which converges geometrically. The pair term is computed once per distribution.
  The previous estimator (plain draws; unbiased U-statistic pair term) had a pair-term standard deviation of 0.45% of the score, enough to matter against the 1%
  adoption threshold. A V-statistic pair term over draws is biased DOWNWARD by the diagonal zeros, which biases the score UPWARD: the exact
  term has no such bias.

No function here reads a file, a clock or a market column. Observed values are passed in by the caller, which is responsible for only ever passing scored seasons.
"""
from __future__ import annotations

import math

import numpy as np

from ..models import joint as J
from .calibration import gaussian_crps_per_game

CHUNK_ELEMENTS = 4_000_000


# ------------------------------------------------------------------ CRPS
def _sorted_abs_dev_mean(sorted_r: np.ndarray, prefix: np.ndarray, e: np.ndarray) -> np.ndarray:
    """mean_j |r_j - e_i| for every e_i, from the sorted sample and its prefix sums."""
    n = len(sorted_r)
    k = np.searchsorted(sorted_r, e, side="right")
    below = e * k - prefix[k]
    above = (prefix[n] - prefix[k]) - e * (n - k)
    return (below + above) / n


def _mean_pair_abs(sorted_r: np.ndarray) -> float:
    """mean over ALL ordered pairs (j, k) of |r_j - r_k| (V-statistic, zeros on the diagonal included), by the sorted form."""
    n = len(sorted_r)
    i = np.arange(1, n + 1)
    return float(2.0 * np.sum((2 * i - n - 1) * sorted_r) / (n * n))


def crps_empirical(center, sorted_pool: np.ndarray, y) -> np.ndarray:
    """Per-game CRPS of the forecast distribution center_i + (sorted_pool values) at the observation y_i."""
    r = np.asarray(sorted_pool, dtype=float)
    prefix = np.concatenate([[0.0], np.cumsum(r)])
    e = np.asarray(y, dtype=float) - np.asarray(center, dtype=float)
    return _sorted_abs_dev_mean(r, prefix, e) - 0.5 * _mean_pair_abs(r)


def crps_marginal(dist: J.GamePredictiveDistribution, which: str, y) -> np.ndarray:
    """Per-game CRPS of one marginal (margin, total, home, away) of a predictive distribution, family-specific."""
    y = np.asarray(y, dtype=float)
    fam = dist.family
    if isinstance(fam, J.GaussianFamily):
        w = np.asarray(J.WEIGHTS[which])
        mu = dist.center(which) + float(w @ fam.mean)
        sd = float(math.sqrt(w @ fam.cov @ w))
        return gaussian_crps_per_game(y, mu, np.full(len(y), sd))
    return crps_empirical(dist.center(which), np.sort(fam.pool.combo(which)), y)


# ------------------------------------------------------------------ energy score
def _norm_means(R: np.ndarray, e: np.ndarray) -> np.ndarray:
    """mean_k ||R_k - e_i|| for every row e_i of e (chunked so the work array stays small)."""
    out = np.empty(len(e))
    step = max(1, CHUNK_ELEMENTS // max(len(R), 1))
    for s in range(0, len(e), step):
        d = e[s:s + step, None, :] - R[None, :, :]
        out[s:s + step] = np.sqrt((d * d).sum(axis=2)).mean(axis=1)
    return out


def mean_pairwise_norm(R: np.ndarray, *, unbiased: bool) -> float:
    """E||X - X'|| over pairs of the sample R (K, 2): V-statistic (all K^2 ordered pairs) or the unbiased U-statistic (i != j)."""
    K = len(R)
    total = 0.0
    step = max(1, CHUNK_ELEMENTS // K)
    for s in range(0, K, step):
        d = R[s:s + step, None, :] - R[None, :, :]
        total += float(np.sqrt((d * d).sum(axis=2)).sum())
    return total / (K * (K - 1)) if unbiased else total / (K * K)


_THETA = 4096


def gaussian_pair_term(cov: np.ndarray) -> float:
    """E||X - X'|| for X, X' independent N(., cov) in two dimensions, exactly (to quadrature error): sqrt(pi/2) * mean_theta sqrt(l1 cos^2 + l2 sin^2), l = eigenvalues of 2 cov."""
    lam = np.linalg.eigvalsh(2.0 * np.asarray(cov, dtype=float))
    if not np.all(lam > 0):
        raise ValueError("the covariance must be positive definite")
    th = np.arange(_THETA) * (2.0 * math.pi / _THETA)
    return float(math.sqrt(math.pi / 2.0) * np.sqrt(lam[0] * np.cos(th) ** 2 + lam[1] * np.sin(th) ** 2).mean())


def whitened_draws(draws: int, seed: int) -> np.ndarray:
    """Standard-normal draws (draws, 2), antithetic (z and -z) and whitened so that their sample mean is exactly 0 and their sample covariance exactly the identity."""
    half = draws // 2
    z = np.random.default_rng(seed).standard_normal((half, 2))
    z = np.concatenate([z, -z])
    chol = np.linalg.cholesky(z.T @ z / len(z))
    return np.linalg.solve(chol, z.T).T


class EnergyScorer:
    """Per-distribution energy scorer. Build once per (family, pool); call `per_game` for every season's games with the same scorer, so the pair term is computed once.

    Gaussian: R = location + chol(cov) Z with Z the fixed antithetic, whitened common-random-number draws; pair term = the exact two-dimensional value.
    Empirical: R = the pool's pairs; pair term = exact V-statistic."""

    def __init__(self, family: J.Family, *, draws: int = 64000, seed: int = 20261214):
        self.family = family
        if isinstance(family, J.GaussianFamily):
            self.R = family.mean + whitened_draws(draws, seed) @ np.linalg.cholesky(family.cov).T
            self.pair = gaussian_pair_term(family.cov)
        else:
            self.R = np.stack([family.pool.r_m, family.pool.r_t], axis=1)
            self.pair = mean_pairwise_norm(self.R, unbiased=False)

    def per_game(self, mu_m, mu_t, m_obs, t_obs) -> np.ndarray:
        e = np.stack([np.asarray(m_obs, dtype=float) - np.asarray(mu_m, dtype=float), np.asarray(t_obs, dtype=float) - np.asarray(mu_t, dtype=float)], axis=1)
        return _norm_means(self.R, e) - 0.5 * self.pair


def energy_score_per_game(dist: J.GamePredictiveDistribution, m_obs, t_obs, *, draws: int = 64000, seed: int = 20261214) -> np.ndarray:
    return EnergyScorer(dist.family, draws=draws, seed=seed).per_game(dist.mu_m, dist.mu_t, m_obs, t_obs)


def independent_comparator(family: J.Family) -> J.Family:
    """The independent-marginals comparator of gate J3 and the dependence study: the same marginal spreads and locations, residual correlation set to zero
    (Gaussian), or the pool's two residual columns shuffled independently of each other (empirical; fixed permutation, so the marginals are exactly preserved)."""
    if isinstance(family, J.GaussianFamily):
        return J.GaussianFamily(family.mean, np.diag(np.diag(family.cov)))
    pool = family.pool
    perm = np.random.default_rng(20261214).permutation(pool.n)
    return J.EmpiricalFamily(J.ResidualPool(pool.r_m, pool.r_t[perm]))


# ------------------------------------------------------------------ interval score, coverage, PIT
def interval_score(lo, hi, y, level: float) -> np.ndarray:
    """Gneiting-Raftery interval score of the central `level` interval: width + (2/alpha) * the distance outside it. Lower is better."""
    lo, hi, y = (np.asarray(a, dtype=float) for a in (lo, hi, y))
    alpha = 1.0 - level
    return (hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)


def covered(lo, hi, y) -> np.ndarray:
    lo, hi, y = (np.asarray(a, dtype=float) for a in (lo, hi, y))
    return ((y >= lo) & (y <= hi)).astype(float)


def coverage_z(hits, level: float) -> float:
    """Standardised distance of an observed coverage share from nominal, in binomial standard errors (independent games assumed: the plan's J1/J2 rule)."""
    h = np.asarray(hits, dtype=float)
    se = math.sqrt(level * (1.0 - level) / len(h))
    return float((h.mean() - level) / se)


def coverage_within(hits, level: float, tolerance_se: float) -> bool:
    return abs(coverage_z(hits, level)) <= tolerance_se


def pit(dist: J.GamePredictiveDistribution, which: str, y) -> np.ndarray:
    """Probability integral transform F(y) of one marginal. Uniform on (0, 1) for a calibrated forecast (the empirical F is a step function)."""
    return dist.cdf(which, y)


def pit_histogram(values, bins: int = 10) -> np.ndarray:
    """Share of PIT values in each of `bins` equal-width bins (flat = 1/bins)."""
    v = np.clip(np.asarray(values, dtype=float), 0.0, 1.0)
    h, _ = np.histogram(v, bins=bins, range=(0.0, 1.0))
    return h / len(v)


# ------------------------------------------------------------------ residual dependence (section 6.2)
def _rank(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(len(a), dtype=float)
    # average ranks over ties
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def pearson(x, y) -> float:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    xc, yc = x - x.mean(), y - y.mean()
    den = math.sqrt(float((xc * xc).sum()) * float((yc * yc).sum()))
    return float((xc * yc).sum() / den) if den > 0 else float("nan")


def spearman(x, y) -> float:
    return pearson(_rank(np.asarray(x, dtype=float)), _rank(np.asarray(y, dtype=float)))


def cluster_bootstrap_stat(arrays: list[np.ndarray], groups, stat, *, n_boot: int, level: float, seed: int) -> dict:
    """Paired cluster bootstrap of `stat(*arrays)`: whole (season, week) clusters are resampled together across the arrays, so the pairing of the residuals is kept."""
    import pandas as pd
    codes, _ = pd.factorize(pd.Series(np.asarray(groups)).astype(str))
    members = [np.flatnonzero(codes == c) for c in range(int(codes.max()) + 1)]
    rng = np.random.default_rng(seed)
    est = float(stat(*arrays))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        vals[b] = stat(*[a[idx] for a in arrays])
    vals = vals[np.isfinite(vals)]
    a = (1.0 - level) / 2.0
    return {"value": est, "ci_low": float(np.quantile(vals, a)), "ci_high": float(np.quantile(vals, 1.0 - a)), "level": level, "n_boot": int(len(vals))}


def dependence_report(r_m, r_t, groups, *, mu_t=None, week=None, n_boot: int, level: float, seed: int, big_m_quantile: float = 0.75) -> dict:
    """The section 6.2 diagnostics for a set of out-of-sample residuals: linear and rank correlation with a paired cluster-bootstrap interval, the non-linear
    checks (|r_M| and r_M^2 against r_T, the sign of r_T when |r_M| is large), the residual variance by predicted-total tercile and by weeks into the season."""
    rm, rt = np.asarray(r_m, dtype=float), np.asarray(r_t, dtype=float)
    out = {"n": int(len(rm)),
           "corr_pearson": cluster_bootstrap_stat([rm, rt], groups, pearson, n_boot=n_boot, level=level, seed=seed),
           "corr_spearman": spearman(rm, rt),
           "corr_abs_rm_rt": cluster_bootstrap_stat([rm, rt], groups, lambda a, b: pearson(np.abs(a), b), n_boot=n_boot, level=level, seed=seed + 1),
           "corr_rm2_rt": cluster_bootstrap_stat([rm, rt], groups, lambda a, b: pearson(a * a, b), n_boot=n_boot, level=level, seed=seed + 2)}
    big = np.abs(rm) >= np.quantile(np.abs(rm), big_m_quantile)
    out["share_rt_positive_given_big_abs_rm"] = float((rt[big] > 0).mean())
    out["share_rt_positive_overall"] = float((rt > 0).mean())
    rh, ra = (rt + rm) / 2.0, (rt - rm) / 2.0
    out["corr_home_away"] = cluster_bootstrap_stat([rh, ra], groups, pearson, n_boot=n_boot, level=level, seed=seed + 3)
    out["cov_home_away"] = cluster_bootstrap_stat([rh, ra], groups, lambda a, b: float(np.cov(a, b)[0, 1]), n_boot=n_boot, level=level, seed=seed + 4)
    if mu_t is not None:
        q = np.quantile(mu_t, [1 / 3, 2 / 3])
        tercile = np.digitize(mu_t, q)
        out["var_rt_by_predicted_total_tercile"] = [{"tercile": int(k), "n": int((tercile == k).sum()), "var_rt": float(rt[tercile == k].var(ddof=1)),
                                                      "var_rm": float(rm[tercile == k].var(ddof=1))} for k in range(3)]
    if week is not None:
        w = np.asarray(week)
        buckets = {"weeks 1-6": (w >= 1) & (w <= 6), "weeks 7-12": (w >= 7) & (w <= 12), "weeks 13+": w >= 13}
        out["var_by_week_bucket"] = [{"bucket": k, "n": int(m.sum()), "var_rt": float(rt[m].var(ddof=1)), "var_rm": float(rm[m].var(ddof=1))}
                                     for k, m in buckets.items() if m.sum() > 2]
    return out


def win_probability_scores(p, y_win) -> dict:
    """Per-game log loss and Brier of a win probability against the 0/1 outcome (ties excluded by the caller)."""
    from .metrics import brier_per_game, logloss_per_game
    return {"logloss": logloss_per_game(y_win, p), "brier": brier_per_game(y_win, p)}

