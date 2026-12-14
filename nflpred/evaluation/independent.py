"""The empirical independent-marginals comparator for J3 (config/phase3.toml [independent_comparator]): the PRODUCT of the pool's two marginals.

Every r_M of the pool is paired with every r_T (n squared atoms, sample correlation exactly zero), so the comparator keeps both marginals of the empirical family and
removes only the dependence. Its energy score is computed exactly:

    E||R - y||   = mean over all (i, j) of sqrt((a_i - y_m)^2 + (b_j - y_t)^2)                                  (n^2 terms per game)
    E||R - R'||  = mean over (i, k, j, l) of sqrt((a_i - a_k)^2 + (b_j - b_l)^2)   =  E over independent pair-differences |Da|, |Db| of sqrt(Da^2 + Db^2)

The second is a function of two independent distributions (the n^2 absolute differences of a, and of b); each is summarised by `bins` equal-count bins at their mean (the
sum is exact when bins >= n^2, and exact up to a second-order binning error otherwise; the tests compare it with brute force). The score is the V-statistic form, exact for
the discrete product measure, like the full empirical family's."""
from __future__ import annotations

import numpy as np


def _binned_abs_differences(x: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """All n^2 absolute pairwise differences of x (diagonal zeros included), as (bin means, bin weights) with equal-count bins."""
    d = np.sort(np.abs(x[:, None] - x[None, :]).ravel())
    n_all = len(d)
    if bins >= n_all:
        return d, np.full(n_all, 1.0 / n_all)
    edges = np.linspace(0, n_all, bins + 1).astype(np.int64)
    counts = np.diff(edges)
    sums = np.add.reduceat(d, edges[:-1])
    return sums / counts, counts / n_all


def product_pair_term(a: np.ndarray, b: np.ndarray, bins: int = 3000) -> float:
    """E||R - R'|| for R, R' independent draws from the product of the empirical marginals of `a` and `b`."""
    ma, wa = _binned_abs_differences(np.asarray(a, dtype=float), bins)
    mb, wb = _binned_abs_differences(np.asarray(b, dtype=float), bins)
    total = 0.0
    step = max(1, 4_000_000 // max(len(mb), 1))
    for s in range(0, len(ma), step):
        blk = np.sqrt(ma[s:s + step, None] ** 2 + mb[None, :] ** 2)
        total += float(wa[s:s + step] @ (blk @ wb))
    return total


def product_energy_per_game(pool_m: np.ndarray, pool_t: np.ndarray, resid_m, resid_t, *, bins: int = 3000) -> np.ndarray:
    """Per-game energy score of the product comparator at the observed residuals (resid_m, resid_t) = (M - mu_M, T - mu_T)."""
    a, b = np.asarray(pool_m, dtype=float), np.asarray(pool_t, dtype=float)
    pair = product_pair_term(a, b, bins)
    ym, yt = np.atleast_1d(np.asarray(resid_m, dtype=float)), np.atleast_1d(np.asarray(resid_t, dtype=float))
    out = np.empty(len(ym))
    for g in range(len(ym)):
        out[g] = float(np.mean(np.sqrt(((a - ym[g]) ** 2)[:, None] + ((b - yt[g]) ** 2)[None, :]))) - 0.5 * pair
    return out
