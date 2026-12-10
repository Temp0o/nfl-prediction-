"""Inference for a FAMILY of comparisons: a 95% interval per experiment does not control the error rate across K experiments.

All K comparisons are made on the SAME cluster-bootstrap resamples (clusters = (season, week)), which preserves their
dependence. We report, for per-game loss differences d_k = candidate_k - base (negative = candidate better):
  * individual percentile intervals and one-sided bootstrap p-values (what a naive analysis would use),
  * Holm-adjusted p-values,
  * Westfall-Young step-down max-T adjusted p-values (uses the dependence, so it is less conservative than Holm),
  * simultaneous two-sided max-t intervals (covering all K at once at the stated level).
A group passes screening only on the simultaneous / adjusted results, never on the individual ones.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def family_bootstrap_means(diffs: np.ndarray, groups, n_boot: int, seed: int) -> np.ndarray:
    """diffs: (K, n) per-game values. Returns (K, n_boot) bootstrap means under shared cluster resampling."""
    d = np.atleast_2d(np.asarray(diffs, dtype=float))
    codes, _ = pd.factorize(pd.Series(np.asarray(groups)).astype(str))
    g = int(codes.max()) + 1
    sums = np.stack([np.bincount(codes, weights=row, minlength=g) for row in d])        # (K, G)
    counts = np.bincount(codes, minlength=g).astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty((d.shape[0], n_boot))
    chunk = 250
    for s in range(0, n_boot, chunk):
        k = min(chunk, n_boot - s)
        idx = rng.integers(0, g, size=(k, g))                                           # shared by every comparison
        out[:, s:s + k] = sums[:, idx].sum(axis=2) / counts[idx].sum(axis=1)
    return out


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    k = len(p)
    adj = np.empty(k)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (k - rank) * p[i]))
        adj[i] = running
    return adj


@dataclass
class FamilyResult:
    names: list[str]
    estimate: np.ndarray            # mean per-game difference (candidate - base)
    sd: np.ndarray                  # bootstrap standard deviation of each mean
    ci_individual: np.ndarray       # (K, 2) percentile interval at `level`
    ci_simultaneous: np.ndarray     # (K, 2) max-t interval, covers all K together at `level`
    crit: float                     # simultaneous critical value (multiples of sd)
    p_raw: np.ndarray               # one-sided: P(candidate not better)
    p_holm: np.ndarray
    p_maxt: np.ndarray
    level: float
    n_boot: int
    seed: int

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({
            "diff": self.estimate, "sd": self.sd,
            "ci_ind_low": self.ci_individual[:, 0], "ci_ind_high": self.ci_individual[:, 1],
            "ci_sim_low": self.ci_simultaneous[:, 0], "ci_sim_high": self.ci_simultaneous[:, 1],
            "p_raw": self.p_raw, "p_holm": self.p_holm, "p_maxt": self.p_maxt}, index=pd.Index(self.names, name="comparison"))


def analyze_family(diffs: dict[str, np.ndarray], groups, *, level: float = 0.95, n_boot: int = 4000, seed: int = 0) -> FamilyResult:
    names = list(diffs)
    mat = np.stack([np.asarray(diffs[n], dtype=float) for n in names])
    if mat.ndim != 2 or mat.shape[0] != len(names):
        raise ValueError("every comparison needs one value per game, same games in the same order")
    boots = family_bootstrap_means(mat, groups, n_boot, seed)
    est = mat.mean(axis=1)
    sd = boots.std(axis=1, ddof=1)
    sd = np.where(sd > 0, sd, np.nan)
    a = (1 - level) / 2
    ind = np.stack([np.quantile(boots, a, axis=1), np.quantile(boots, 1 - a, axis=1)], axis=1)
    z = (boots - est[:, None]) / sd[:, None]                                            # centred at the observed difference
    crit = float(np.quantile(np.nanmax(np.abs(z), axis=0), level))
    sim = np.stack([est - crit * sd, est + crit * sd], axis=1)
    p_raw = (1 + (boots >= 0).sum(axis=1)) / (n_boot + 1)
    # Westfall-Young step-down max-T (one-sided: small t = strong improvement)
    t = est / sd
    order = np.argsort(t)
    p_maxt = np.empty(len(names))
    running = 0.0
    for j, i in enumerate(order):
        rest = order[j:]
        pj = (1 + (np.nanmin(z[rest], axis=0) <= t[i]).sum()) / (n_boot + 1)
        running = max(running, pj)
        p_maxt[i] = running
    return FamilyResult(names, est, sd, ind, sim, crit, p_raw, holm(p_raw), p_maxt, level, n_boot, seed)


def season_improvement_share(diff, seasons) -> float:
    """Share of seasons in which the candidate's mean loss is below the base's."""
    diff, seasons = np.asarray(diff, dtype=float), np.asarray(seasons)
    u = np.unique(seasons)
    return float(np.mean([diff[seasons == s].mean() < 0 for s in u]))


def screening_table(res: FamilyResult, diffs: dict[str, np.ndarray], seasons, *, min_season_share: float) -> pd.DataFrame:
    """Pass = simultaneous interval entirely below zero AND improvement in >= min_season_share of seasons."""
    t = res.to_frame()
    t["season_share"] = [season_improvement_share(diffs[n], seasons) for n in res.names]
    t["pass"] = (t["ci_sim_high"] < 0) & (t["season_share"] >= min_season_share)
    t["naive_pass"] = (t["ci_ind_high"] < 0) & (t["season_share"] >= min_season_share)   # for contrast only, never used to decide
    return t
