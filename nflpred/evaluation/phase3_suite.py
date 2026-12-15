"""Phase 3 evaluation drivers (docs/PHASE3_PLAN.md sections 6, 7 and 14, S5): heads, baselines, T1 tuning, the joint-distribution study.

Everything here is computed from walk-forward, out-of-sample predictions. The tune study loads data through the tune window's last season only, so nothing
after it can reach a feature, rating, baseline or residual pool by construction. The market is read in `phase3_report` (benchmark only); nothing in this
module reads it."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Config
from ..features.config import Phase2Cfg
from ..models import game_model as G
from ..models import joint as J
from ..phase3_config import Phase3Cfg
from . import distribution as D
from . import phase3_splits as S
from .bootstrap import mean_ci
from .calibration import calibration_slope_ci, calibration_slope_intercept
from .independent import product_energy_per_game
from .metrics import brier_per_game, logloss_per_game
from .multiplicity import season_improvement_share

SEED = 20261214


def _clusters(season, week) -> np.ndarray:
    return (pd.Series(np.asarray(season)).astype(str) + "-" + pd.Series(np.asarray(week)).astype(str)).to_numpy()


# ------------------------------------------------------------------------------------------------ the B0 margin head, walked forward
def b0_margin_walk(frame: pd.DataFrame, seasons, spec: G.LadderSpec | None = None, avail_ns: pd.Series | None = None) -> pd.DataFrame:
    """The frozen B0 ridge margin head (`GaussianLinear(10)` on the six B0 features), fitted on every season before S and predicted on season S, for each S in
    `seasons` (warm-up and scored alike: this module holds no authorisation, the caller decides which rows may be reported).

    `avail_ns` (game_id -> the time, in ns UTC, at which that game's result became available) makes the walk MEASURE what it used: `train_max_known_ns` is the latest
    availability time of any result in the fitting set, for the residual table's out-of-sample check. Without it the column is not produced.

    Same fitting rule as `regression.walk_forward_regression`, which is checked against this function on the scored seasons."""
    spec = spec or G.b0()
    reg = spec.regression()
    feats = list(reg.features)
    d = frame[frame[reg.target].notna()]
    parts = []
    for s in seasons:
        train, test = d[d["season"] < s], d[d["season"] == s]
        if train.empty or test.empty:
            raise S.Phase3ScopeError(f"B0 walk, season {s}: need prior-season training data and games to predict")
        model = reg.factory()
        model.fit(train[feats], train[reg.target])
        part = pd.DataFrame({"game_id": test["game_id"].to_numpy(), "season": int(s), "week": test["week"].to_numpy(),
                             "mu_m": np.asarray(model.predict(test[feats]), dtype=float), "m": test["margin"].to_numpy(dtype=float),
                             "t": test["total"].to_numpy(dtype=float)})
        if avail_ns is not None:
            known = train["game_id"].map(avail_ns)
            if known.isna().any():
                raise S.Phase3ScopeError(f"B0 walk, season {s}: {int(known.isna().sum())} training result(s) have no availability time; the walk cannot be shown to be out of sample")
            part["train_max_known_ns"] = int(known.astype("int64").max())
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------------------------------ point-forecast comparison
def rmse_by_season(y, pred, season) -> dict:
    y, p, s = np.asarray(y, dtype=float), np.asarray(pred, dtype=float), np.asarray(season)
    per = {int(k): float(np.sqrt(np.mean((y[s == k] - p[s == k]) ** 2))) for k in sorted(set(s.tolist()))}
    return {"rmse": float(np.sqrt(np.mean((y - p) ** 2))), "mae": float(np.mean(np.abs(y - p))), "n": int(len(y)), "per_season": per}


_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}      # two-sided 95% Student t, by degrees of freedom


def season_t_interval(per_season: dict) -> dict:
    """Mean of the per-season gains and its 95% Student-t interval, treating the seasons as the units (k seasons, k-1 degrees of freedom; tabulated for k <= 11,
    NaN beyond). A different question from the game-level cluster bootstrap: it asks whether the gain is typical ACROSS seasons."""
    v = np.array([per_season[k] for k in sorted(per_season)], dtype=float)
    k = len(v)
    if k < 2 or (k - 1) not in _T975:
        return {"mean": float(v.mean()) if k else float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_seasons": int(k)}
    half = _T975[k - 1] * float(v.std(ddof=1)) / np.sqrt(k)
    return {"mean": float(v.mean()), "ci_low": float(v.mean() - half), "ci_high": float(v.mean() + half), "n_seasons": int(k)}


def paired_rmse_gain(y, base, cand, season, week, *, n_boot: int, level: float, seed: int) -> dict:
    """Candidate vs baseline on identical games. Positive `gain` = the candidate's mean squared error is lower. Also the paired cluster-bootstrap CI of the
    squared-error difference, the share of seasons the candidate improved, each season's own gain and the Student-t interval over seasons, and the RMSE of each."""
    y, b, c = (np.asarray(a, dtype=float) for a in (y, base, cand))
    sq_diff = (y - b) ** 2 - (y - c) ** 2                      # > 0 where the candidate is closer
    ci = mean_ci(sq_diff, _clusters(season, week), n_boot=n_boot, level=level, seed=seed)
    sea = np.asarray(season)
    per = {int(k): float(sq_diff[sea == k].mean()) for k in sorted(set(sea.tolist()))}
    return {"rmse_base": float(np.sqrt(np.mean((y - b) ** 2))), "rmse_cand": float(np.sqrt(np.mean((y - c) ** 2))),
            "mse_gain": ci["value"], "mse_gain_ci_low": ci["ci_low"], "mse_gain_ci_high": ci["ci_high"],
            "season_share_improved": float(season_improvement_share(-sq_diff, sea)), "per_season_mse_gain": per, "season_t_interval": season_t_interval(per), "n": int(len(y))}


def selection_optimism(y, season, week, cands: dict, bases: dict, *, n_boot: int, level: float, seed: int, min_train_seasons: int = 2) -> dict:
    """How much of a tune-window gain survives when the configuration is chosen WITHOUT the games it is scored on.

    `cands` maps configuration -> its walk-forward forecast on every tune game (each is already out of sample by cutoff), `bases` maps baseline -> forecast, all aligned
    with `y`. Two schemes: leave-one-season-out (for each season, pick the configuration with the lowest MSE on the OTHER seasons and score it on the held-out one) and
    forward-chained (pick on the seasons BEFORE, with at least `min_train_seasons`, score on the next). Ties go to the earlier-listed configuration. The in-sample
    gain on the same games is shown beside each, so the difference is the selection optimism."""
    y = np.asarray(y, dtype=float)
    sea, wk = np.asarray(season), np.asarray(week)
    keys = list(cands)
    P = {k: np.asarray(v, dtype=float) for k, v in cands.items()}
    seasons = sorted(set(sea.tolist()))
    in_sample_pick = min(keys, key=lambda k: (round(float(np.mean((y - P[k]) ** 2)), 9), keys.index(k)))

    def pick(train: np.ndarray) -> str:
        return min(keys, key=lambda k: (round(float(np.mean((y[train] - P[k][train]) ** 2)), 9), keys.index(k)))

    out: dict = {"in_sample_pick": in_sample_pick}
    for scheme in ("loso", "forward"):
        picks, idx = {}, []
        for i, s in enumerate(seasons):
            test = sea == s
            train = (sea != s) if scheme == "loso" else (sea < s)
            if len(set(sea[train].tolist())) < (2 if scheme == "loso" else min_train_seasons):
                continue
            picks[int(s)] = pick(train)
            idx.append(np.flatnonzero(test))
        if not idx:
            continue
        rows = np.concatenate(idx)
        chosen = np.concatenate([P[picks[int(sea[i[0]])]][i] for i in idx])
        yy, ss, ww = y[rows], sea[rows], wk[rows]
        blk: dict = {"picks": picks, "n": int(len(rows)), "seasons": sorted(picks), "vs": {}}
        for j, (bn, bv) in enumerate(bases.items()):
            b = np.asarray(bv, dtype=float)[rows]
            held = (yy - b) ** 2 - (yy - chosen) ** 2
            insm = (yy - b) ** 2 - (yy - P[in_sample_pick][rows]) ** 2
            ci = mean_ci(held, _clusters(ss, ww), n_boot=n_boot, level=level, seed=seed + j)
            blk["vs"][bn] = {"selected_mse_gain": ci["value"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "in_sample_mse_gain_same_games": float(insm.mean()),
                             "season_share_improved": float(season_improvement_share(-held, ss)),
                             "per_season_mse_gain": {int(k): float(held[ss == k].mean()) for k in sorted(set(ss.tolist()))}}
        out[scheme] = blk
    return out


def pick_best_baseline(rmses: dict[str, float]) -> str:
    """The baseline with the lowest tune RMSE; an exact tie goes to the earlier-listed (simpler) one."""
    return min(rmses, key=lambda k: (round(rmses[k], 9), list(rmses).index(k)))


def t1_grid_specs(p3: Phase3Cfg, max_seasons_back: int = 4) -> list:
    from ..features import team_points as TP
    g = p3.raw["t1_grid"]
    return [TP.points_spec(h, c, l, max_seasons_back) for h in g["half_life_days"] for c in g["season_carry"] for l in g["lambda"]]


def spec_key(spec) -> str:
    return f"T1(hl={int(spec.half_life_days)},carry={spec.season_carry:g},lam={spec.lam:g})"


# ------------------------------------------------------------------------------------------------ paired comparisons on equal terms
def paired_gain(base_loss, cand_loss, season, week, *, n_boot: int, level: float, seed: int) -> dict:
    """Candidate against baseline on identical games for a loss that is LOWER when better (CRPS, energy score). Positive `mean_gain` = the candidate scores lower."""
    b, c = np.asarray(base_loss, dtype=float), np.asarray(cand_loss, dtype=float)
    gain = b - c
    ci = mean_ci(gain, _clusters(season, week), n_boot=n_boot, level=level, seed=seed)
    return {"mean_gain": ci["value"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "relative_gain": ci["value"] / float(b.mean()),
            "loss_baseline": float(b.mean()), "loss_candidate": float(c.mean()),
            "season_share_improved": float(season_improvement_share(-gain, np.asarray(season))), "n": int(len(gain))}


_CHI2_CRIT_5 = {9: 16.919}      # 5% critical value of chi-square, by degrees of freedom (the ten-decile histogram has 9)


def pit_summary(values, bins: int = 10) -> dict:
    """The PIT histogram (share of values per bin; flat = 1/bins), its largest distance from flat in binomial standard errors, and the chi-square statistic against flat
    (bins-1 degrees of freedom; the 5% critical value is given for the ten-decile histogram). Independent games assumed."""
    v = np.asarray(values, dtype=float)
    h = D.pit_histogram(v, bins)
    n = len(v)
    se = float(np.sqrt((1.0 / bins) * (1.0 - 1.0 / bins) / n))
    expected = n / bins
    chi2 = float(np.sum((h * n - expected) ** 2 / expected))
    return {"hist": [float(x) for x in h], "max_abs_dev_se": float(np.max(np.abs(h - 1.0 / bins)) / se), "chi2": chi2, "chi2_df": bins - 1,
            "chi2_crit_5pct": _CHI2_CRIT_5.get(bins - 1, float("nan")), "n": int(n)}


def pooled_marginal_crps(rows: pd.DataFrame, scored_seasons, start: int) -> pd.DataFrame:
    """Per-game CRPS of ONE point-forecast head turned into a predictive distribution by the same out-of-sample pool the joint model uses (plan section 7: baselines
    and candidates on equal terms). `rows` has game_id, season, week, mu (the head's forecast) and y (the outcome), one row per game, every forecast out of sample.
    For each scored season S the pool is the residuals y - mu of seasons start..S-1; Gaussian family: N(mu + pool mean, pool sd, ddof 1); empirical family: mu plus the pool
    residuals as they are. Returns game_id, season, week, crps_gaussian, crps_empirical for the scored seasons, sorted by (season, game_id)."""
    from .calibration import gaussian_crps_per_game
    r = rows.sort_values(["season", "game_id"], kind="stable").reset_index(drop=True)
    resid = (r["y"] - r["mu"]).to_numpy(dtype=float)
    parts = []
    for s in sorted(int(x) for x in scored_seasons):
        pool = resid[((r["season"] >= start) & (r["season"] < s)).to_numpy()]
        if len(pool) < 2:
            raise S.Phase3ScopeError(f"season {s}: the out-of-sample pool has {len(pool)} residual(s); at least two are needed")
        cur = r[r["season"] == s]
        mu, y = cur["mu"].to_numpy(dtype=float), cur["y"].to_numpy(dtype=float)
        parts.append(pd.DataFrame({"game_id": cur["game_id"].to_numpy(), "season": s, "week": cur["week"].to_numpy(),
                                   "crps_gaussian": gaussian_crps_per_game(y, mu + pool.mean(), np.full(len(y), pool.std(ddof=1))),
                                   "crps_empirical": D.crps_empirical(mu, np.sort(pool), y)}))
    return pd.concat(parts, ignore_index=True)


def equal_terms_study(d: pd.DataFrame, comparisons: dict, tune_seasons, start: int, *, n_boot: int, level: float) -> dict:
    """Candidate against baseline CRPS on equal terms, for each named comparison {name: (target column, candidate forecast array, baseline forecast array)}; `d` carries
    game_id, season, week and the targets, one row per game (pool and tune seasons). Both families."""
    out = {}
    for k, (name, (col, cand, base)) in enumerate(comparisons.items()):
        frame = d[["game_id", "season", "week"]].assign(y=d[col].to_numpy(dtype=float))
        c = pooled_marginal_crps(frame.assign(mu=np.asarray(cand, dtype=float)), tune_seasons, start)
        b = pooled_marginal_crps(frame.assign(mu=np.asarray(base, dtype=float)), tune_seasons, start)
        if not (c["game_id"].to_numpy() == b["game_id"].to_numpy()).all():
            raise S.Phase3ScopeError("equal-terms comparison: candidate and baseline are not on the same games")
        out[name] = {fam: paired_gain(b[f"crps_{fam}"], c[f"crps_{fam}"], c["season"], c["week"], n_boot=n_boot, level=level, seed=SEED + 40 + 2 * k + (fam == "empirical"))
                     for fam in ("gaussian", "empirical")}
    return out


# ------------------------------------------------------------------------------------------------ the distribution study
def _season_distribution_arrays(sub: pd.DataFrame, pool: J.ResidualPool, family: str, levels, *, draws: int):
    """Per-game scores of one family on one season. `sub` has mu_m, mu_t, m, t. `es_ind` is the J3 comparator of config [independent_comparator]: the Gaussian with a
    diagonal covariance, or the exact product of the pool's two marginals for the empirical family."""
    dist = J.build(sub["mu_m"].to_numpy(), sub["mu_t"].to_numpy(), pool, family, joint_released=True)       # released INTERNALLY: this scores J2, it is not an output
    m, t = sub["m"].to_numpy(dtype=float), sub["t"].to_numpy(dtype=float)
    h, a = (t + m) / 2.0, (t - m) / 2.0
    if isinstance(dist.family, J.GaussianFamily):
        es_ind = D.EnergyScorer(D.independent_comparator(dist.family), draws=draws, seed=SEED).per_game(dist.mu_m, dist.mu_t, m, t)
    else:
        es_ind = product_energy_per_game(pool.r_m, pool.r_t, m - dist.mu_m, t - dist.mu_t)
    out = {"es": D.EnergyScorer(dist.family, draws=draws, seed=SEED).per_game(dist.mu_m, dist.mu_t, m, t), "es_ind": es_ind,
           "crps_m": D.crps_marginal(dist, "margin", m), "crps_t": D.crps_marginal(dist, "total", t),
           "p_home": dist.p_home_win()}
    for lvl in levels:
        for which, y in (("margin", m), ("total", t), ("home", h), ("away", a)):
            lo, hi = dist.interval(which, lvl)
            out[f"cov_{which}_{lvl}"] = D.covered(lo, hi, y)
            if which in ("margin", "total"):
                out[f"is_{which}_{lvl}"] = D.interval_score(lo, hi, y, lvl)
        out[f"cov_joint_{lvl}"] = np.asarray(dist.region_contains(lvl, m, t), dtype=float)
    for which, y in (("margin", m), ("total", t), ("home", h), ("away", a)):
        out[f"pit_{which}"] = D.pit(dist, which, y)
    mom = dist.implied()
    out["implied_cov_ha"] = np.full(len(sub), mom["cov_home_away"])
    out["implied_corr_mt"] = np.full(len(sub), mom["corr_margin_total"])
    return out


def distribution_study(table: S.ResidualTable, scored: S.Phase3Scored, p3: Phase3Cfg, *, draws: int | None = None, n_boot: int | None = None,
                       families=("gaussian", "empirical"), comparison: str | None = None, candidate: str | None = None) -> dict:
    """Section 6 on the scored seasons of `scored`: for each season S the pool is the expanding out-of-sample pool of seasons start..S-1; both families are
    scored on identical games. Returns per-game arrays (`per_game[family]`), summaries, the empirical-vs-Gaussian comparison, the J1-J4 gate readings and the
    dependence report of the scored seasons' own out-of-sample residuals."""
    draws = int(draws or p3.raw["energy_score"]["gaussian_draws"])
    n_boot = int(n_boot or p3.raw["inference"]["bootstrap_n"])
    level = float(p3.raw["inference"]["ci_level"])
    levels = [float(x) for x in p3.raw["coverage"]["levels"]]
    pooled_tol, season_tol = float(p3.raw["coverage"]["pooled_tolerance_se"]), float(p3.raw["coverage"]["season_tolerance_se"])
    start = int(p3.raw["residual_pool"]["start_season"])
    rows = table.scored_rows(scored, comparison, candidate).sort_values(["season", "game_id"], kind="stable").reset_index(drop=True)
    seasons = sorted(rows["season"].unique().tolist())
    per_game = {f: [] for f in families}
    for s in seasons:
        sub = rows[rows["season"] == s]
        pool = table.pool_for(int(s), start)
        for f in families:
            arrs = _season_distribution_arrays(sub, pool, f, levels, draws=draws)
            per_game[f].append(pd.DataFrame({"game_id": sub["game_id"].to_numpy(), "season": s, "week": sub["week"].to_numpy(), **arrs}))
    pg = {f: pd.concat(v, ignore_index=True) for f, v in per_game.items()}
    base = rows[["game_id", "season", "week", "mu_m", "mu_t", "m", "t"]].reset_index(drop=True)
    for f in families:
        assert (pg[f]["game_id"].to_numpy() == base["game_id"].to_numpy()).all()
    groups = _clusters(base["season"], base["week"])
    res: dict = {"seasons": seasons, "n": int(len(base)), "levels": levels, "draws": draws, "per_game": pg, "base": base, "pool_sizes": {
        int(s): int(table.pool_for(int(s), start).n) for s in seasons}}

    def coverage_block(df: pd.DataFrame) -> dict:
        blk = {}
        for which in ("margin", "total", "home", "away", "joint"):
            for lvl in levels:
                col = f"cov_{which}_{lvl}"
                z_pool = D.coverage_z(df[col], lvl)
                per = {int(k): D.coverage_z(g[col], lvl) for k, g in df.groupby("season")}
                blk[f"{which}_{lvl}"] = {"coverage": float(df[col].mean()), "z_pooled": z_pool, "pooled_ok": abs(z_pool) <= pooled_tol,
                                         "z_by_season": per, "seasons_ok": all(abs(z) <= season_tol for z in per.values())}
        return blk

    res["summary"] = {}
    for f in families:
        df = pg[f]
        res["summary"][f] = {
            "energy": float(df["es"].mean()), "energy_independent": float(df["es_ind"].mean()),
            "crps_margin": float(df["crps_m"].mean()), "crps_total": float(df["crps_t"].mean()),
            "interval_score": {k: float(df[k].mean()) for k in df.columns if k.startswith("is_")},
            "coverage": coverage_block(df)}
    res["pit"] = {f: {w: pit_summary(pg[f][f"pit_{w}"].to_numpy()) for w in ("margin", "total", "home", "away")} for f in families}
    # empirical vs Gaussian on identical games
    if set(families) == {"gaussian", "empirical"}:
        g, e = pg["gaussian"], pg["empirical"]
        diff = g["es"].to_numpy() - e["es"].to_numpy()                       # > 0: the empirical family has the lower (better) energy score
        ci = mean_ci(diff, groups, n_boot=n_boot, level=level, seed=SEED)
        rel = ci["value"] / float(g["es"].mean())
        dist_cov = lambda df: float(np.mean([abs(df[f"cov_{w}_{l}"].mean() - l) for w in ("margin", "total") for l in levels]))
        res["empirical_vs_gaussian"] = {
            "relative_energy_reduction": rel, "diff_ci": ci, "season_share_improved": float(season_improvement_share(-diff, base["season"].to_numpy())),
            "crps_margin_diff": float(g["crps_m"].mean() - e["crps_m"].mean()), "crps_total_diff": float(g["crps_t"].mean() - e["crps_t"].mean()),
            "coverage_distance_gaussian": dist_cov(g), "coverage_distance_empirical": dist_cov(e),
            "by_season": {int(k): float((g.loc[g.season == k, "es"].mean() - e.loc[e.season == k, "es"].mean()) / g.loc[g.season == k, "es"].mean()) for k in seasons}}
    # J3: dependence-preserving joint vs independent marginals, per family
    j3 = {}
    for f in families:
        d3 = pg[f]["es_ind"].to_numpy() - pg[f]["es"].to_numpy()               # > 0: keeping the dependence helps
        ci3 = mean_ci(d3, groups, n_boot=n_boot, level=level, seed=SEED + 7)
        j3[f] = {"mean_gain": ci3["value"], "ci_low": ci3["ci_low"], "ci_high": ci3["ci_high"], "relative_gain": ci3["value"] / float(pg[f]["es"].mean()),
                 "season_share_improved": float(season_improvement_share(-d3, base["season"].to_numpy())), "point_estimate_ok": bool(ci3["value"] >= 0.0)}
    res["j3"] = j3
    # the dependence report of the scored seasons' own residuals, and J4
    r_m, r_t = (base["m"] - base["mu_m"]).to_numpy(), (base["t"] - base["mu_t"]).to_numpy()
    dep = D.dependence_report(r_m, r_t, groups, mu_t=base["mu_t"].to_numpy(), week=base["week"].to_numpy(), n_boot=n_boot, level=level, seed=SEED + 11)
    res["dependence"] = dep
    implied = float(pg[families[0]]["implied_cov_ha"].mean())
    ci_cov = dep["cov_home_away"]
    res["j4"] = {"implied_cov_ha": implied, "observed_cov_ha": ci_cov["value"], "ci_low": ci_cov["ci_low"], "ci_high": ci_cov["ci_high"],
                 "inside": bool(ci_cov["ci_low"] <= implied <= ci_cov["ci_high"])}
    res["j1"] = {f: {w: {str(l): {"pooled_ok": res["summary"][f]["coverage"][f"{w}_{l}"]["pooled_ok"], "seasons_ok": res["summary"][f]["coverage"][f"{w}_{l}"]["seasons_ok"]}
                         for l in levels} for w in ("home", "away")} for f in families}
    res["j2"] = {f: {str(l): {"pooled_ok": res["summary"][f]["coverage"][f"joint_{l}"]["pooled_ok"], "seasons_ok": res["summary"][f]["coverage"][f"joint_{l}"]["seasons_ok"]}
                     for l in levels} for f in families}
    # win probability (ties excluded, as in the Phase 2 classifier path)
    nt = (base["m"] != 0).to_numpy()
    y_win = (base["m"].to_numpy() > 0).astype(float)
    res["win_probability"] = {}
    for f in families:
        p = np.clip(pg[f]["p_home"].to_numpy(), 1e-6, 1 - 1e-6)
        ll = logloss_per_game(y_win[nt], p[nt])
        res["win_probability"][f] = {"game_id": base["game_id"].to_numpy(), "logloss": float(ll.mean()), "brier": float(brier_per_game(y_win[nt], p[nt]).mean()), "n": int(nt.sum()),
                                     "calibration": calibration_slope_intercept(y_win[nt], p[nt]),
                                     "calibration_ci": calibration_slope_ci(y_win[nt], p[nt], groups[nt], n_boot=n_boot, level=level, seed=SEED + 13),
                                     "p": p, "y": y_win, "non_tie": nt}
    return res


def adoption_check_tune(res: dict, p3: Phase3Cfg) -> dict:
    """Tune-stage reading of the section 6.3 adoption rule. The rule needs the tune AND the confirm window; this reports only what tune says (confirm is not touched)."""
    d = p3.raw["distribution"]
    ev = res["empirical_vs_gaussian"]
    return {"relative_reduction": ev["relative_energy_reduction"], "min_relative_gain": float(d["adoption_min_relative_gain"]), "meets_gain": bool(ev["relative_energy_reduction"] >= float(d["adoption_min_relative_gain"])),
            "season_share": ev["season_share_improved"], "meets_season_share": bool(ev["season_share_improved"] >= float(d["adoption_min_season_share"])),
            "crps_not_worse": bool(ev["crps_margin_diff"] >= 0 and ev["crps_total_diff"] >= 0),
            "coverage_not_worse": bool(ev["coverage_distance_empirical"] <= ev["coverage_distance_gaussian"]),
            "note": "tune-stage reading only; adoption needs the confirm window as well (sections 6.3, 14: G3 first), so the default stays Gaussian"}


def json_ready(obj):
    """Make a result tree JSON-serialisable (numpy, DataFrame, keys)."""
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return None
    if isinstance(obj, pd.DataFrame):
        return None
    return obj


# ------------------------------------------------------------------------------------------------ the tune study (S5): data through the tune window only
@dataclass
class TuneInputs:
    last_season: int
    dim_game: pd.DataFrame
    ctx: object
    tidx: dict
    frame: pd.DataFrame           # B0 features + labels, all played games through last_season
    frame_hash: str
    targets: pd.DataFrame         # played games of the pool and tune seasons: the rows every head is evaluated on
    avail_ns: pd.Series           # game_id -> when that game's result became available (ns UTC), for the measured out-of-sample check


def load_tune_inputs(cfg: Config, p2: Phase2Cfg, p3: Phase3Cfg, dim_game: pd.DataFrame | None = None, team_game: pd.DataFrame | None = None) -> TuneInputs:
    """The Phase 1 tables are read from disk whole and CUT at the tune window's last season immediately, BEFORE any feature, rating, baseline or pool is built: nothing
    after that season reaches a number in the study."""
    from ..features import pit, ratings
    from ..features.availability import PHASE1_RULE
    from . import phase2_suite as P2S
    from . import rating_study as RS
    last = p2.window("tune")[1]
    if dim_game is None or team_game is None:
        dim_game, team_game = RS.load_inputs(cfg)
    dg = dim_game[dim_game["season"].astype("int64") <= last].reset_index(drop=True)
    tg = team_game[team_game["game_id"].isin(dg["game_id"])]
    assert int(dg["season"].max()) == last
    frame, fh = P2S.build_frame(cfg, p2, dg, tg, cutoff="final", last_season=last, groups=["elo", "context"])
    ctx = pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, team_game=tg)
    tidx = ratings.team_index(dg)
    start = int(p3.raw["residual_pool"]["start_season"])
    t = ctx.targets
    keep = t["game_id"].isin(ctx.history["game_id"]) & (t["season"].astype("int64") >= start) & (t["season"].astype("int64") <= last)
    avail = pd.Series(pit.to_ns(ctx.history["score_available_at"]), index=ctx.history["game_id"].to_numpy())
    return TuneInputs(last, dg, ctx, tidx, frame, fh, t[keep].reset_index(drop=True), avail)


def variants_path(cfg: Config):
    return cfg.paths.experiments / "phase3" / "variants_log.jsonl"


def log_variants(cfg: Config, entry: dict):
    """Append-only count of every variant scored in Phase 3 (the counter continues Phase 2's 86; R2: the number of experiments is part of the evidence)."""
    from ..provenance import utc_now_iso
    path = variants_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps({"ts": utc_now_iso(), **entry}, sort_keys=True) + "\n")
    return path


def total_variants(cfg: Config) -> int:
    from . import phase2_suite as P2S
    p = variants_path(cfg)
    return P2S.total_variants(cfg) + (sum(json.loads(line)["n_variants"] for line in p.read_text().splitlines() if line.strip()) if p.exists() else 0)


def total_head_rule(gain: dict, need: float) -> tuple[dict, bool]:
    """The pre-declared `total_mean_rule` and `t2_gate` (config/phase3.toml): the joint model's total mean is the T1 winner ONLY IF its tune RMSE (point estimate) is below
    the best baseline's; the T2 gate additionally needs the winner to improve at least `need` of the tune seasons. Decided here, on tune, and never revisited."""
    beats = bool(gain["rmse_cand"] < gain["rmse_base"])
    gate = {"t1_beats_best_baseline_point_estimate": beats, "season_share_improved": gain["season_share_improved"], "season_share_required": need,
            "met": bool(beats and gain["season_share_improved"] >= need)}
    return gate, beats


def _known_ns(values, name: str) -> np.ndarray:
    """Measured availability times as int64 ns, REFUSING a missing one. (A NaN cast to int64 becomes the most negative integer, which would pass any `< cutoff` check.)
    The columns are float64, whose grid at this magnitude is 256 ns, so the value is rounded UP to the next representable float: never below the true time."""
    v = np.asarray(values, dtype="float64")
    bad = ~np.isfinite(v)
    if bad.any():
        raise S.Phase3ScopeError(f"{name}: {int(bad.sum())} forecast(s) have no measured availability time; an unmeasured forecast cannot be shown to be out of sample")
    return np.nextafter(v, np.inf).astype("int64")


def _score_heads(y: pd.DataFrame, heads: dict[str, np.ndarray], tune_mask: np.ndarray, target: str) -> dict:
    return {k: rmse_by_season(y.loc[tune_mask, target], v[tune_mask], y.loc[tune_mask, "season"]) for k, v in heads.items()}


def run_tune_study(cfg: Config, p2: Phase2Cfg, p3: Phase3Cfg, *, inputs: TuneInputs | None = None, n_placebo: int | None = None, n_placebo_total: int | None = None,
                   draws: int | None = None, n_boot: int | None = None, workers: int = 1) -> dict:
    """The S5 study on the tune window (2009-2015) with warm-up pool seasons 2003-2008. Authorisation is logged BEFORE anything is scored. The confirm window,
    validation, contaminated and live seasons are never loaded."""
    from ..features import points_baselines as PB
    from ..features import ratings as R
    from ..features import team_points as TP
    from ..features.pit import to_ns
    from .rating_study import grid_edges, pick_best
    from .regression import walk_forward_regression
    from .walkforward import walk_forward

    inc = int(p3.raw["inference"]["bootstrap_n"]) if n_boot is None else int(n_boot)
    level = float(p3.raw["inference"]["ci_level"])
    n_placebo = int(p3.raw["placebo"]["margin_permutations"]) if n_placebo is None else int(n_placebo)
    n_placebo_total = int(p3.raw["placebo"]["totals_permutations"]) if n_placebo_total is None else int(n_placebo_total)
    start = int(p3.raw["residual_pool"]["start_season"])
    last_tune = p2.window("tune")[1]
    if inputs is not None and (inputs.last_season != last_tune or int(inputs.targets["season"].max()) > last_tune or int(inputs.frame["season"].max()) > last_tune
                               or int(inputs.dim_game["season"].max()) > last_tune or int(inputs.ctx.history["season"].max()) > last_tune):
        raise S.Phase3ScopeError(f"the study inputs reach beyond the tune window's last season {last_tune}; the confirm window and later seasons may not enter the tune study")
    tok = S.authorize(cfg, p2, p3, "tune", reason="phase 3 S5 tune study: baselines, T1 grid, B0 margin, joint distribution, dependence")
    pool_tok = S.authorize_pool(cfg, p2, p3, reason="phase 3 S5: warm-up seasons as residual-pool members only")
    inp = inputs or load_tune_inputs(cfg, p2, p3)
    tune_seasons, pool_seasons = list(tok.seasons), list(pool_tok.seasons)
    res: dict = {"tune_seasons": tune_seasons, "pool_seasons": pool_seasons, "frame_hash": inp.frame_hash, "last_season_loaded": inp.last_season, "n_boot": inc}

    # --- B0 margin head, walked forward (warm-up and tune), checked against the Phase 2 walk-forward on the tune seasons
    b0 = b0_margin_walk(inp.frame, pool_seasons + tune_seasons, avail_ns=inp.avail_ns)
    chk = walk_forward_regression(inp.frame, G.b0().regression(), tok)
    m = b0[b0["season"].isin(tune_seasons)].merge(chk[["game_id", "yhat"]], on="game_id", validate="1:1")
    res["b0_walk_matches_phase2"] = bool(np.allclose(m["mu_m"], m["yhat"], atol=1e-9)) and len(m) == len(chk)
    if not res["b0_walk_matches_phase2"]:
        raise S.Phase3ScopeError("the Phase 3 B0 walk differs from the Phase 2 walk-forward")

    # --- the frame all heads are joined on
    base = inp.targets[["game_id", "season", "week", "cutoff_utc"]].copy()
    base["season"] = base["season"].astype("int64")
    base["cutoff_ns"] = to_ns(base["cutoff_utc"])
    lab = inp.frame[["game_id", "home_score", "away_score", "margin", "total"]]
    d = (base.drop(columns=["cutoff_utc"]).merge(lab, on="game_id", validate="1:1")
         .merge(b0[["game_id", "mu_m", "train_max_known_ns"]].rename(columns={"train_max_known_ns": "b0_known_ns"}), on="game_id", how="left", validate="1:1"))
    bl = PB.baseline_table(inp.ctx, inp.targets)
    d = d.merge(bl.reset_index().rename(columns={"index": "game_id", "fit_max_avail_ns": "base_known_ns"}), on="game_id", validate="1:1")
    specs = t1_grid_specs(p3)
    obs = TP.points_observations(inp.ctx, inp.tidx)
    R.assert_fit_uses_only_available(obs, inp.ctx.targets)
    t1 = {spec_key(sp): TP.expected_points_table(obs, sp, inp.targets, inp.tidx).reindex(d["game_id"]).reset_index(drop=True) for sp in specs}
    d = d.reset_index(drop=True)
    if not (d["mu_m"].notna().all() and all(np.isfinite(v["total"]).all() for v in t1.values()) and all(np.isfinite(d[c]).all() for c in ("Bm0", "Bt0", "Bt1", "Bt2", "Bh0", "Ba0", "Bh1", "Ba1"))):
        raise S.Phase3ScopeError("a head is missing for some games; every head must produce a forecast for every game")
    # every head that can drive a selection, a gate or a residual is checked against each game's cutoff, not only the selected one
    cut_ns = d["cutoff_ns"].to_numpy(dtype="int64")
    known = {"B0": _known_ns(d["b0_known_ns"], "B0 margin head"), "baselines": _known_ns(d["base_known_ns"], "baselines")}
    for k, v in t1.items():
        known[k] = _known_ns(v["fit_max_avail_ns"], k)
    late = {k: int((v >= cut_ns).sum()) for k, v in known.items() if (v >= cut_ns).any()}
    if late:
        raise S.Phase3ScopeError(f"in-sample forecasts: a result used by a head was not available strictly before the game's cutoff: {late}")
    tune = d["season"].isin(tune_seasons).to_numpy()
    res["n_tune_games"] = int(tune.sum())
    yy = lambda col: d.loc[tune, col]

    # --- margin
    res["margin"] = _score_heads(d, {"Bm0": d["Bm0"].to_numpy(), "B0": d["mu_m"].to_numpy()}, tune, "margin")
    res["margin_B0_vs_Bm0"] = paired_rmse_gain(yy("margin"), yy("Bm0"), yy("mu_m"), yy("season"), yy("week"), n_boot=inc, level=level, seed=SEED)

    # --- total: baselines, T1 grid, winner, T2 gate
    tot_base = {k: d[k].to_numpy() for k in ("Bt0", "Bt1", "Bt2")}
    tot_t1 = {k: v["total"].to_numpy() for k, v in t1.items()}
    res["total_baselines"] = _score_heads(d, tot_base, tune, "total")
    res["total_t1_grid"] = _score_heads(d, tot_t1, tune, "total")
    best_base_t = pick_best_baseline({k: v["rmse"] for k, v in res["total_baselines"].items()})
    grid = pd.DataFrame([{"key": spec_key(sp), "half_life_days": sp.half_life_days, "season_carry": sp.season_carry, "lam": sp.lam,
                          "rmse": res["total_t1_grid"][spec_key(sp)]["rmse"]} for sp in specs])
    best = pick_best(grid)
    res["t1_grid_table"] = grid.to_dict("records")
    res["t1_winner"] = {k: (best[k].item() if hasattr(best[k], "item") else best[k]) for k in ("key", "half_life_days", "season_carry", "lam", "rmse")}
    res["t1_grid_edges"] = grid_edges(grid, best)
    win_key = str(best["key"])
    res["best_total_baseline"] = best_base_t
    res["total_t1_vs_best_baseline"] = paired_rmse_gain(yy("total"), yy(best_base_t), t1[win_key].loc[tune, "total"], yy("season"), yy("week"), n_boot=inc, level=level, seed=SEED + 1)
    g = res["total_t1_vs_best_baseline"]
    need = float(p3.raw["inference"]["min_season_consistency"])
    gate, use_t1 = total_head_rule(g, need)
    # the winner against EVERY total baseline (the pre-declared comparison is the best one above; these show how the gain depends on which baseline is the yardstick)
    res["total_t1_vs_baselines"] = {b: (g if b == best_base_t else paired_rmse_gain(yy("total"), yy(b), t1[win_key].loc[tune, "total"], yy("season"), yy("week"),
                                                                                     n_boot=inc, level=level, seed=SEED + 70 + i))
                                    for i, b in enumerate(tot_base)}
    # how much of the tune gain survives when the configuration is chosen on other seasons (diagnostic only; nothing here changes the selection)
    res["selection_optimism"] = selection_optimism(yy("total"), yy("season"), yy("week"), {k: v[tune] for k, v in tot_t1.items()}, {b: v[tune] for b, v in tot_base.items()},
                                                   n_boot=inc, level=level, seed=SEED + 80)
    srt = sorted(res["t1_grid_table"], key=lambda r: round(r["rmse"], 9))
    res["t1_grid_flatness"] = {"n_configs": len(srt), "gap_to_second_rmse": float(srt[1]["rmse"] - srt[0]["rmse"]), "n_within_0p01_rmse": int(sum(r["rmse"] - srt[0]["rmse"] <= 0.01 for r in srt)),
                               "n_beating_best_baseline": int(sum(r["rmse"] < res["total_baselines"][best_base_t]["rmse"] for r in srt))}
    res["t2_gate"] = gate
    res["total_head"] = win_key if use_t1 else best_base_t
    mu_t = t1[win_key]["total"].to_numpy() if use_t1 else d[best_base_t].to_numpy()
    total_known = known[win_key] if use_t1 else known["baselines"]
    res["t1_margin_diagnostic"] = rmse_by_season(yy("margin"), t1[win_key].loc[tune, "margin"], yy("season"))

    # --- home / away points: baselines, and the joint model's derived H and A
    mu_h, mu_a = (mu_t + d["mu_m"].to_numpy()) / 2.0, (mu_t - d["mu_m"].to_numpy()) / 2.0
    for side, col, b0name, b1name, mu in (("home", "home_score", "Bh0", "Bh1", mu_h), ("away", "away_score", "Ba0", "Ba1", mu_a)):
        res[f"{side}_baselines"] = _score_heads(d, {b0name: d[b0name].to_numpy(), b1name: d[b1name].to_numpy()}, tune, col)
        bb = pick_best_baseline({k: v["rmse"] for k, v in res[f"{side}_baselines"].items()})
        res[f"best_{side}_baseline"] = bb
        res[f"{side}_joint"] = rmse_by_season(yy(col), mu[tune], yy("season"))
        res[f"{side}_joint_vs_best_baseline"] = paired_rmse_gain(yy(col), yy(bb), mu[tune], yy("season"), yy("week"), n_boot=inc, level=level, seed=SEED + (2 if side == "home" else 3))
    res["n_heads_scored"] = 2 + len(tot_base) + len(tot_t1) + 4
    res["variants_counted"] = {"baselines": 8, "t1_configs": len(specs), "distribution_families": 2}

    # --- the residual table: MEASURED availability of everything each forecast used, against each game's cutoff
    tab = d[["game_id", "season", "week", "cutoff_ns"]].copy()
    tab["mu_m"], tab["mu_t"] = d["mu_m"].to_numpy(), mu_t
    tab["m"], tab["t"] = d["margin"].to_numpy(dtype=float), d["total"].to_numpy(dtype=float)
    tab["train_max_known_ns"] = np.maximum(known["B0"], total_known)                  # the margin head and the total head both feed M and T
    table = S.ResidualTable.build(tab, pool_tok, tok)
    res["residual_pool_sizes"] = {int(s): int(table.pool_for(int(s), start).n) for s in tune_seasons}
    study = distribution_study(table, tok, p3, draws=draws, n_boot=n_boot)
    res["distribution"] = study
    res["adoption_tune"] = adoption_check_tune(study, p3)

    # --- the distribution against the baselines on equal terms (plan section 7): same families, same kind of out-of-sample pool
    t1_win_total = t1[win_key]["total"].to_numpy()
    res["equal_terms"] = equal_terms_study(
        d.assign(home_pts=d["home_score"].astype(float), away_pts=d["away_score"].astype(float)),
        {"margin: B0 vs Bm0": ("margin", d["mu_m"].to_numpy(), d["Bm0"].to_numpy()),
         f"total: {res['total_head']} (joint model's head) vs {best_base_t}": ("total", mu_t, d[best_base_t].to_numpy()),
         f"total: {win_key} (T1 winner) vs {best_base_t}": ("total", t1_win_total, d[best_base_t].to_numpy()),
         f"home points: joint vs {res['best_home_baseline']}": ("home_pts", mu_h, d[res["best_home_baseline"]].to_numpy()),
         f"away points: joint vs {res['best_away_baseline']}": ("away_pts", mu_a, d[res["best_away_baseline"]].to_numpy())},
        tune_seasons, start, n_boot=inc, level=level)
    tab_b = tab.assign(mu_m=d["Bm0"].to_numpy(), mu_t=d[best_base_t].to_numpy(), train_max_known_ns=known["baselines"])
    study_b = distribution_study(S.ResidualTable.build(tab_b, pool_tok, tok), tok, p3, draws=draws, n_boot=n_boot)
    if not (study_b["base"]["game_id"].to_numpy() == study["base"]["game_id"].to_numpy()).all():
        raise S.Phase3ScopeError("the baseline joint study is not on the same games as the joint model's")
    res["baseline_joint"] = {"mu_m": "Bm0", "mu_t": best_base_t, "summary": study_b["summary"], "pit": study_b["pit"], "dependence": study_b["dependence"],
                             "energy_gain_joint_model_vs_baseline": {
                                 f: paired_gain(study_b["per_game"][f]["es"], study["per_game"][f]["es"], study["base"]["season"], study["base"]["week"], n_boot=inc, level=level, seed=SEED + 60 + (f == "empirical"))
                                 for f in study["per_game"]}}

    # --- B0 classifier (Phase 2 logistic) on the same games, for the win-probability comparison
    cls = walk_forward(inp.frame, G.b0().classifier(), tok)
    cmp = cls.merge(d[["game_id"]], on="game_id")
    res["b0_classifier"] = {"logloss": float(logloss_per_game(cmp["y"], cmp["p"]).mean()), "brier": float(brier_per_game(cmp["y"], cmp["p"]).mean()), "n": int(len(cmp)),
                            "calibration": calibration_slope_intercept(cmp["y"].to_numpy(), cmp["p"].to_numpy())}

    # --- shuffled-outcome placebos (section 7.1, 13)
    res["placebo"] = placebo_study(inp, d, tune_seasons, specs, win_key, best_base_t, real_margin_gain=res["margin_B0_vs_Bm0"]["mse_gain"],
                                   real_total_gains={b: v["mse_gain"] for b, v in res["total_t1_vs_baselines"].items()},
                                   real_reselect=res["total_baselines"][best_base_t]["rmse"] ** 2 - res["t1_winner"]["rmse"] ** 2, need=need,
                                   n_margin=n_placebo, n_total=n_placebo_total, workers=workers)
    res["per_game"] = d.assign(**{"mu_t": mu_t, "mu_h": mu_h, "mu_a": mu_a}).loc[tune].reset_index(drop=True)
    res["residual_table"] = table
    res["authorisation"] = {"tune_token": tok, "pool_token": pool_tok}
    return res


# ------------------------------------------------------------------------------------------------ placebos
def permuted_context(ctx, seed: int):
    """The build context with every season's (home score, away score) PAIRS permuted among that season's games in the HISTORY: ratings, baselines and the labels of the
    placebo are all rebuilt from the permuted results, so a head that has no information left must show no gain."""
    import dataclasses

    from . import phase3_placebo as PL
    h = ctx.history
    perm = PL.permute_score_pairs(h[["game_id", "season", "home_score", "away_score"]], seed=seed)
    hist = h.copy()
    hist["home_score"], hist["away_score"] = perm["home_score"].to_numpy(), perm["away_score"].to_numpy()
    return dataclasses.replace(ctx, history=hist)


def t2_gate_passes(y, cand, base, season, need: float) -> bool:
    """The T2 gate on one set of forecasts, as the placebos apply it: the candidate's mean squared error is below the baseline's (point estimate, strict) AND the
    candidate's season-mean squared error is below the baseline's in at least `need` of the seasons (a tied season does not count as improved)."""
    y, cand, base = (np.asarray(a, dtype=float) for a in (y, cand, base))
    gain = (y - base) ** 2 - (y - cand) ** 2
    return bool(np.mean(gain) > 0 and season_improvement_share(-gain, season) >= need)


def totals_placebo_draw(inp: TuneInputs, tune_seasons, specs: list, win_key: str, best_base: str, need: float, seed: int) -> dict:
    """ONE permutation of the results, with everything rebuilt from the permuted history: all of `specs` (the T1 grid), the three total baselines and the tune labels.
    Returns what the section 7 placebos need from that single rebuild:
      fixed    mean squared-error gain of the real winner configuration over each baseline (Bt0, Bt1, Bt2), as in the original fixed-component placebo
      fixed_gate    whether the winner would pass the T2 gate against `best_base` here (point estimate better AND improved >= `need` of the seasons)
      reselect the gain of the best baseline MSE over the best CONFIGURATION'S MSE when the choice among the grid and among the baselines is made again on the permuted
               data: the null for 'the best of 24 configurations beats the best of 3 baselines'
      reselect_gate  the same, with the season-consistency leg."""
    from ..features import points_baselines as PB
    from ..features import team_points as TP
    ctx = permuted_context(inp.ctx, seed)
    tt = inp.targets[inp.targets["season"].isin(tune_seasons)].reset_index(drop=True)
    obs = TP.points_observations(ctx, inp.tidx)
    bl = PB.baseline_table(ctx, tt)
    h = ctx.history.set_index("game_id").loc[tt["game_id"]]
    y = (h["home_score"] + h["away_score"]).to_numpy(dtype=float)
    sea = tt["season"].to_numpy()
    cfg = {spec_key(sp): TP.expected_points_table(obs, sp, tt, inp.tidx)["total"].to_numpy() for sp in specs}
    base = {b: bl[b].to_numpy() for b in ("Bt0", "Bt1", "Bt2")}
    mse = lambda f: float(np.mean((y - f) ** 2))
    cfg_mse = {k: mse(v) for k, v in cfg.items()}
    base_mse = {k: mse(v) for k, v in base.items()}

    gate = lambda cand, bs: t2_gate_passes(y, cand, bs, sea, need)
    rk = min(cfg_mse, key=lambda k: (round(cfg_mse[k], 9), list(cfg_mse).index(k)))
    rb = pick_best_baseline({k: np.sqrt(v) for k, v in base_mse.items()})
    return {"fixed": {b: base_mse[b] - cfg_mse[win_key] for b in base}, "fixed_gate": gate(cfg[win_key], base[best_base]),
            "reselect": base_mse[rb] - cfg_mse[rk], "reselect_config": rk, "reselect_base": rb, "reselect_gate": gate(cfg[rk], base[rb])}


def totals_placebo_gain(inp: TuneInputs, tune_seasons, spec, base_col: str, seed: int) -> float:
    """Mean squared-error gain of the T1 winner over ONE baseline on ONE permutation of the results (both rebuilt from the permuted history, scored against the permuted
    outcomes of the tune games): the fixed-component placebo of `totals_placebo_draw` for a single configuration."""
    return totals_placebo_draw(inp, tune_seasons, [spec], spec_key(spec), base_col, 0.0, seed)["fixed"][base_col]


def margin_placebo_gain(frame: pd.DataFrame, base: pd.DataFrame, tune_seasons, seed: int) -> float:
    """B0 refitted on permuted labels against the constant (Bm0, which a within-season permutation leaves unchanged), on the tune games."""
    from . import phase3_placebo as PL
    fr = PL.permute_score_pairs(frame[["game_id", "season", "week", "home_score", "away_score"] + list(G.B0_FEATURES)].copy(), seed=seed)
    w = b0_margin_walk(fr, tune_seasons)
    dd = w.merge(base[["game_id", "Bm0"]], on="game_id", validate="1:1")
    return float(np.mean((dd["m"] - dd["Bm0"]) ** 2 - (dd["m"] - dd["mu_m"]) ** 2))


def _placebo_summary(vals, real: float) -> dict:
    v = np.asarray(vals, dtype=float)
    return {"real_mse_gain": float(real), "placebo_mean": float(v.mean()), "placebo_p95": float(np.quantile(v, 0.95)), "placebo_max": float(v.max()),
            "share_placebo_ge_real": float(np.mean(v >= real)), "n": int(len(v))}


_WORK: dict = {}      # set by `placebo_study` before it forks its workers, so each worker reads the large inputs from the parent instead of receiving a copy per task


def _pool_map(fn, items, workers: int, timeout_s: float) -> list:
    """`fn` over `items`: in this process when workers <= 1, else in a forked pool that must finish within `timeout_s` seconds. A forked child of a
    multi-threaded parent can deadlock (a BLAS thread pool, for example), so a hung pool raises multiprocessing.TimeoutError and is terminated instead of
    waiting forever. Run with OPENBLAS_NUM_THREADS=1 (and OMP_NUM_THREADS=1) when workers > 1."""
    items = list(items)
    if workers <= 1:
        return [fn(x) for x in items]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(int(workers)) as pool:
        return pool.map_async(fn, items, chunksize=1).get(timeout=timeout_s)


def _totals_draw_k(k: int) -> dict:
    w = _WORK
    return totals_placebo_draw(w["inp"], w["tune"], w["specs"], w["win_key"], w["best_base"], w["need"], SEED + 2000 + k)


def placebo_study(inp: TuneInputs, d: pd.DataFrame, tune_seasons, specs: list, win_key: str, best_base_t: str, *, real_margin_gain: float, real_total_gains: dict,
                  real_reselect: float, need: float, n_margin: int, n_total: int, workers: int = 1, pool_timeout_s: float = 12 * 3600) -> dict:
    """The tune-window placebos. Margin: B0 vs the constant on permuted labels. Totals: ONE rebuild of everything from each permuted history gives (i) the real T1 winner
    against each baseline with the components held FIXED, and (ii) the same comparison with the configuration and the baseline RE-SELECTED inside the permutation, the null
    that matches how the real winner was found. `workers` > 1 forks a pool; the permutations are independent and seeded, so the result does not depend on it."""
    pm = [margin_placebo_gain(inp.frame, d, tune_seasons, SEED + 1000 + k) for k in range(n_margin)]
    _WORK.update(inp=inp, tune=tune_seasons, specs=specs, win_key=win_key, best_base=best_base_t, need=need)
    try:
        draws = _pool_map(_totals_draw_k, range(n_total), workers, pool_timeout_s)
    finally:
        _WORK.clear()
    out = {"n": n_margin, "n_total": n_total, "margin_B0_vs_Bm0": _placebo_summary(pm, real_margin_gain)}
    for b, real in real_total_gains.items():
        blk = _placebo_summary([x["fixed"][b] for x in draws], real)
        if b == best_base_t:
            blk["gate_pass_share"] = float(np.mean([x["fixed_gate"] for x in draws]))
            out["total_T1_vs_best_baseline"] = blk
        else:
            out[f"total_T1_vs_{b}"] = blk
    rs = _placebo_summary([x["reselect"] for x in draws], real_reselect)
    rs["gate_pass_share"] = float(np.mean([x["reselect_gate"] for x in draws]))
    rs["best_baseline_counts"] = {b: int(sum(x["reselect_base"] == b for x in draws)) for b in sorted({x["reselect_base"] for x in draws})}
    out["total_reselect"] = rs
    return out
