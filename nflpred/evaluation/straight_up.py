"""Straight-up winner accuracy, reported the way the owner's 65% target requires: the full eligible sample, with intervals, a season breakdown, a home/away
split, log loss, Brier, calibration, and paired comparisons with always-home and the market favourite on the same games.

This module only computes. It reads no table, holds no authorisation and selects nothing. The caller passes per-game arrays for games it is already
authorised to score. Market probabilities, when given, are a BENCHMARK compared on the same games and never enter a model (this module is in evaluation/).

Conventions, fixed here so that they are declared before any use:
- A tied game (margin 0) is excluded and counted.
- The pick is home when p_home > 0.5 and away when p_home < 0.5. An exact 0.5 earns half credit and is counted.
- 'Met' means the point estimate is >= target. 'Demonstrated' means the one-sided 95% Wilson lower bound is >= target, i.e. a two-sided 90% interval's
  lower end. The interval is game-level binomial; the season-week cluster bootstrap and the Student-t interval over seasons are shown beside it, as
  checks of within-week and between-season dependence.
- Paired comparisons with always-home and the market use the per-game difference in credit (cluster bootstrap by season-week) and an exact two-sided
  McNemar test on the games where the two picks differ.
"""
from __future__ import annotations

import math

import numpy as np

from .bootstrap import mean_ci
from .calibration import calibration_slope_intercept
from .metrics import brier_per_game, logloss_per_game, reliability_table

Z_ONE_SIDED_95 = 1.6448536269514722
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131}


def wilson_interval(k: float, n: int, z: float) -> tuple[float, float]:
    """Wilson score interval for k successes in n (k may be fractional when half credit is given)."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / d
    return c - h, c + h


def _z(level: float) -> float:
    from .calibration import _norm_ppf
    return _norm_ppf(0.5 + level / 2)


def pick_credit(home_won, p_home) -> np.ndarray:
    """1 for a right pick, 0 for a wrong one, 0.5 when p_home is exactly 0.5."""
    hw = np.asarray(home_won, dtype=bool)
    p = np.asarray(p_home, dtype=float)
    if not np.all(np.isfinite(p)):
        raise ValueError("every scored game needs a finite probability; drop or count missing ones before calling")
    return np.where(p == 0.5, 0.5, ((p > 0.5) == hw).astype(float))


def mcnemar_exact(a_right, b_right) -> dict:
    """Exact two-sided McNemar test on the discordant games (half-credit games count as discordant only when one side is fully right and the other fully wrong)."""
    a, b = np.asarray(a_right, dtype=float), np.asarray(b_right, dtype=float)
    n01 = int(np.sum((a == 1) & (b == 0)))
    n10 = int(np.sum((a == 0) & (b == 1)))
    n = n01 + n10
    if n == 0:
        return {"a_only_right": 0, "b_only_right": 0, "p_two_sided": 1.0}
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"a_only_right": n01, "b_only_right": n10, "p_two_sided": float(min(1.0, 2 * tail))}


def _season_t(acc_by_season: dict) -> dict | None:
    v = np.array(list(acc_by_season.values()), dtype=float)
    if len(v) < 3:
        return None
    t = _T975.get(len(v) - 1, 1.96)
    se = float(v.std(ddof=1) / math.sqrt(len(v)))
    return {"mean_of_seasons": float(v.mean()), "ci_low": float(v.mean() - t * se), "ci_high": float(v.mean() + t * se), "n_seasons": int(len(v))}


def straight_up_summary(margin, p_home, season, week, *, market_p_home=None, target: float = 0.65, n_boot: int = 2000, level: float = 0.95,
                        seed: int = 20261215) -> dict:
    """Everything the 65% report needs for ONE model on ONE set of games. `margin` is home minus away points; `market_p_home` (optional) is the market's
    de-vigged home win probability on the same games (NaN where there is no line: those games are left out of the market comparison only)."""
    m = np.asarray(margin, dtype=float)
    p = np.asarray(p_home, dtype=float)
    s, w = np.asarray(season), np.asarray(week)
    if not (len(m) == len(p) == len(s) == len(w)):
        raise ValueError("margin, p_home, season and week must be aligned")
    keep = m != 0
    out: dict = {"n_games": int(len(m)), "n_ties_excluded": int((~keep).sum())}
    m, p, s, w = m[keep], p[keep], s[keep], w[keep]
    y = (m > 0).astype(float)
    cr = pick_credit(y.astype(bool), p)
    n = len(cr)
    groups = np.array([f"{a}-{b}" for a, b in zip(s, w)])
    acc = float(cr.mean())
    lo2, hi2 = wilson_interval(cr.sum(), n, _z(level))
    lo1, _ = wilson_interval(cr.sum(), n, Z_ONE_SIDED_95)
    boot = mean_ci(cr, groups, n_boot=n_boot, level=level, seed=seed)
    by = {int(k): float(cr[s == k].mean()) for k in sorted(set(s.tolist()))}
    out.update({
        "n": int(n), "n_half_credit": int(np.sum(p == 0.5)), "accuracy": acc,
        "wilson": {"level": level, "ci_low": lo2, "ci_high": hi2}, "wilson_one_sided_95_lower": lo1,
        "cluster_bootstrap": {"level": level, "ci_low": boot["ci_low"], "ci_high": boot["ci_high"], "clusters": "season-week"},
        "season_t_interval": _season_t(by),
        "by_season": {k: {"n": int(np.sum(s == k)), "accuracy": v, "wilson": list(wilson_interval(cr[s == k].sum(), int(np.sum(s == k)), _z(level)))} for k, v in by.items()},
        "target": target, "target_met": bool(acc >= target), "target_demonstrated": bool(lo1 >= target),
        "home_won_share": float(y.mean()),
        "by_pick_side": {side: {"n": int(msk.sum()), "accuracy": float(cr[msk].mean()) if msk.any() else None}
                         for side, msk in (("picked_home", p > 0.5), ("picked_away", p < 0.5))},
        "by_actual_winner": {side: {"n": int(msk.sum()), "accuracy": float(cr[msk].mean()) if msk.any() else None}
                             for side, msk in (("home_won", y == 1), ("away_won", y == 0))},
        "logloss": float(logloss_per_game(y, p).mean()), "brier": float(brier_per_game(y, p).mean()),
        "calibration": calibration_slope_intercept(y, p), "reliability": reliability_table(y, p, 10),
    })
    home = np.ones(n)
    comps = {"always_home": (y == 1).astype(float)}
    if market_p_home is not None:
        mp = np.asarray(market_p_home, dtype=float)[keep]
        has = np.isfinite(mp)
        mk = np.full(n, np.nan)
        mk[has] = pick_credit(y[has].astype(bool), mp[has])
        comps["market_favourite"] = mk
        out["market"] = {"n_with_line": int(has.sum()), "accuracy": float(mk[has].mean()) if has.any() else None,
                         "logloss": float(logloss_per_game(y[has], mp[has]).mean()) if has.any() else None,
                         "brier": float(brier_per_game(y[has], mp[has]).mean()) if has.any() else None,
                         "model_logloss_same_games": float(logloss_per_game(y[has], p[has]).mean()) if has.any() else None}
    out["comparisons"] = {}
    for name, other in comps.items():
        ok = np.isfinite(other)
        diff = cr[ok] - other[ok]
        ci = mean_ci(diff, groups[ok], n_boot=n_boot, level=level, seed=seed + 1)
        agree = float(np.mean(((p[ok] > 0.5) == (home[ok] > 0)) if name == "always_home" else
                              ((p[ok] > 0.5) == (np.asarray(market_p_home, dtype=float)[keep][ok] > 0.5))))
        out["comparisons"][name] = {"n": int(ok.sum()), "other_accuracy": float(other[ok].mean()), "model_minus_other": ci["value"],
                                    "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "share_same_pick": agree,
                                    "mcnemar": mcnemar_exact(cr[ok], other[ok])}
    return out


def render_markdown(title: str, r: dict) -> str:
    """A short report from `straight_up_summary`'s output."""
    f = lambda x, d=1: "n/a" if x is None else f"{100 * x:.{d}f}%"
    L = [f"# {title}\n",
         f"Games: {r['n_games']} ({r['n_ties_excluded']} ties excluded; {r['n_half_credit']} half-credit picks). Target {f(r['target'], 0)}: "
         f"**{'met' if r['target_met'] else 'not met'}** (point estimate) and **{'demonstrated' if r['target_demonstrated'] else 'not demonstrated'}** "
         f"(one-sided 95% lower bound {f(r['wilson_one_sided_95_lower'])}).\n",
         f"Accuracy **{f(r['accuracy'])}** on {r['n']} games; Wilson {int(r['wilson']['level'] * 100)}% {f(r['wilson']['ci_low'])} to {f(r['wilson']['ci_high'])}; "
         f"season-week cluster bootstrap {f(r['cluster_bootstrap']['ci_low'])} to {f(r['cluster_bootstrap']['ci_high'])}"
         + (f"; Student-t over {r['season_t_interval']['n_seasons']} seasons {f(r['season_t_interval']['ci_low'])} to {f(r['season_t_interval']['ci_high'])}" if r["season_t_interval"] else "") + ".\n",
         f"Log loss {r['logloss']:.4f}; Brier {r['brier']:.4f}; calibration slope {r['calibration']['slope']:.3f}, intercept {r['calibration']['intercept']:.3f}.\n",
         "| season | games | accuracy | Wilson interval |", "|---|---|---|---|"]
    for k, v in r["by_season"].items():
        L.append(f"| {k} | {v['n']} | {f(v['accuracy'])} | {f(v['wilson'][0])} to {f(v['wilson'][1])} |")
    L.append("")
    ps, aw = r["by_pick_side"], r["by_actual_winner"]
    L.append(f"Home/away: picked home {ps['picked_home']['n']} times ({f(ps['picked_home']['accuracy'])} right), away {ps['picked_away']['n']} times ({f(ps['picked_away']['accuracy'])} right); "
             f"right on {f(aw['home_won']['accuracy'])} of home wins and {f(aw['away_won']['accuracy'])} of away wins; home teams won {f(r['home_won_share'])}.\n")
    L += ["| compared with | games | its accuracy | model minus it | interval | same pick | McNemar (model-only right / other-only right, p) |", "|---|---|---|---|---|---|---|"]
    for name, c in r["comparisons"].items():
        mc = c["mcnemar"]
        L.append(f"| {name} | {c['n']} | {f(c['other_accuracy'])} | {100 * c['model_minus_other']:+.1f} pts | {100 * c['ci_low']:+.1f} to {100 * c['ci_high']:+.1f} | {f(c['share_same_pick'])} | "
                 f"{mc['a_only_right']} / {mc['b_only_right']}, p = {mc['p_two_sided']:.3f} |")
    if "market" in r:
        mk = r["market"]
        L.append(f"\nMarket (benchmark only) on {mk['n_with_line']} games with a line: accuracy {f(mk['accuracy'])}, log loss {mk['logloss']:.4f} (model {mk['model_logloss_same_games']:.4f} on the same games), Brier {mk['brier']:.4f}.")
    return "\n".join(L) + "\n"
