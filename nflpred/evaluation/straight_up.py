"""Straight-up winner accuracy, reported as the owner's 65% target requires: the full eligible sample, intervals, a season breakdown, home/away and
regular-season/playoff splits, log loss, Brier, calibration, and paired comparisons with always-home and the market favourite on the same games.

This is the reference implementation of the PROPOSED procedure in docs/EVALUATION_65_DESIGN.md (statistical advisor, 2026-12-15). The owner has not
adopted it yet; until then nothing it prints is a claim. The module only computes: it reads no table, holds no authorisation and selects nothing. The
caller passes per-game arrays for games it is already authorised to score. Market inputs, when given, are a BENCHMARK compared on the same games. They
never enter a model (this module is in evaluation/).

Conventions (design sections 2.3-2.7):
- A tied game (margin 0) is excluded from accuracy, log loss and Brier, and counted. Sensitivity: ties counted as half right.
- The model picks home when p_home >= 0.5, so an exact 0.5 picks home; the count is reported.
- The market picks the favourite by the spread's sign. On a pick'em spread it uses the de-vigged moneyline. If that is missing or exactly 0.5, the game
  counts as half right. Without a spread, the moneyline alone is used, with the same half-credit rule.
- Primary interval: exact Clopper-Pearson. The two-sided interval at `level` is for reporting; the one-sided 95% lower bound is for the decision.
  Secondary: the (season, week) cluster bootstrap. A Student-t interval over seasons is shown descriptively, and only with at least 5 seasons.
- Labels, assigned by rule (design 2.7), only for an evaluation tier, never for development data:
  - DEMONSTRATED: one-sided 95% Clopper-Pearson lower bound >= target AND one-sided 95% cluster-bootstrap lower bound >= target.
  - MET (point estimate only): p_hat >= target, not demonstrated.
  - NOT MET, consistent with target: p_hat < target and the two-sided exact upper bound >= target.
  - REFUTED: the two-sided exact upper bound < target.
  On any tier but the pre-named primary tier, the label carries '(does not satisfy the requirement)'.
"""
from __future__ import annotations

import math

import numpy as np

from .bootstrap import mean_ci
from .calibration import calibration_slope_intercept
from .metrics import brier_per_game, expected_calibration_error, logloss_per_game, reliability_table

Z_ONE_SIDED_95 = 1.6448536269514722
TIERS = ("development", "retrospective", "prospective")
_T975 = {4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
         16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052,
         28: 2.048, 29: 2.045, 30: 2.042}                                              # beyond 30 degrees of freedom the df-30 value is used (slightly wide)


def _log_binom_pmf(n: int, p: float) -> np.ndarray:
    i = np.arange(n + 1)
    lf = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])
    with np.errstate(divide="ignore"):
        return lf[n] - lf[i] - lf[n - i] + i * np.log(p) + (n - i) * np.log1p(-p)


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), exact in log space."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    lp = _log_binom_pmf(n, p)[k:]
    m = lp.max()
    return float(min(1.0, math.exp(m) * np.exp(lp - m).sum()))


def clopper_pearson(k: int, n: int, alpha_low: float, alpha_high: float) -> tuple[float, float]:
    """Exact interval: lower solves P(X >= k | p) = alpha_low, upper solves P(X <= k | p) = alpha_high (bisection to 1e-12)."""
    if n <= 0:
        return float("nan"), float("nan")

    def solve(f, target):
        a, b = 0.0, 1.0
        for _ in range(60):
            c = (a + b) / 2
            if f(c) < target:
                a = c
            else:
                b = c
        return (a + b) / 2
    lo = 0.0 if k == 0 else solve(lambda q: binom_sf(k, n, q), alpha_low)                    # sf increases with q
    hi = 1.0 if k == n else solve(lambda q: -(1 - binom_sf(k + 1, n, q)), -alpha_high)       # cdf decreases with q
    return lo, hi


def wilson_interval(k: float, n: int, z: float) -> tuple[float, float]:
    """Wilson score interval (k may be fractional). Kept for comparison; Clopper-Pearson is primary."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / d
    return c - h, c + h


def model_pick_credit(home_won, p_home) -> np.ndarray:
    """1 for a right pick, 0 for a wrong one; p_home >= 0.5 picks home. A missing probability is refused: the caller decides how it counts (2.2)."""
    hw = np.asarray(home_won, dtype=bool)
    p = np.asarray(p_home, dtype=float)
    if not np.all(np.isfinite(p)):
        raise ValueError("every scored game needs a finite probability; count a missing prediction as wrong (design 2.2) before calling")
    return ((p >= 0.5) == hw).astype(float)


def market_pick_credit(home_won, p_home, spread=None) -> np.ndarray:
    """The market favourite's credit: spread sign first (positive = home favoured), then the de-vigged moneyline on a pick'em spread, else half credit.
    NaN where the game has neither a spread nor a usable moneyline (left out of the market comparison)."""
    hw = np.asarray(home_won, dtype=bool)
    p = np.asarray(p_home, dtype=float)
    sp = np.full(len(hw), np.nan) if spread is None else np.asarray(spread, dtype=float)
    if p.shape != hw.shape or sp.shape != hw.shape:
        raise ValueError(f"home_won, p_home and spread must have the same length (got {hw.shape}, {p.shape}, {sp.shape})")
    if np.any(~np.isnan(p) & ((p < 0) | (p > 1))):
        raise ValueError("a moneyline probability must be in [0, 1] (or NaN where absent)")
    fav = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, np.where(np.isfinite(p) & (p != 0.5), (p > 0.5).astype(float), np.nan)))
    out = np.where(np.isnan(fav), 0.5, (fav == hw).astype(float))
    has_any = np.isfinite(sp) | np.isfinite(p)
    return np.where(has_any, out, np.nan)


def mcnemar_exact(a_right, b_right) -> dict:
    """Exact two-sided McNemar test on the discordant games. McNemar is defined on binary outcomes, so only (1, 0) and (0, 1) pairs are discordant:
    a pair with a half-credit side that differs from the other side is left out of the discordant counts (and reported in `n_half_credit_pairs_excluded`).
    The paired accuracy difference elsewhere in the report still counts those games at half weight."""
    a, b = np.asarray(a_right, dtype=float), np.asarray(b_right, dtype=float)
    n01 = int(np.sum((a == 1) & (b == 0)))
    n10 = int(np.sum((a == 0) & (b == 1)))
    n = n01 + n10
    n_half = int(np.sum(((a == 0.5) | (b == 0.5)) & (a != b)))
    if n == 0:
        return {"a_only_right": 0, "b_only_right": 0, "p_two_sided": 1.0, "n_half_credit_pairs_excluded": n_half}
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"a_only_right": n01, "b_only_right": n10, "p_two_sided": float(min(1.0, 2 * tail)),
            "n_half_credit_pairs_excluded": n_half}


def label(acc: float, cp_lower_one_sided: float, boot_lower_one_sided: float, cp_upper_two_sided: float, target: float, tier: str, primary: bool) -> str | None:
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}")
    if tier == "development":
        return None                                                                   # training-window results never carry a label (design 2.7)
    if cp_lower_one_sided >= target and boot_lower_one_sided >= target:
        lab = "DEMONSTRATED" if tier == "prospective" else f"lower bound \u2265 {100 * target:g}%"     # design 2.7 wording for retrospective
    elif acc >= target:
        lab = "MET (point estimate only)"
    elif cp_upper_two_sided >= target:
        lab = "NOT MET, consistent with target"
    else:
        lab = "REFUTED"
    satisfies = primary and tier == "prospective"                                    # a retrospective result never satisfies the requirement (design 2.7)
    return f"{tier}: {lab}" + ("" if satisfies else " (does not satisfy the requirement)")


def _season_t(acc_by_season: dict) -> dict | None:
    v = np.array(list(acc_by_season.values()), dtype=float)
    if len(v) < 5:
        return None
    t = _T975[min(len(v) - 1, 30)]
    se = float(v.std(ddof=1) / math.sqrt(len(v)))
    return {"mean_of_seasons": float(v.mean()), "ci_low": float(v.mean() - t * se), "ci_high": float(v.mean() + t * se), "n_seasons": int(len(v))}


def _floats(x) -> np.ndarray:
    """float64 array; pandas nullable NA becomes NaN (so it can be refused, never silently compared)."""
    return x.to_numpy(dtype="float64", na_value=np.nan) if hasattr(x, "to_numpy") else np.asarray(x, dtype=float)


def straight_up_summary(margin, p_home, season, week, *, tier: str, primary_tier: bool = False, is_playoff=None, market_p_home=None, market_spread=None,
                        target: float = 0.65, n_boot: int = 4000, level: float = 0.95, seed: int = 20261215, alpha_one_sided: float = 0.05) -> dict:
    """Everything the 65% report needs for ONE model on ONE set of games. `margin` is home minus away points. `market_p_home` and `market_spread` (optional)
    are the market's de-vigged home win probability and home spread on the same games (NaN where absent). `alpha_one_sided` is the one-sided level of the
    lower bounds that decide DEMONSTRATED (0.05 by default; design 2.9 uses 0.02 and 0.03 at its two looks, and Holm-adjusted levels apply across
    candidates, design 2.8). The output keys keep the names `*_one_sided_95_lower`; `alpha_one_sided` in the output says which level they hold.
    The label's REFUTED boundary always uses the exact two-sided 95% upper bound (design 2.7), whatever the reporting `level`.
    A margin that is not a finite number (an unplayed game, a missing result) is an error, never a decided game."""
    if not (0 < target < 1):
        raise ValueError(f"target must be in (0, 1), not {target!r}")
    if int(n_boot) < 1:
        raise ValueError(f"n_boot must be at least 1, not {n_boot!r}")
    if not (0 < level < 1):
        raise ValueError(f"level must be in (0, 1), not {level!r}")
    m = _floats(margin)
    p = _floats(p_home)
    if not np.isfinite(m).all():
        raise ValueError("margin must be a finite number for every game: an unplayed game or a missing result cannot be scored")
    s, w = np.asarray(season), np.asarray(week)
    po = np.zeros(len(m), bool) if is_playoff is None else np.asarray(is_playoff, dtype=bool)
    if not (len(m) == len(p) == len(s) == len(w) == len(po)):
        raise ValueError("margin, p_home, season, week and is_playoff must be aligned")
    for nm, arr in (("market_p_home", market_p_home), ("market_spread", market_spread)):
        if arr is not None and len(np.asarray(arr)) != len(m):
            raise ValueError(f"{nm} must have the same length as margin ({len(np.asarray(arr))} vs {len(m)})")
    keep = m != 0
    n_ties = int((~keep).sum())
    mk_p = None if market_p_home is None else np.asarray(market_p_home, dtype=float)[keep]
    mk_s = None if market_spread is None else np.asarray(market_spread, dtype=float)[keep]
    m, p, s, w, po = m[keep], p[keep], s[keep], w[keep], po[keep]
    if len(m) == 0:
        raise ValueError("no non-tie game to score")
    if not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
        raise ValueError("p_home must be a probability in [0, 1] for every non-tie game")
    y = (m > 0).astype(float)
    cr = model_pick_credit(y.astype(bool), p)
    n, k = len(cr), int(cr.sum())
    groups = np.array([f"{a}-{b}" for a, b in zip(s, w)])
    acc = k / n
    cp2 = clopper_pearson(k, n, (1 - level) / 2, (1 - level) / 2)
    if not 0 < alpha_one_sided < 0.5:
        raise ValueError("alpha_one_sided must be in (0, 0.5)")
    cp1_lo = clopper_pearson(k, n, alpha_one_sided, alpha_one_sided)[0]
    cp95_hi = clopper_pearson(k, n, 0.025, 0.025)[1]                                 # the label's REFUTED boundary is fixed (design 2.7)
    boot2 = mean_ci(cr, groups, n_boot=n_boot, level=level, seed=seed)
    boot1_lo = mean_ci(cr, groups, n_boot=n_boot, level=1 - 2 * alpha_one_sided, seed=seed)["ci_low"]
    by = {int(q): float(cr[s == q].mean()) for q in sorted(set(s.tolist()))}

    def season_row(q):
        msk = s == q
        kk, nn = int(cr[msk].sum()), int(msk.sum())
        row = {"n": nn, "accuracy": kk / nn, "exact": list(clopper_pearson(kk, nn, (1 - level) / 2, (1 - level) / 2)),
               "logloss": float(logloss_per_game(y[msk], p[msk]).mean()), "brier": float(brier_per_game(y[msk], p[msk]).mean()),
               "always_home": float(y[msk].mean())}
        if mk_p is not None or mk_s is not None:
            mc = market_pick_credit(y[msk].astype(bool), mk_p[msk] if mk_p is not None else np.full(nn, np.nan), mk_s[msk] if mk_s is not None else None)
            row["market_favourite"] = float(np.nanmean(mc)) if np.isfinite(mc).any() else None
        return row
    bands = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)]
    conf = np.maximum(p, 1 - p)
    out: dict = {
        "tier": tier, "primary_tier": primary_tier, "n_games": int(len(keep)), "n_ties_excluded": n_ties, "n": n, "correct": k,
        "n_exact_half_probability": int(np.sum(p == 0.5)), "accuracy": acc,
        "accuracy_ties_as_half": (k + 0.5 * n_ties) / (n + n_ties),
        "exact": {"level": level, "ci_low": cp2[0], "ci_high": cp2[1]}, "exact_one_sided_95_lower": cp1_lo, "alpha_one_sided": alpha_one_sided,
        "cluster_bootstrap": {"level": level, "ci_low": boot2["ci_low"], "ci_high": boot2["ci_high"], "one_sided_95_lower": boot1_lo, "clusters": "season-week", "n_boot": n_boot},
        "wilson": dict(zip(("ci_low", "ci_high"), wilson_interval(k, n, 1.959963984540054))),
        "season_t_interval": _season_t(by),
        "by_season": {q: season_row(q) for q in by},
        "target": target, "target_met_point_estimate": bool(acc >= target),
        "label": label(acc, cp1_lo, boot1_lo, cp95_hi, target, tier, primary_tier), "exact_95_upper_for_label": cp95_hi,
        "home_won_share": float(y.mean()), "mean_p_home": float(p.mean()),
        "by_pick_side": {side: {"n": int(msk.sum()), "accuracy": float(cr[msk].mean()) if msk.any() else None}
                         for side, msk in (("picked_home", p >= 0.5), ("picked_away", p < 0.5))},
        "by_actual_winner": {side: {"n": int(msk.sum()), "accuracy": float(cr[msk].mean()) if msk.any() else None}
                             for side, msk in (("home_won", y == 1), ("away_won", y == 0))},
        "by_game_type": {side: {"n": int(msk.sum()), "accuracy": float(cr[msk].mean()) if msk.any() else None}
                         for side, msk in (("regular_season", ~po), ("playoffs", po))},
        "by_confidence_band": [{"band": f"{a:.1f}-{min(b, 1.0):.1f}", "n": int(msk.sum()), "accuracy": float(cr[msk].mean()) if msk.any() else None}
                               for a, b in bands for msk in [(conf >= a) & (conf < b)]],
        "logloss": float(logloss_per_game(y, p).mean()), "brier": float(brier_per_game(y, p).mean()),
        "logloss_ci": {k_: v for k_, v in mean_ci(logloss_per_game(y, p), groups, n_boot=n_boot, level=level, seed=seed + 2).items() if k_ != "value"},
        "brier_ci": {k_: v for k_, v in mean_ci(brier_per_game(y, p), groups, n_boot=n_boot, level=level, seed=seed + 3).items() if k_ != "value"},
        "calibration": calibration_slope_intercept(y, p), "ece": expected_calibration_error(y, p, 10), "reliability": reliability_table(y, p, 10),
    }
    comps = {"always_home": ((y == 1).astype(float), np.ones(n))}                     # second item: 1 = picks home, 0 = away, 0.5 = no side
    if mk_p is not None or mk_s is not None:
        mc = market_pick_credit(y.astype(bool), mk_p if mk_p is not None else np.full(n, np.nan), mk_s)
        fav_home = market_pick_credit(np.ones(n, bool), mk_p if mk_p is not None else np.full(n, np.nan), mk_s)   # 1 where the market favours home
        comps["market_favourite"] = (mc, fav_home)
        has_p = np.isfinite(mk_p) if mk_p is not None else np.zeros(n, bool)
        out["market"] = {"n_with_pick": int(np.isfinite(mc).sum()), "n_half_credit": int(np.sum(mc == 0.5)), "accuracy": float(np.nanmean(mc)) if np.isfinite(mc).any() else None,
                         "n_with_probability": int(has_p.sum()),
                         "logloss": float(logloss_per_game(y[has_p], mk_p[has_p]).mean()) if has_p.any() else None,
                         "brier": float(brier_per_game(y[has_p], mk_p[has_p]).mean()) if has_p.any() else None,
                         "model_logloss_same_games": float(logloss_per_game(y[has_p], p[has_p]).mean()) if has_p.any() else None,
                         "capture_time": "unknown (probably closing): an upper-bound benchmark"}
    out["comparisons"] = {}
    for name, (other, other_home) in comps.items():
        ok = np.isfinite(other)
        diff = cr[ok] - other[ok]
        dec = other_home[ok] != 0.5                                                  # a pick'em market has no side to agree with
        ci = mean_ci(diff, groups[ok], n_boot=n_boot, level=level, seed=seed + 1)
        out["comparisons"][name] = {"n": int(ok.sum()), "other_accuracy": float(other[ok].mean()), "model_minus_other": ci["value"],
                                    "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "share_same_pick": float(np.mean((p[ok][dec] >= 0.5) == (other_home[ok][dec] == 1.0))) if dec.any() else None,
                                    "mcnemar": mcnemar_exact(cr[ok], other[ok])}
    return out


def render_markdown(title: str, r: dict) -> str:
    """A short report from `straight_up_summary`'s output, in the headline form of design 2.7."""
    f = lambda x, d=1: "n/a" if x is None else f"{100 * x:.{d}f}%"
    lab = r["label"] or ("no label (development data; design 2.7)" if r["tier"] == "development" else "no label (not the registered primary figure)")
    L = [f"# {title}\n",
         f"**Headline:** picked {r['correct']} of {r['n']} non-tie games correctly ({f(r['accuracy'])}, exact {int(r['exact']['level'] * 100)}% CI {f(r['exact']['ci_low'])} to {f(r['exact']['ci_high'])}); "
         f"evidence tier: {r['tier']}. {100 * r['target']:g}% target: **{lab}**.\n",
         f"Games {r['n_games']}; ties excluded {r['n_ties_excluded']} (ties as half right: {f(r['accuracy_ties_as_half'])}); exact-0.5 probabilities (picked home) {r['n_exact_half_probability']}. "
         f"One-sided {100 * (1 - r['alpha_one_sided']):g}% lower bounds: exact {f(r['exact_one_sided_95_lower'])}, cluster bootstrap {f(r['cluster_bootstrap']['one_sided_95_lower'])}. "
         f"Cluster bootstrap {int(r['cluster_bootstrap']['level'] * 100)}% {f(r['cluster_bootstrap']['ci_low'])} to {f(r['cluster_bootstrap']['ci_high'])}"
         + (f"; Student-t over {r['season_t_interval']['n_seasons']} seasons (descriptive) {f(r['season_t_interval']['ci_low'])} to {f(r['season_t_interval']['ci_high'])}" if r["season_t_interval"] else "")
         + ". The intervals describe these seasons; projecting to future seasons adds between-season variance.\n",
         f"Log loss {r['logloss']:.4f} ({r['logloss_ci']['ci_low']:.4f} to {r['logloss_ci']['ci_high']:.4f}); Brier {r['brier']:.4f} ({r['brier_ci']['ci_low']:.4f} to {r['brier_ci']['ci_high']:.4f}); "
         f"calibration slope {r['calibration']['slope']:.3f}, intercept {r['calibration']['intercept']:.3f}; ECE {r['ece']:.4f}; mean predicted home win {f(r['mean_p_home'])} vs observed {f(r['home_won_share'])}.\n",
         "| season | games | accuracy | exact interval | log loss | Brier | always home | market favourite |", "|---|---|---|---|---|---|---|---|"]
    for q, v in r["by_season"].items():
        L.append(f"| {q} | {v['n']} | {f(v['accuracy'])} | {f(v['exact'][0])} to {f(v['exact'][1])} | {v['logloss']:.4f} | {v['brier']:.4f} | {f(v['always_home'])} | {f(v.get('market_favourite'))} |")
    L.append("")
    ps, aw, gt = r["by_pick_side"], r["by_actual_winner"], r["by_game_type"]
    L.append(f"Home/away: picked home {ps['picked_home']['n']} times ({f(ps['picked_home']['accuracy'])} right), away {ps['picked_away']['n']} times ({f(ps['picked_away']['accuracy'])} right); "
             f"right on {f(aw['home_won']['accuracy'])} of home wins and {f(aw['away_won']['accuracy'])} of away wins. "
             f"Regular season {gt['regular_season']['n']} games ({f(gt['regular_season']['accuracy'])}), playoffs {gt['playoffs']['n']} ({f(gt['playoffs']['accuracy'])}).\n")
    L.append("By confidence band (all bands together; no band is a headline): " + "; ".join(f"{b['band']}: {b['n']} games, {f(b['accuracy'])}" for b in r["by_confidence_band"]) + ".\n")
    L += ["| compared with | games | its accuracy | model minus it | interval | same pick | McNemar (model-only right / other-only right, p) |", "|---|---|---|---|---|---|---|"]
    for name, c in r["comparisons"].items():
        mc = c["mcnemar"]
        L.append(f"| {name} | {c['n']} | {f(c['other_accuracy'])} | {100 * c['model_minus_other']:+.1f} pts | {100 * c['ci_low']:+.1f} to {100 * c['ci_high']:+.1f} | {f(c['share_same_pick'])} | "
                 f"{mc['a_only_right']} / {mc['b_only_right']}, p = {mc['p_two_sided']:.3f} |")
    if "market" in r:
        mk = r["market"]
        L.append(f"\nMarket (benchmark only, {mk['capture_time']}): pick on {mk['n_with_pick']} games ({mk['n_half_credit']} half credit), accuracy {f(mk['accuracy'])}; "
                 + (f"log loss {mk['logloss']:.4f} vs the model's {mk['model_logloss_same_games']:.4f} on the {mk['n_with_probability']} games with a moneyline; Brier {mk['brier']:.4f}." if mk["logloss"] is not None else "no moneylines."))
    return "\n".join(L) + "\n"
