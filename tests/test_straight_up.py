import math

import numpy as np
import pandas as pd
import pytest

from nflpred.evaluation import straight_up as SU


def _sf_brute(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def test_binomial_tail_matches_the_exact_sum():
    for k, n, p in ((3, 10, 0.3), (40, 60, 0.65), (0, 5, 0.5), (60, 60, 0.9)):
        assert SU.binom_sf(k, n, p) == pytest.approx(_sf_brute(k, n, p), rel=1e-10, abs=1e-14)


def test_clopper_pearson_endpoints_solve_the_tail_equations():
    k, n = 370, 569
    lo, hi = SU.clopper_pearson(k, n, 0.025, 0.025)
    assert SU.binom_sf(k, n, lo) == pytest.approx(0.025, rel=1e-6)                   # P(X >= k | lo) = alpha/2
    assert 1 - SU.binom_sf(k + 1, n, hi) == pytest.approx(0.025, rel=1e-6)           # P(X <= k | hi) = alpha/2
    assert lo < k / n < hi
    w = SU.wilson_interval(k, n, 1.96)
    assert hi - lo > w[1] - w[0]                                                      # exact is (slightly) wider than Wilson here
    assert SU.clopper_pearson(0, 20, 0.025, 0.025)[0] == 0.0 and SU.clopper_pearson(20, 20, 0.025, 0.025)[1] == 1.0


def test_the_exact_demonstration_threshold_matches_the_advisors_power_table():
    """Design section 3: the smallest x with P(X >= x | 0.65) <= 0.05; at n = 569 that is 0.684 of the games."""
    n = 569
    xc = next(x for x in range(n + 1) if SU.binom_sf(x, n, 0.65) <= 0.05)
    assert round(xc / n, 3) == 0.684
    assert SU.clopper_pearson(xc, n, 0.05, 0.05)[0] >= 0.65 > SU.clopper_pearson(xc - 1, n, 0.05, 0.05)[0]


def test_model_pick_home_at_one_half_and_market_pick_rules():
    hw = np.array([True, False, True, False])
    assert SU.model_pick_credit(hw, [0.7, 0.7, 0.5, 0.5]).tolist() == [1.0, 0.0, 1.0, 0.0]
    with pytest.raises(ValueError):
        SU.model_pick_credit(hw, [0.7, np.nan, 0.5, 0.2])
    # spread sign first; pick'em -> moneyline; pick'em with no usable moneyline -> half; nothing at all -> NaN
    sp = np.array([3.0, -2.5, 0.0, 0.0, np.nan])
    mp = np.array([0.2, 0.9, 0.4, 0.5, np.nan])
    got = SU.market_pick_credit(np.array([True, True, False, True, True]), mp, sp)
    assert got[:4].tolist() == [1.0, 0.0, 1.0, 0.5] and np.isnan(got[4])
    assert SU.market_pick_credit(np.array([True]), np.array([0.6]))[0] == 1.0             # no spread: the moneyline decides


def test_mcnemar_exact_matches_the_binomial_tail_and_is_symmetric():
    a = np.array([1] * 3 + [0] * 10 + [1] * 20 + [0] * 5, dtype=float)
    b = np.array([0] * 3 + [1] * 10 + [1] * 20 + [0] * 5, dtype=float)
    r = SU.mcnemar_exact(a, b)
    assert (r["a_only_right"], r["b_only_right"]) == (3, 10)
    assert r["p_two_sided"] == pytest.approx(2 * sum(math.comb(13, i) for i in range(4)) / 2 ** 13)
    assert SU.mcnemar_exact(b, a)["p_two_sided"] == pytest.approx(r["p_two_sided"])
    assert SU.mcnemar_exact(a, a)["p_two_sided"] == 1.0


def test_labels_follow_the_rule_and_development_data_gets_none():
    L = lambda acc, lo1, blo, hi2, tier="prospective", prim=True: SU.label(acc, lo1, blo, hi2, 0.65, tier, prim)
    assert L(0.70, 0.66, 0.66, 0.74) == "prospective: DEMONSTRATED"
    assert L(0.70, 0.66, 0.64, 0.74) == "prospective: MET (point estimate only)"          # both lower bounds are needed
    assert L(0.64, 0.61, 0.61, 0.67) == "prospective: NOT MET, consistent with target"
    assert L(0.60, 0.57, 0.57, 0.64) == "prospective: REFUTED"
    assert L(0.70, 0.66, 0.66, 0.74, "retrospective", False) == "retrospective: lower bound \u2265 65% (does not satisfy the requirement)"
    assert L(0.70, 0.66, 0.66, 0.74, "development", False) is None
    with pytest.raises(ValueError):
        L(0.7, 0.6, 0.6, 0.8, "confirm", False)


def _league(n_seasons=5, per=250, acc=0.66, seed=3):
    rng = np.random.default_rng(seed)
    season = np.repeat(np.arange(2009, 2009 + n_seasons), per)
    week = np.tile(np.repeat(np.arange(1, 18), 15)[:per], n_seasons)
    home_won = rng.random(len(season)) < 0.57
    right = rng.random(len(season)) < acc
    p = np.where(right == home_won, 0.5 + rng.uniform(0.01, 0.4, len(season)), 0.5 - rng.uniform(0.01, 0.4, len(season)))
    margin = np.where(home_won, rng.integers(1, 20, len(season)), -rng.integers(1, 20, len(season))).astype(float)
    playoff = (week >= 17)
    return margin, p, season, week, playoff


def test_the_summary_matches_a_hand_count_excludes_ties_and_splits_consistently():
    margin, p, season, week, po = _league()
    margin[:7] = 0.0
    r = SU.straight_up_summary(margin, p, season, week, tier="development", is_playoff=po, n_boot=200)
    keep = margin != 0
    right = ((p[keep] >= 0.5) == (margin[keep] > 0)).astype(float)
    assert r["n_ties_excluded"] == 7 and r["n"] == keep.sum() and r["correct"] == right.sum() and r["accuracy"] == pytest.approx(right.mean())
    assert r["accuracy_ties_as_half"] == pytest.approx((right.sum() + 3.5) / len(margin))
    assert r["label"] is None and r["season_t_interval"]["n_seasons"] == 5
    for split in ("by_pick_side", "by_actual_winner", "by_game_type"):
        parts = list(r[split].values())
        assert sum(x["n"] for x in parts) == r["n"]
        assert sum(x["n"] * (x["accuracy"] or 0) for x in parts) == pytest.approx(right.sum())
    assert sum(b["n"] for b in r["by_confidence_band"]) == r["n"]
    assert sum(v["n"] for v in r["by_season"].values()) == r["n"]
    c = r["comparisons"]["always_home"]
    assert c["other_accuracy"] == pytest.approx(r["home_won_share"]) and c["model_minus_other"] == pytest.approx(r["accuracy"] - r["home_won_share"])
    assert c["share_same_pick"] == pytest.approx(r["by_pick_side"]["picked_home"]["n"] / r["n"])
    assert r["exact"]["ci_low"] < r["exact_one_sided_95_lower"] < r["accuracy"] < r["exact"]["ci_high"]


def test_a_season_t_interval_is_not_shown_with_fewer_than_five_seasons():
    margin, p, season, week, po = _league(n_seasons=3)
    assert SU.straight_up_summary(margin, p, season, week, tier="retrospective", n_boot=100)["season_t_interval"] is None


def test_met_demonstrated_and_the_label_at_the_target():
    n = 1000
    season, week = np.repeat([2022, 2023], n // 2), np.tile(np.arange(500) // 30, 2)
    order = np.random.default_rng(1).permutation(n)                                   # right picks spread over the weeks, so clusters are not all-right or all-wrong
    right = np.zeros(n, bool)
    right[order[:650]] = True
    margin = np.ones(n)
    r = SU.straight_up_summary(margin, np.where(right, 0.7, 0.3), season, week, tier="prospective", primary_tier=True, n_boot=200)
    assert r["accuracy"] == pytest.approx(0.65) and r["target_met_point_estimate"] and r["label"] == "prospective: MET (point estimate only)"
    right[order[:700]] = True
    r = SU.straight_up_summary(margin, np.where(right, 0.7, 0.3), season, week, tier="prospective", primary_tier=True, n_boot=200)
    assert r["cluster_bootstrap"]["one_sided_95_lower"] > 0.65 and r["label"] == "prospective: DEMONSTRATED" and r["exact_one_sided_95_lower"] == pytest.approx(SU.clopper_pearson(700, 1000, 0.05, 0.05)[0])


def test_the_market_comparison_uses_only_games_with_a_pick_and_counts_the_disagreements():
    margin, p, season, week, po = _league(seed=5)
    idx = np.arange(len(p))
    mp = np.where(idx % 10 == 0, np.nan, np.clip(p + 0.05 * np.sin(idx), 0.01, 0.99))
    sp = np.where(idx % 7 == 0, np.nan, np.where(mp > 0.5, 3.0, -3.0))
    r = SU.straight_up_summary(margin, p, season, week, tier="development", market_p_home=mp, market_spread=sp, n_boot=200)
    y = margin > 0
    mk = SU.market_pick_credit(y, mp, sp)
    has = np.isfinite(mk)
    md = ((p >= 0.5) == y).astype(float)
    c = r["comparisons"]["market_favourite"]
    assert r["market"]["n_with_pick"] == c["n"] == has.sum() and c["other_accuracy"] == pytest.approx(mk[has].mean())
    assert c["model_minus_other"] == pytest.approx(md[has].mean() - mk[has].mean())
    assert c["mcnemar"]["a_only_right"] == int(np.sum((md[has] == 1) & (mk[has] == 0)))
    fav_home = SU.market_pick_credit(np.ones(len(y), bool), mp, sp) == 1.0
    assert c["share_same_pick"] == pytest.approx(np.mean((p[has] >= 0.5) == fav_home[has]))
    text = SU.render_markdown("check", r)
    assert "market_favourite" in text and "no label (development data" in text and "| season |" in text and "Home/away" in text


def test_a_retrospective_result_never_satisfies_the_requirement_even_when_marked_primary():
    assert SU.label(0.70, 0.66, 0.66, 0.74, 0.65, "retrospective", True) == "retrospective: lower bound \u2265 65% (does not satisfy the requirement)"
    assert SU.label(0.70, 0.66, 0.66, 0.74, 0.65, "prospective", True) == "prospective: DEMONSTRATED"


def test_the_one_sided_level_is_a_parameter_and_the_bootstrap_bound_is_one_sided():
    margin, p, season, week, po = _league(seed=11)
    r5 = SU.straight_up_summary(margin, p, season, week, tier="prospective", primary_tier=True, n_boot=400)
    r2 = SU.straight_up_summary(margin, p, season, week, tier="prospective", primary_tier=True, n_boot=400, alpha_one_sided=0.02)
    k, n = r5["correct"], r5["n"]
    assert r5["alpha_one_sided"] == 0.05 and r2["alpha_one_sided"] == 0.02
    assert r5["exact_one_sided_95_lower"] == pytest.approx(SU.clopper_pearson(k, n, 0.05, 0.05)[0])
    assert r2["exact_one_sided_95_lower"] == pytest.approx(SU.clopper_pearson(k, n, 0.02, 0.02)[0])
    assert r2["exact_one_sided_95_lower"] < r5["exact_one_sided_95_lower"]
    b5, b2 = r5["cluster_bootstrap"], r2["cluster_bootstrap"]
    assert b2["one_sided_95_lower"] < b5["one_sided_95_lower"]
    assert b5["one_sided_95_lower"] > b5["ci_low"]                       # the 5th percentile, not the two-sided 2.5th
    assert "One-sided 98% lower bounds" in SU.render_markdown("x", r2)
    with pytest.raises(ValueError):
        SU.straight_up_summary(margin, p, season, week, tier="prospective", n_boot=50, alpha_one_sided=0.5)


def test_the_bootstrap_clusters_by_season_and_week():
    # in each (season, week) every pick is right or every pick is wrong; season 1 is right in even weeks, season 2 in odd weeks
    season = np.repeat([2027, 2028], 160)
    week = np.tile(np.repeat(np.arange(1, 11), 16), 2)
    right = np.where(season == 2027, week % 2 == 0, week % 2 == 1)
    margin = np.full(len(season), 7.0)
    p = np.where(right, 0.7, 0.3)
    r = SU.straight_up_summary(margin, p, season, week, tier="development", n_boot=2000)
    cb, ex = r["cluster_bootstrap"], r["exact"]
    assert r["accuracy"] == 0.5
    assert (cb["ci_high"] - cb["ci_low"]) > 2 * (ex["ci_high"] - ex["ci_low"])   # 20 clusters of 16, not 320 independent games, and not 10 week-only clusters


def test_share_same_pick_ignores_games_where_the_market_has_no_side():
    margin = np.array([3.0, -3.0, 5.0, -5.0])
    p = np.array([0.6, 0.4, 0.6, 0.4])
    r = SU.straight_up_summary(margin, p, np.full(4, 2027), np.arange(1, 5), tier="development", market_p_home=np.array([0.6, 0.4, 0.5, 0.5]),
                               market_spread=np.array([3.0, -3.0, 0.0, 0.0]), n_boot=50)        # positive = home favoured
    c = r["comparisons"]["market_favourite"]
    assert c["n"] == 4 and c["share_same_pick"] == 1.0                    # the two pick'em games are not counted as 'market picked away'


# ------------------------------------------------------------------ review rev8 (fresh re-review of the rev6 fixes)
def _counted(n, right, seasons=1):
    """n non-tie games (home won every one), the first `right` picked correctly; weeks spread so the bootstrap has clusters."""
    margin = np.full(n, 7.0)
    p = np.where(np.arange(n) < right, 0.7, 0.3)
    season = np.repeat(np.arange(2027, 2027 + seasons), -(-n // seasons))[:n]
    return margin, p, season, (np.arange(n) % 17) + 1


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_game_without_a_finite_result_is_refused_not_scored_as_an_away_win(bad):
    margin, p, season, week = _counted(20, 14)
    margin[3] = bad
    with pytest.raises(ValueError, match="finite"):
        SU.straight_up_summary(margin, p, season, week, tier="prospective", n_boot=20)
    nullable = pd.Series(margin, dtype="Float64")
    nullable[3] = pd.NA
    with pytest.raises(ValueError, match="finite"):
        SU.straight_up_summary(nullable, p, season, week, tier="prospective", n_boot=20)


def test_ties_only_and_impossible_probabilities_are_refused():
    margin, p, season, week = _counted(10, 7)
    with pytest.raises(ValueError, match="non-tie"):
        SU.straight_up_summary(np.zeros(10), p, season, week, tier="development", n_boot=20)
    with pytest.raises(ValueError, match="probability"):
        SU.straight_up_summary(margin, np.where(p > 0.5, 1.7, p), season, week, tier="development", n_boot=20)


def test_the_refuted_boundary_does_not_move_with_the_reporting_level():
    margin, p, season, week = _counted(570, 347)                       # exact two-sided 95% upper bound 0.6491 < 0.65; at 99% it would be 0.661
    for level in (0.95, 0.99):
        r = SU.straight_up_summary(margin, p, season, week, tier="prospective", primary_tier=True, n_boot=50, level=level)
        assert r["label"] == "prospective: REFUTED" and r["exact_95_upper_for_label"] < 0.65
    assert r["exact"]["ci_high"] > 0.65                                 # the 99% interval itself still reaches 0.65


def test_the_headline_names_the_target_actually_used_and_the_exact_one_sided_level():
    margin, p, season, week = _counted(200, 150)
    r = SU.straight_up_summary(margin, p, season, week, tier="prospective", primary_tier=True, n_boot=50, target=0.60, alpha_one_sided=0.025)
    text = SU.render_markdown("x", r)
    assert "60% target" in text and "65% target" not in text and "One-sided 97.5% lower bounds" in text


def test_label_boundaries_are_inclusive_at_exactly_the_target():
    L = lambda acc, lo1, blo, hi2: SU.label(acc, lo1, blo, hi2, 0.65, "prospective", True)
    assert L(0.70, 0.65, 0.65, 0.74) == "prospective: DEMONSTRATED"
    assert L(0.70, 0.65, 0.6499999, 0.74) == "prospective: MET (point estimate only)"
    assert L(0.65, 0.60, 0.60, 0.70) == "prospective: MET (point estimate only)"
    assert L(0.62, 0.58, 0.58, 0.65) == "prospective: NOT MET, consistent with target"
    assert L(0.62, 0.58, 0.58, 0.6499999999) == "prospective: REFUTED"


def test_the_season_t_interval_uses_the_t_quantile_for_the_number_of_seasons_beyond_fifteen():
    margin, p, season, week, po = _league(n_seasons=20, per=60, seed=5)
    r = SU.straight_up_summary(margin, p, season, week, tier="development", n_boot=20)
    t = r["season_t_interval"]
    v = np.array([r["by_season"][q]["accuracy"] for q in r["by_season"]])
    half = (t["ci_high"] - t["ci_low"]) / 2
    assert t["n_seasons"] == 20 and half == pytest.approx(2.093 * v.std(ddof=1) / np.sqrt(20), rel=1e-3)     # t(0.975, 19) = 2.093


# ---- hardening: half-credit McNemar, input validation, edge cases ----

def test_mcnemar_leaves_half_credit_pairs_out_of_the_discordant_counts():
    r = SU.mcnemar_exact([1, .5, .5, 0], [0, 0, 1, .5])
    assert (r["a_only_right"], r["b_only_right"], r["p_two_sided"]) == (1, 0, 1.0)
    assert r["n_half_credit_pairs_excluded"] == 3
    assert SU.mcnemar_exact([.5] * 3, [.5] * 3) == {"a_only_right": 0, "b_only_right": 0, "p_two_sided": 1.0, "n_half_credit_pairs_excluded": 0}


def test_market_pick_credit_half_credit_grid_and_refusals():
    out = SU.market_pick_credit([True, False, True, True, False], [np.nan, np.nan, 0.5, np.nan, np.nan], [0, 0, np.nan, np.nan, np.nan])
    assert out[:3].tolist() == [0.5, 0.5, 0.5] and np.isnan(out[3:]).all()           # spread 0 + NaN moneyline; NaN spread + exact 0.5; both NaN
    with pytest.raises(ValueError, match="probability"):
        SU.market_pick_credit([True], [1.5], [np.nan])
    with pytest.raises(ValueError, match="probability"):
        SU.market_pick_credit([True], [-0.1])
    with pytest.raises(ValueError, match="length"):
        SU.market_pick_credit([True, False], [0.6], None)
    with pytest.raises(ValueError, match="length"):
        SU.market_pick_credit([True, False], [0.6, 0.4], [3.0])


def _args(n=10):
    return dict(margin=[7, 7, -3, -3, 5, 5, 5, 5, -1, -1][:n], p_home=[.5, .9, .5, .2, .6, .6, .7, .4, .4, .6][:n], season=[2020] * n, week=list(range(n)), tier="retrospective")


@pytest.mark.parametrize("kw,match", [({"market_p_home": [0.5] * 5}, "length"), ({"market_spread": [1.0] * 11}, "length"), ({"n_boot": 0}, "n_boot"),
                                      ({"target": 1.5}, "target"), ({"target": 0}, "target"), ({"level": 1.5}, "level"), ({"level": 0}, "level"),
                                      ({"alpha_one_sided": 0}, "alpha")])
def test_summary_refuses_bad_arguments(kw, match):
    with pytest.raises(ValueError, match=match):
        SU.straight_up_summary(**_args(), n_boot=kw.pop("n_boot", 50), **kw)


def test_summary_p_exactly_one_half_picks_home_and_spread_only_market_works():
    r = SU.straight_up_summary(**_args(), n_boot=50, market_spread=[3.0, 3.0, -2.0, -2.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0])
    assert r["n_exact_half_probability"] == 2 and r["n"] == 10 and r["correct"] == 7
    assert r["market"]["logloss"] is None and r["market"]["n_with_probability"] == 0
    assert r["comparisons"]["market_favourite"]["n"] == 10
    assert "n_half_credit_pairs_excluded" in r["comparisons"]["market_favourite"]["mcnemar"]
    SU.render_markdown("t", r)
