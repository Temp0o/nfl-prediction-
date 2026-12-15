import math

import numpy as np
import pytest

from nflpred.evaluation import straight_up as SU


def test_wilson_endpoints_solve_the_score_equation_and_the_one_sided_bound_is_the_90_percent_lower_end():
    k, n = 370, 569
    for z in (1.96, SU.Z_ONE_SIDED_95):
        lo, hi = SU.wilson_interval(k, n, z)
        for q in (lo, hi):                                                          # |k/n - q| = z sqrt(q(1-q)/n) at both ends
            assert abs(k / n - q) == pytest.approx(z * math.sqrt(q * (1 - q) / n), rel=1e-9)
        assert lo < k / n < hi
    assert SU.wilson_interval(k, n, SU.Z_ONE_SIDED_95)[0] == pytest.approx(SU.wilson_interval(k, n, SU._z(0.90))[0])


def test_pick_credit_gives_half_at_exactly_one_half_and_refuses_a_missing_probability():
    hw = np.array([True, False, True, False])
    assert SU.pick_credit(hw, [0.7, 0.7, 0.5, 0.2]).tolist() == [1.0, 0.0, 0.5, 1.0]
    with pytest.raises(ValueError):
        SU.pick_credit(hw, [0.7, np.nan, 0.5, 0.2])


def test_mcnemar_exact_matches_the_binomial_tail_and_is_symmetric():
    a = np.array([1] * 3 + [0] * 10 + [1] * 20 + [0] * 5, dtype=float)
    b = np.array([0] * 3 + [1] * 10 + [1] * 20 + [0] * 5, dtype=float)
    r = SU.mcnemar_exact(a, b)
    assert (r["a_only_right"], r["b_only_right"]) == (3, 10)
    assert r["p_two_sided"] == pytest.approx(2 * sum(math.comb(13, i) for i in range(4)) / 2 ** 13)
    assert SU.mcnemar_exact(b, a)["p_two_sided"] == pytest.approx(r["p_two_sided"])
    assert SU.mcnemar_exact(a, a)["p_two_sided"] == 1.0


def _league(n_seasons=4, per=250, acc=0.66, seed=3):
    rng = np.random.default_rng(seed)
    season = np.repeat(np.arange(2009, 2009 + n_seasons), per)
    week = np.tile(np.repeat(np.arange(1, 18), 15)[:per], n_seasons)
    home_won = rng.random(len(season)) < 0.57
    right = rng.random(len(season)) < acc
    p = np.where(right == home_won, 0.5 + rng.uniform(0.01, 0.4, len(season)), 0.5 - rng.uniform(0.01, 0.4, len(season)))
    margin = np.where(home_won, rng.integers(1, 20, len(season)), -rng.integers(1, 20, len(season))).astype(float)
    return margin, p, season, week


def test_the_summary_matches_a_hand_count_excludes_ties_and_splits_home_and_away_consistently():
    margin, p, season, week = _league()
    margin[:7] = 0.0                                                                 # seven ties
    r = SU.straight_up_summary(margin, p, season, week, n_boot=200)
    keep = margin != 0
    right = ((p[keep] > 0.5) == (margin[keep] > 0)).astype(float)
    assert r["n_ties_excluded"] == 7 and r["n"] == keep.sum() and r["accuracy"] == pytest.approx(right.mean())
    assert sum(v["n"] for v in r["by_season"].values()) == r["n"]
    assert sum(v["n"] * v["accuracy"] for v in r["by_season"].values()) == pytest.approx(right.sum())
    ps = r["by_pick_side"]
    assert ps["picked_home"]["n"] + ps["picked_away"]["n"] == r["n"]
    assert ps["picked_home"]["n"] * ps["picked_home"]["accuracy"] + ps["picked_away"]["n"] * ps["picked_away"]["accuracy"] == pytest.approx(right.sum())
    assert r["wilson"]["ci_low"] < r["accuracy"] < r["wilson"]["ci_high"] and r["wilson_one_sided_95_lower"] > r["wilson"]["ci_low"]
    c = r["comparisons"]["always_home"]
    assert c["other_accuracy"] == pytest.approx(r["home_won_share"]) and c["model_minus_other"] == pytest.approx(r["accuracy"] - r["home_won_share"])
    assert c["share_same_pick"] == pytest.approx(ps["picked_home"]["n"] / r["n"])
    assert r["season_t_interval"]["n_seasons"] == 4


def test_met_and_demonstrated_are_different_things_at_the_target():
    n = 1000
    season, week = np.repeat([2022, 2023], n // 2), np.tile(np.arange(500) // 30, 2)
    right = np.zeros(n, bool)
    right[:650] = True                                                                # exactly 65.0%
    margin = np.ones(n)
    p = np.where(right, 0.7, 0.3)
    r = SU.straight_up_summary(margin, p, season, week, n_boot=100)
    assert r["accuracy"] == pytest.approx(0.65) and r["target_met"] and not r["target_demonstrated"]
    right[:700] = True                                                                # 70.0% on 1,000: lower bound about 67.6%
    r = SU.straight_up_summary(margin, np.where(right, 0.7, 0.3), season, week, n_boot=100)
    assert r["target_demonstrated"] and r["wilson_one_sided_95_lower"] == pytest.approx(SU.wilson_interval(700, 1000, SU.Z_ONE_SIDED_95)[0])


def test_the_market_comparison_uses_only_games_with_a_line_and_counts_the_disagreements():
    margin, p, season, week = _league(seed=5)
    mp = np.where(np.arange(len(p)) % 10 == 0, np.nan, np.clip(p + 0.05 * np.sin(np.arange(len(p))), 0.01, 0.99))
    r = SU.straight_up_summary(margin, p, season, week, market_p_home=mp, n_boot=200)
    has = np.isfinite(mp)
    y = margin > 0
    mk_right = ((mp[has] > 0.5) == y[has]).astype(float)
    md_right = ((p[has] > 0.5) == y[has]).astype(float)
    c = r["comparisons"]["market_favourite"]
    assert r["market"]["n_with_line"] == c["n"] == has.sum() and c["other_accuracy"] == pytest.approx(mk_right.mean())
    assert c["model_minus_other"] == pytest.approx(md_right.mean() - mk_right.mean())
    assert c["mcnemar"]["a_only_right"] == int(np.sum((md_right == 1) & (mk_right == 0)))
    assert c["share_same_pick"] == pytest.approx(np.mean((p[has] > 0.5) == (mp[has] > 0.5)))
    md = SU.render_markdown("check", r)
    assert "market_favourite" in md and ("**not demonstrated**" in md) == (not r["target_demonstrated"])
    assert "| season |" in md and "Home/away" in md
