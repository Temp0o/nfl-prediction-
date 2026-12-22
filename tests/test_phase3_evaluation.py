"""S4: distribution scores, window authorisation, the residual table, the market reader's isolation, and the paired placebo. Synthetic data only: nothing is scored
on any real window."""
import math

import numpy as np
import pandas as pd
import pytest

from nflpred.evaluation import distribution as D
from nflpred.evaluation import market, phase3_placebo
from nflpred.evaluation.calibration import gaussian_crps_per_game
from nflpred.models import joint as J


def _data_built() -> bool:
    from nflpred.config import load_config
    from nflpred.data.settings import load_data_cfg
    return (load_data_cfg(load_config()).core_dir / "dim_game.csv.gz").exists()


needs_data = pytest.mark.skipif(not _data_built(), reason="Phase 1 data not built")


def gauss_pool(n=4000, seed=0, rho=0.2, sd=(13.0, 13.5), loc=(0.0, 0.0)):
    rng = np.random.default_rng(seed)
    cov = np.array([[sd[0] ** 2, rho * sd[0] * sd[1]], [rho * sd[0] * sd[1], sd[1] ** 2]])
    r = rng.multivariate_normal(loc, cov, size=n)
    return J.ResidualPool(r[:, 0], r[:, 1])


# ------------------------------------------------------------------ CRPS
def test_empirical_crps_equals_the_brute_force_pairwise_formula():
    rng = np.random.default_rng(1)
    pool = np.sort(rng.normal(0, 7, 60))
    centers = np.array([-3.0, 0.5, 4.0])
    y = np.array([-8.0, 1.0, 12.0])
    got = D.crps_empirical(centers, pool, y)
    for c, yy, g in zip(centers, y, got):
        x = c + pool
        brute = np.mean(np.abs(x - yy)) - 0.5 * np.mean(np.abs(x[:, None] - x[None, :]))
        assert g == pytest.approx(brute, abs=1e-12)


def test_empirical_crps_equals_the_integral_of_the_squared_cdf_difference():
    rng = np.random.default_rng(2)
    pool = np.sort(rng.normal(0, 5, 80))
    y = 2.3
    grid = np.linspace(-60, 60, 600001)
    F = np.searchsorted(pool, grid, side="right") / len(pool)
    integral = np.trapezoid((F - (grid >= y)) ** 2, grid)
    assert D.crps_empirical(np.array([0.0]), pool, np.array([y]))[0] == pytest.approx(integral, abs=2e-3)


def test_gaussian_crps_closed_form_matches_numerical_integration_and_the_large_sample_empirical_value():
    pool = gauss_pool(n=200000, seed=3, rho=0.0)
    d = J.build([1.0], [45.0], pool, "gaussian")
    y = np.array([9.0])
    closed = D.crps_marginal(d, "margin", y)[0]
    mu, sd = d.mean("margin")[0], math.sqrt(pool.cov[0, 0])
    grid = np.linspace(mu - 12 * sd, mu + 12 * sd, 200001)
    F = np.array([0.5 * (1 + math.erf((g - mu) / (sd * math.sqrt(2)))) for g in grid[::50]])
    integral = np.trapezoid((F - (grid[::50] >= 9.0)) ** 2, grid[::50])
    assert closed == pytest.approx(integral, abs=5e-3)
    emp = D.crps_marginal(J.build([1.0], [45.0], pool, "empirical"), "margin", y)[0]
    assert emp == pytest.approx(closed, abs=0.03)                                  # same distribution up to sampling: the two families agree
    assert closed == pytest.approx(gaussian_crps_per_game(y, mu, np.array([sd]))[0])


def test_crps_is_lower_for_the_right_spread_than_for_a_wrong_one():
    rng = np.random.default_rng(4)
    y = rng.normal(0, 13, 4000)
    good = J.build(np.zeros(4000), np.full(4000, 45.0), J.ResidualPool(rng.normal(0, 13, 3000), rng.normal(0, 13, 3000)), "empirical")
    bad = J.build(np.zeros(4000), np.full(4000, 45.0), J.ResidualPool(rng.normal(0, 5, 3000), rng.normal(0, 5, 3000)), "empirical")
    assert D.crps_marginal(good, "margin", y).mean() < D.crps_marginal(bad, "margin", y).mean() - 0.5


# ------------------------------------------------------------------ energy score
def brute_energy(R, e, unbiased):
    ex = np.mean([np.linalg.norm(r - e) for r in R])
    K = len(R)
    pair = sum(np.linalg.norm(R[i] - R[j]) for i in range(K) for j in range(K) if (i != j or not unbiased))
    return ex - 0.5 * pair / (K * (K - 1) if unbiased else K * K)


def test_empirical_energy_score_equals_the_brute_force_v_statistic():
    pool = gauss_pool(n=40, seed=5)
    d = J.build([1.0, -2.0], [44.0, 50.0], pool, "empirical")
    got = D.energy_score_per_game(d, [3.0, -5.0], [41.0, 55.0])
    R = np.stack([pool.r_m, pool.r_t], axis=1)
    for i, (m, t) in enumerate([(3.0, 41.0), (-5.0, 55.0)]):
        e = np.array([m - d.mu_m[i], t - d.mu_t[i]])
        assert got[i] == pytest.approx(brute_energy(R, e, unbiased=False), abs=1e-10)


def test_gaussian_pair_term_is_exact_against_a_large_brute_force_sample_and_special_cases():
    # isotropic: X - X' ~ N(0, 2 s^2 I): E||.|| = sqrt(pi/2) * sqrt(2) * s (Rayleigh mean)
    assert D.gaussian_pair_term(np.eye(2) * 9.0) == pytest.approx(math.sqrt(math.pi / 2.0) * math.sqrt(2.0) * 3.0, rel=1e-12)
    # degenerate-ish and correlated covariances against a 2e6-pair brute-force sample
    for cov in (np.array([[169.0, 15.0], [15.0, 182.0]]), np.array([[170.0, -120.0], [-120.0, 160.0]]), np.array([[300.0, 0.0], [0.0, 20.0]])):
        rng = np.random.default_rng(3)
        x = rng.multivariate_normal([0, 0], cov, size=(2_000_000, 2))
        mc = float(np.linalg.norm(x[:, 0] - x[:, 1], axis=1).mean())
        assert D.gaussian_pair_term(cov) == pytest.approx(mc, rel=2e-3)
    with pytest.raises(ValueError):
        D.gaussian_pair_term(np.array([[1.0, 1.0], [1.0, 1.0]]))


def test_whitened_draws_are_antithetic_with_exact_first_and_second_moments_and_reproducible():
    z = D.whitened_draws(1000, 7)
    assert z.shape == (1000, 2)
    assert np.abs(z.mean(axis=0)).max() < 1e-12
    assert np.allclose(z.T @ z / len(z), np.eye(2), atol=1e-12)
    assert np.array_equal(z, D.whitened_draws(1000, 7)) and not np.array_equal(z, D.whitened_draws(1000, 8))
    cov = np.array([[169.0, 15.0], [15.0, 182.0]])
    sc = D.EnergyScorer(J.GaussianFamily([1.5, -2.0], cov), draws=1000, seed=7)
    assert np.allclose(sc.R.mean(axis=0), [1.5, -2.0], atol=1e-10)
    assert np.allclose(np.cov(sc.R.T, bias=True), cov, atol=1e-8)                    # the family's own moments carry no Monte Carlo error


def test_gaussian_energy_score_has_the_declared_form_and_the_common_random_numbers():
    pool = gauss_pool(n=500, seed=6)
    d = J.build([0.0], [45.0], pool, "gaussian")
    sc = D.EnergyScorer(d.family, draws=60, seed=7)
    assert sc.pair == pytest.approx(D.gaussian_pair_term(d.family.cov))
    got = sc.per_game(np.array([0.0]), np.array([45.0]), np.array([2.0]), np.array([47.0]))[0]
    ex = np.mean([np.linalg.norm(r - np.array([2.0, 2.0])) for r in sc.R])
    assert got == pytest.approx(ex - 0.5 * sc.pair, abs=1e-10)
    assert np.array_equal(sc.R, D.EnergyScorer(d.family, draws=60, seed=7).R)       # same seed, same draws (common random numbers across games and runs)


def test_gaussian_energy_score_monte_carlo_error_is_far_below_the_one_percent_adoption_threshold():
    """The declared tolerance is 0.1% of the score (config/phase3.toml [energy_score]); the 1% adoption rule must never be decided by simulation noise."""
    cov = np.array([[169.0, 15.0], [15.0, 182.0]])
    fam = J.GaussianFamily([0.0, 0.0], cov)
    rng = np.random.default_rng(8)
    e = rng.multivariate_normal([0, 0], cov, size=120)
    args = (np.zeros(120), np.zeros(120), e[:, 0], e[:, 1])
    vals = np.array([D.EnergyScorer(fam, draws=64000, seed=s).per_game(*args).mean() for s in (11, 12, 13)])
    ref = D.EnergyScorer(fam, draws=400_000, seed=99).per_game(*args).mean()          # the same estimator at 6x the draws
    assert np.ptp(vals) / vals.mean() < 0.001                                         # seed-to-seed spread below 0.1%
    assert np.abs(vals - ref).max() / ref < 0.001                                     # and every seed within 0.1% of the high-draw value


def test_energy_score_prefers_the_true_dependence_and_rejects_the_independent_comparator_when_dependence_exists():
    results = {}
    for rho in (0.0, 0.5, -0.5):
        truth = gauss_pool(n=6000, seed=9, rho=rho)
        fresh = gauss_pool(n=1500, seed=10, rho=rho)
        full = J.build(np.zeros(1500), np.full(1500, 45.0), truth, "gaussian")
        ind = J.GamePredictiveDistribution(full.mu_m, full.mu_t, D.independent_comparator(full.family))
        es_full = D.energy_score_per_game(full, fresh.r_m, 45.0 + fresh.r_t, draws=3000).mean()
        es_ind = D.energy_score_per_game(ind, fresh.r_m, 45.0 + fresh.r_t, draws=3000).mean()
        results[rho] = (es_full, es_ind)
    for rho in (0.5, -0.5):
        assert results[rho][1] - results[rho][0] > 0.01                             # the independent comparator is worse when residuals are dependent
    assert abs(results[0.0][1] - results[0.0][0]) < 0.03                            # control: no dependence, no difference


def test_independent_comparator_keeps_the_marginals_exactly_and_removes_the_dependence():
    pool = gauss_pool(n=3000, seed=11, rho=0.6)
    emp = J.EmpiricalFamily(pool)
    ind = D.independent_comparator(emp)
    assert np.array_equal(np.sort(ind.pool.r_m), np.sort(pool.r_m)) and np.array_equal(np.sort(ind.pool.r_t), np.sort(pool.r_t))
    assert abs(np.corrcoef(ind.pool.r_m, ind.pool.r_t)[0, 1]) < 0.05 < 0.5 < np.corrcoef(pool.r_m, pool.r_t)[0, 1]
    g = D.independent_comparator(J.GaussianFamily.from_pool(pool))
    assert g.cov[0, 1] == 0.0 and g.cov[0, 0] == pytest.approx(pool.cov[0, 0])


# ------------------------------------------------------------------ interval score, coverage, PIT
def test_interval_score_matches_the_definition():
    assert D.interval_score(0.0, 10.0, 5.0, 0.8)[()] == pytest.approx(10.0)
    assert D.interval_score(0.0, 10.0, -3.0, 0.8)[()] == pytest.approx(10.0 + (2 / 0.2) * 3.0)
    assert D.interval_score(0.0, 10.0, 14.0, 0.5)[()] == pytest.approx(10.0 + (2 / 0.5) * 4.0)
    assert D.covered(0.0, 10.0, 10.0)[()] == 1.0 and D.covered(0.0, 10.0, 10.0001)[()] == 0.0


@pytest.mark.parametrize("family", ["gaussian", "empirical"])
def test_calibrated_forecasts_cover_at_the_nominal_rate_within_binomial_tolerance_and_a_miscalibrated_one_does_not(family):
    pool = gauss_pool(n=20000, seed=12, rho=0.1)
    fresh = gauss_pool(n=20000, seed=13, rho=0.1)
    d = J.build(np.zeros(20000), np.full(20000, 45.0), pool, family)
    for which, y in (("margin", fresh.r_m), ("total", 45.0 + fresh.r_t)):
        for level in (0.5, 0.8, 0.9):
            lo, hi = d.interval(which, level)
            assert D.coverage_within(D.covered(lo, hi, y), level, 2.0), (family, which, level, D.coverage_z(D.covered(lo, hi, y), level))
    narrow = J.build(np.zeros(20000), np.full(20000, 45.0), J.ResidualPool(pool.r_m * 0.6, pool.r_t * 0.6), family)       # over-confident spread
    lo, hi = narrow.interval("margin", 0.8)
    assert not D.coverage_within(D.covered(lo, hi, fresh.r_m), 0.8, 3.0)


def test_pit_of_a_calibrated_forecast_is_flat_and_of_a_miscalibrated_one_is_not():
    pool = gauss_pool(n=20000, seed=14)
    fresh = gauss_pool(n=20000, seed=15)
    d = J.build(np.zeros(20000), np.full(20000, 45.0), pool, "gaussian")
    h = D.pit_histogram(D.pit(d, "margin", fresh.r_m))
    assert np.allclose(h, 0.1, atol=0.012)
    shifted = D.pit_histogram(D.pit(d, "margin", fresh.r_m + 8.0))
    assert shifted[-1] > 0.2 and shifted[0] < 0.04 and shifted[-1] > 5 * shifted[0]          # analytic: 0.255 and 0.029 for a +8 shift at sd 13


# ------------------------------------------------------------------ dependence diagnostics
def test_dependence_report_recovers_planted_linear_and_nonlinear_dependence():
    rng = np.random.default_rng(16)
    n = 3000
    groups = np.repeat([f"2012-{w}" for w in range(1, 21)], n // 20)
    rm = rng.normal(0, 13, n)
    lin = 0.35 * rm + rng.normal(0, 12.7, n)
    non = 0.08 * (rm ** 2 - 169.0) + rng.normal(0, 8, n)
    ind = rng.normal(0, 13, n)
    r_lin = D.dependence_report(rm, lin, groups, n_boot=300, level=0.95, seed=1)
    r_non = D.dependence_report(rm, non, groups, n_boot=300, level=0.95, seed=1)
    r_ind = D.dependence_report(rm, ind, groups, n_boot=300, level=0.95, seed=1)
    assert r_lin["corr_pearson"]["ci_low"] > 0.15 and r_lin["corr_spearman"] > 0.15
    assert abs(r_non["corr_pearson"]["value"]) < 0.08 and r_non["corr_rm2_rt"]["ci_low"] > 0.3 and r_non["share_rt_positive_given_big_abs_rm"] > 0.8
    lo, hi = r_ind["corr_pearson"]["ci_low"], r_ind["corr_pearson"]["ci_high"]
    assert lo < 0 < hi and r_ind["corr_rm2_rt"]["ci_low"] < 0 < r_ind["corr_rm2_rt"]["ci_high"]       # control: independent residuals show nothing
    assert r_lin["cov_home_away"]["value"] == pytest.approx(np.cov((lin + rm) / 2, (lin - rm) / 2)[0, 1])


def test_spearman_handles_ties_and_matches_pearson_of_ranks():
    x = np.array([1, 2, 2, 3, 4, 4, 4, 9.0])
    y = np.array([2, 1, 3, 3, 8, 7, 9, 20.0])
    ranks = lambda a: pd.Series(a).rank(method="average").to_numpy()
    assert D.spearman(x, y) == pytest.approx(np.corrcoef(ranks(x), ranks(y))[0, 1])


def test_cluster_bootstrap_resamples_whole_clusters_and_keeps_the_pairing():
    rng = np.random.default_rng(17)
    groups = np.repeat(np.arange(30), 20)
    a = rng.normal(size=600)
    b = a.copy()
    r = D.cluster_bootstrap_stat([a, b], groups, D.pearson, n_boot=200, level=0.95, seed=3)
    assert r["value"] == pytest.approx(1.0) and r["ci_low"] > 0.999                  # a perfectly paired pair stays perfectly correlated in every resample
    broken = D.cluster_bootstrap_stat([a, rng.permutation(b)], groups, D.pearson, n_boot=200, level=0.95, seed=3)
    assert broken["ci_low"] < 0 < broken["ci_high"]


# ------------------------------------------------------------------ the market reader's arithmetic (its token gating is in test_phase3_splits.py)
def test_devig_moneyline_arithmetic():
    assert market.american_to_prob(np.array([-150.0, 130.0])) == pytest.approx([0.6, 100 / 230])
    p = market.devig_home_win(np.array([-150.0]), np.array([130.0]))[0]
    assert p == pytest.approx(0.6 / (0.6 + 100 / 230)) and 0.5 < p < 0.6
    assert np.isnan(market.devig_home_win(np.array([np.nan]), np.array([130.0]))[0])


@needs_data
@pytest.mark.data
def test_the_spread_sign_convention_positive_means_home_favoured_on_a_warmup_season():
    """Checked on 1999, a season that is only ever a warm-up (never scored), against its realised margins: a positive spread must go with positive margins."""
    from nflpred.config import load_config
    from nflpred.data.pregame import PregameData
    from nflpred.data.schema import read_table, table_path
    from nflpred.data.settings import load_data_cfg
    from nflpred.data.tables.dims import MARKET_LINES
    cfg = load_config()
    dcfg = load_data_cfg(cfg)
    lines = read_table(table_path(dcfg.market_dir, MARKET_LINES), MARKET_LINES)
    lines = lines[lines["season"] == 1999]
    dg = PregameData(cfg, dcfg).table("dim_game")
    dg = dg[dg["season"] == 1999][["game_id", "home_score", "away_score"]]
    j = lines.merge(dg, on="game_id").dropna(subset=["spread_line", "home_score", "away_score"])
    assert len(j) > 200 and np.corrcoef(j["spread_line"], j["home_score"] - j["away_score"])[0, 1] > 0.3


@needs_data
@pytest.mark.data
def test_the_moneyline_orientation_agrees_with_the_spread_sign_on_warmup_seasons():
    """2006-2008 are only ever warm-up seasons, and this uses no outcome: the home team is the favourite (a more negative price) exactly when the spread says home favoured."""
    from nflpred.config import load_config
    from nflpred.data.schema import read_table, table_path
    from nflpred.data.settings import load_data_cfg
    from nflpred.data.tables.dims import MARKET_LINES
    lines = read_table(table_path(load_data_cfg(load_config()).market_dir, MARKET_LINES), MARKET_LINES)
    d = lines[lines["season"].between(2006, 2008)].dropna(subset=["spread_line", "home_moneyline", "away_moneyline"])
    d = d[d["spread_line"] != 0]
    agree = ((d["spread_line"] > 0) == (d["home_moneyline"] < d["away_moneyline"])).mean()
    assert len(d) > 500 and agree > 0.97


def test_market_forecasts_use_the_home_positive_margin_the_total_line_and_the_identities():
    lines = pd.DataFrame({"game_id": ["a", "b"], "season": [2009, 2009], "week": [1, 1], "spread_line": [3.0, -7.0], "total_line": [44.0, 51.5],
                          "home_moneyline": [-150.0, 280.0], "away_moneyline": [130.0, -340.0]})
    f = market.market_forecasts(lines)
    assert f["mu_m"].tolist() == [3.0, -7.0] and f["mu_t"].tolist() == [44.0, 51.5]                  # positive spread = home favoured = positive expected margin
    assert f["mu_h"].tolist() == [23.5, 22.25] and f["mu_a"].tolist() == [20.5, 29.25]
    assert f["p_home"][0] > 0.5 > f["p_home"][1]


# ------------------------------------------------------------------ the paired placebo
def test_the_placebo_permutes_score_pairs_within_each_season_so_margin_and_total_move_together():
    rng = np.random.default_rng(19)
    rows = []
    for s in (2009, 2010):
        for i in range(120):
            rows.append({"game_id": f"{s}_{i:03d}", "season": s, "home_score": int(rng.integers(3, 45)), "away_score": int(rng.integers(0, 40))})
    df = pd.DataFrame(rows)
    p = phase3_placebo.permute_score_pairs(df, seed=5)
    assert (p["margin"] == p["home_score"] - p["away_score"]).all() and (p["total"] == p["home_score"] + p["away_score"]).all()
    for s in (2009, 2010):
        a, b = df[df["season"] == s], p[p["season"] == s]
        assert sorted(zip(a["home_score"], a["away_score"])) == sorted(zip(b["home_score"], b["away_score"]))        # the same pairs, reassigned within the season
    assert (p["home_score"] != df["home_score"]).mean() > 0.9
    shuffled = df.sample(frac=1.0, random_state=1)
    q = phase3_placebo.permute_score_pairs(shuffled, seed=5).sort_values("game_id").reset_index(drop=True)
    assert q[["home_score", "away_score"]].equals(p.sort_values("game_id").reset_index(drop=True)[["home_score", "away_score"]])   # independent of row order
    assert abs(np.corrcoef(df["home_score"], p["home_score"])[0, 1]) < 0.3


def test_a_model_with_real_skill_loses_it_on_the_permuted_pairs_and_the_control_keeps_it():
    """The placebo contract: a predictor that uses the game's real strength signal beats the constant on real outcomes and ties or loses on the permuted ones."""
    rng = np.random.default_rng(20)
    n = 6000
    df = pd.DataFrame({"game_id": [f"2012_{i:05d}" for i in range(n)], "season": 2012})
    signal = rng.normal(0, 6, n)                                                     # the pre-game strength signal a model would estimate
    df["home_score"] = np.round(np.clip(24 + signal / 2 + rng.normal(0, 8, n), 0, None))
    df["away_score"] = np.round(np.clip(21 - signal / 2 + rng.normal(0, 8, n), 0, None))
    df["margin"] = df["home_score"] - df["away_score"]
    pred = signal
    rmse = lambda y, p: float(np.sqrt(np.mean((y - p) ** 2)))
    real_gain = rmse(df["margin"], df["margin"].mean()) - rmse(df["margin"], df["margin"].mean() + 0.85 * (pred - pred.mean()))
    pl = phase3_placebo.permute_score_pairs(df, seed=3)
    placebo_gain = rmse(pl["margin"], pl["margin"].mean()) - rmse(pl["margin"], pl["margin"].mean() + 0.85 * (pred - pred.mean()))
    assert real_gain > 0.5 and placebo_gain < 0.0                                    # the placebo gain is negative: the predictor now adds noise
