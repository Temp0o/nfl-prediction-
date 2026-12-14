"""S3: the joint (margin, total) predictive distribution. Identities, planted-truth recovery, nesting and monotonicity, the withheld gate, and the T1 readout.

Everything uses synthetic data: no real outcome is read and nothing is scored on any window."""
import math

import numpy as np
import pandas as pd
import pytest

from nflpred.features import ratings, team_points
from nflpred.models import game_model as G
from nflpred.models import joint as J

FAMILIES = ("gaussian", "empirical")
COV = np.array([[170.0, 15.0], [15.0, 190.0]])


def pool_from(rho: float, n: int = 40000, seed: int = 0, sd_m: float = 13.0, sd_t: float = 13.5, loc=(0.0, 0.0)) -> J.ResidualPool:
    rng = np.random.default_rng(seed)
    cov = np.array([[sd_m ** 2, rho * sd_m * sd_t], [rho * sd_m * sd_t, sd_t ** 2]])
    r = rng.multivariate_normal(loc, cov, size=n)
    return J.ResidualPool(r[:, 0], r[:, 1])


MU_M = np.array([-10.0, -3.0, 0.0, 2.5, 7.0])
MU_T = np.array([38.0, 44.0, 47.0, 41.0, 52.0])


# ------------------------------------------------------------------ identities
def test_home_and_away_means_reproduce_the_margin_and_total_exactly():
    h, a = J.points_from_means(MU_M, MU_T)
    assert np.allclose(h - a, MU_M, atol=1e-12) and np.allclose(h + a, MU_T, atol=1e-12)
    m, t = J.means_from_points(h, a)
    assert np.allclose(m, MU_M) and np.allclose(t, MU_T)


@pytest.mark.parametrize("family", FAMILIES)
def test_every_draw_satisfies_the_identities_and_the_means_agree(family):
    d = J.build(MU_M, MU_T, pool_from(0.2), family, joint_released=True)
    x = d.draw(40000, np.random.default_rng(1))                                    # (k, games, 2): (M*, T*)
    h, a = J.points_from_means(x[..., 0], x[..., 1])
    assert np.allclose(J.means_from_points(h, a)[0], x[..., 0], atol=1e-10) and np.allclose(J.means_from_points(h, a)[1], x[..., 1], atol=1e-10)
    assert np.allclose(h - a, x[..., 0], atol=1e-10) and np.allclose(h + a, x[..., 1], atol=1e-10)
    for which, draw in (("margin", x[..., 0]), ("total", x[..., 1]), ("home", h), ("away", a)):
        assert np.allclose(d.mean(which), draw.mean(axis=0), atol=0.35)            # location included, Monte Carlo tolerance (se about 0.07)
    assert np.allclose(d.mean("home") - d.mean("away"), d.mean("margin"), atol=1e-12)
    assert np.allclose(d.mean("home") + d.mean("away"), d.mean("total"), atol=1e-12)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("rho", [0.0, 0.3, -0.3])
def test_implied_home_away_variances_and_covariance_match_the_sampled_values(family, rho):
    pool = pool_from(rho, n=60000)
    d = J.build(MU_M, MU_T, pool, family, joint_released=True)
    imp = d.implied()
    assert imp["var_home"] == pytest.approx((imp["var_margin"] + imp["var_total"] + 2 * imp["cov_margin_total"]) / 4)
    assert imp["cov_home_away"] == pytest.approx((imp["var_total"] - imp["var_margin"]) / 4)
    x = d.draw(60000, np.random.default_rng(2))[:, 0, :]
    h, a = (x[:, 1] + x[:, 0]) / 2.0, (x[:, 1] - x[:, 0]) / 2.0
    assert np.var(h, ddof=1) == pytest.approx(imp["var_home"], rel=0.03)
    assert np.var(a, ddof=1) == pytest.approx(imp["var_away"], rel=0.03)
    assert np.cov(h, a)[0, 1] == pytest.approx(imp["cov_home_away"], abs=1.5)


# ------------------------------------------------------------------ planted dependence is recovered
@pytest.mark.parametrize("rho", [0.0, 0.3, -0.3])
@pytest.mark.parametrize("family", FAMILIES)
def test_planted_correlation_is_recovered_and_the_independent_comparator_is_rejected_when_it_should_be(rho, family):
    pool = pool_from(rho, n=60000, seed=3)
    d = J.build([0.0], [45.0], pool, family, joint_released=True)
    assert d.implied()["corr_margin_total"] == pytest.approx(rho, abs=0.02)
    # (a) the joint region built from the dependence-preserving family reaches nominal coverage on fresh data with the SAME planted dependence
    fresh = pool_from(rho, n=60000, seed=4)
    for level in (0.5, 0.8, 0.9):
        assert np.mean(d.region_contains(level, fresh.r_m[:, None], 45.0 + fresh.r_t[:, None])) == pytest.approx(level, abs=0.012)
    # (b) a joint event: for a zero-centred bivariate normal P(M > 0, T > 45) = 1/4 + asin(rho) / (2 pi). The dependence-preserving family reproduces it; the
    #     independent-marginals comparator (diagonal covariance) is off by about 0.05 when rho = +-0.3 and is rejected, while with rho = 0 it is fine (control).
    truth = 0.25 + math.asin(rho) / (2 * math.pi)
    ind = J.GamePredictiveDistribution([0.0], [45.0], J.GaussianFamily(np.zeros(2), np.diag(np.diag(pool.cov))), joint_released=True)
    assert d.p_both_over(0.0, 45.0)[0] == pytest.approx(truth, abs=0.012)
    p_ind = ind.p_both_over(0.0, 45.0)[0]
    if rho == 0.0:
        assert p_ind == pytest.approx(truth, abs=0.012)
    else:
        assert abs(p_ind - truth) > 0.03, (rho, p_ind, truth)


def test_planted_nonlinear_dependence_is_kept_by_the_empirical_family_and_missed_by_the_gaussian():
    """r_T depends on r_M only through its square: the correlation is ~0, the Gaussian (which keeps only the correlation) cannot see it, the empirical pool can."""
    rng = np.random.default_rng(5)
    n = 60000
    rm = rng.normal(0, 13, n)
    rt = 0.08 * (rm ** 2 - 169.0) + rng.normal(0, 8, n)
    pool = J.ResidualPool(rm, rt)
    assert abs(np.corrcoef(rm, rt)[0, 1]) < 0.02
    assert abs(np.corrcoef(rm ** 2, rt)[0, 1]) > 0.5                              # the dependence is real (non-linear)
    fm, ft = rng.normal(0, 13, n), None
    ft = 0.08 * (fm ** 2 - 169.0) + rng.normal(0, 8, n)
    # event: a big upset margin (|M| large) together with a high total, scored against fresh draws from the same truth
    truth = np.mean((np.abs(fm) > 18) & (ft > 8))
    emp = J.EmpiricalFamily(pool)
    gau = J.GaussianFamily.from_pool(pool)
    big_m = np.mean((np.abs(emp.draw(60000, rng)[:, 0]) > 18))                     # sanity: the pool has plenty of such games
    assert big_m > 0.1
    p_emp = emp.p_both_over(np.array([18.0]), np.array([8.0]))[0] + 0.0            # P(r_M > 18, r_T > 8)
    p_emp += float(np.mean((pool.r_m < -18) & (pool.r_t > 8)))                      # the two tails of |M|
    p_gau = gau.p_both_over(np.array([18.0]), np.array([8.0]))[0] + gau.p_both_over(np.array([18.0]), np.array([8.0]))[0] * 0.0
    # Gaussian lower tail by symmetry of the fitted (zero-correlation) model: P(r_M < -18, r_T > 8) = P(r_M > 18, r_T > 8)
    p_gau = 2.0 * p_gau
    assert abs(p_emp - truth) < 0.004
    assert abs(p_gau - truth) > 0.02                                               # the Gaussian misses the dependence by far more than sampling error


# ------------------------------------------------------------------ nesting, monotonicity, consistency with the Phase 2 conversion
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("which", ["margin", "total", "home", "away"])
def test_intervals_nest_and_quantiles_are_monotone(family, which):
    d = J.build(MU_M, MU_T, pool_from(0.25), family, joint_released=True)               # H and A intervals exist only on a released distribution (gate tests below)
    lo50, hi50 = d.interval(which, 0.5)
    lo80, hi80 = d.interval(which, 0.8)
    lo90, hi90 = d.interval(which, 0.9)
    assert (lo90 < lo80).all() and (lo80 < lo50).all() and (hi50 < hi80).all() and (hi80 < hi90).all()
    qs = np.array([d.quantile(which, q) for q in (0.05, 0.2, 0.4, 0.5, 0.6, 0.8, 0.95)])
    assert (np.diff(qs, axis=0) > 0).all()


@pytest.mark.parametrize("family", FAMILIES)
def test_win_probability_is_monotone_in_the_margin_mean_and_bounded(family):
    mu = np.linspace(-30, 30, 121)
    d = J.build(mu, np.full_like(mu, 45.0), pool_from(0.1), family)
    p = d.p_home_win()
    assert (np.diff(p) >= -1e-12).all() and (p > 0).all() and (p < 1).all()
    assert (np.diff(d.p_over("margin", 0.0)) >= -1e-12).all()
    assert np.allclose(d.p_over("total", 45.0), d.p_over("total", 45.0)[0])


def test_gaussian_win_probability_equals_the_phase2_continuity_corrected_conversion():
    pool = pool_from(0.2, n=5000, seed=7, loc=(0.4, -0.2))
    d = J.build(MU_M, MU_T, pool, "gaussian")
    fam = d.family
    expect = G.margin_to_win_prob(MU_M + fam.mean[0], math.sqrt(fam.cov[0, 0]))
    assert np.allclose(d.p_home_win(), expect, atol=1e-12)


def test_the_empirical_family_tracks_the_gaussian_when_the_truth_is_gaussian():
    pool = pool_from(0.2, n=60000, seed=8)
    g, e = J.build(MU_M, MU_T, pool, "gaussian", joint_released=True), J.build(MU_M, MU_T, pool, "empirical", joint_released=True)
    assert np.allclose(g.p_home_win(), e.p_home_win(), atol=0.006)
    for which in ("margin", "total", "home", "away"):
        for q in (0.1, 0.5, 0.9):
            assert np.allclose(g.quantile(which, q), e.quantile(which, q), atol=0.35)


def test_a_symmetric_zero_mean_pool_gives_a_coin_flip_for_a_pick_em():
    half = pool_from(0.0, n=30000, seed=9)
    pool = J.ResidualPool(np.concatenate([half.r_m, -half.r_m]), np.concatenate([half.r_t, -half.r_t]))      # exactly zero-mean and symmetric
    d = J.build([0.0], [45.0], pool, "gaussian")
    assert d.p_home_win()[0] == pytest.approx(0.5, abs=1e-6)
    assert J.build([0.0], [45.0], pool, "empirical").p_home_win()[0] == pytest.approx(0.5, abs=0.01)


def test_the_empirical_cdf_is_a_right_continuous_step_function_and_strict_differs_at_atoms():
    pool = J.ResidualPool(np.repeat([-2.0, 0.0, 2.0], 20), np.repeat([1.0, -1.0, 0.5], 20))
    f = J.EmpiricalFamily(pool)
    assert f.cdf("margin", 0.0)[()] == pytest.approx(40 / 60) and f.cdf("margin", 0.0, strict=True)[()] == pytest.approx(20 / 60)
    assert f.cdf("margin", -3.0)[()] == 0.0 and f.cdf("margin", 5.0)[()] == 1.0


# ------------------------------------------------------------------ the withheld gate (section 6.4)
@pytest.mark.parametrize("family", FAMILIES)
def test_events_involving_both_m_and_t_and_joint_regions_are_withheld_by_default(family):
    d = J.build(MU_M, MU_T, pool_from(0.3), family)
    for out in (d.p_both_over(0.0, 45.0), d.region_contains(0.8, MU_M, MU_T)):
        assert isinstance(out, J.Withheld) and "section 6.4" in out.reason
    assert not isinstance(d.p_over("margin", 0.0), J.Withheld)                    # single-line probabilities need only their own marginal calibration


def test_released_joint_probability_matches_monte_carlo_and_the_withheld_control_returns_nothing_numeric():
    pool = pool_from(0.35, n=30000, seed=10)
    for family in FAMILIES:
        d = J.build([1.0, -4.0], [44.0, 49.0], pool, family, joint_released=True)
        p = d.p_both_over(0.0, 45.0)
        x = d.draw(200000, np.random.default_rng(11))
        mc = np.mean((x[..., 0] > 0.0) & (x[..., 1] > 45.0), axis=0)
        assert np.allclose(p, mc, atol=0.004), (family, p, mc)
    gau = J.GaussianFamily(pool.mean, pool.cov)
    assert gau.p_both_over(np.array([-1e3]), np.array([-1e3]))[0] == pytest.approx(1.0, abs=1e-9)        # quadrature sanity: the whole plane
    assert gau.p_both_over(np.array([1e3]), np.array([0.0]))[0] == 0.0


# ------------------------------------------------------------------ guards
def test_a_pool_must_be_paired_finite_and_large_enough():
    with pytest.raises(J.JointError):
        J.ResidualPool(np.zeros(50), np.zeros(49))
    with pytest.raises(J.JointError):
        J.ResidualPool(np.zeros(5), np.zeros(5))
    bad = np.zeros(40)
    bad[3] = np.nan
    with pytest.raises(J.JointError):
        J.ResidualPool(bad, np.zeros(40))
    p = pool_from(0.0, n=100)
    with pytest.raises(ValueError):
        p.r_m[0] = 1.0                                                              # the pool is immutable


def test_a_singular_or_non_finite_covariance_and_non_finite_means_are_refused():
    with pytest.raises(J.JointError):
        J.GaussianFamily([0, 0], [[1.0, 1.0], [1.0, 1.0]])
    with pytest.raises(J.JointError):
        J.GaussianFamily([0, 0], [[1.0, np.nan], [np.nan, 1.0]])
    with pytest.raises(J.JointError):
        J.GamePredictiveDistribution([np.nan], [45.0], J.GaussianFamily([0, 0], COV))
    with pytest.raises(J.JointError):
        J.GamePredictiveDistribution([0.0, 1.0], [45.0], J.GaussianFamily([0, 0], COV))
    with pytest.raises(J.JointError):
        J.build([0.0], [45.0], pool_from(0.0, n=100), "mixture")
    with pytest.raises(J.JointError):
        J.build([0.0], [45.0], pool_from(0.0, n=100), "gaussian").quantile("spread", 0.5)


def test_the_module_is_pure_and_names_no_market_ledger_or_shadow_model():
    import ast
    import inspect
    src = inspect.getsource(J)
    tree = ast.parse(src)
    imports = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imports |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert imports <= {"__future__", "math", "dataclasses", "statistics", "typing", "numpy"}, imports
    low = src.lower()
    assert not any(w in low for w in ("spread_line", "total_line", "moneyline", "shadow", "f1_score", "ledger", "open(", "read_csv"))


# ------------------------------------------------------------------ T1 expected points readout
def _synthetic_league(n_teams=8, n_games=6000, seed=12):
    rng = np.random.default_rng(seed)
    o = rng.normal(0, 2.0, n_teams); o -= o.mean()
    d = rng.normal(0, 2.0, n_teams); d -= d.mean()
    a, b = rng.integers(0, n_teams, n_games), rng.integers(0, n_teams, n_games)
    keep = a != b
    return rng, o, d, a[keep], b[keep]


def test_the_t1_readout_recovers_planted_expected_points_and_its_identities():
    rng, o, d, a, b = _synthetic_league(n_games=300000)
    h = rng.choice([-1.0, 1.0], len(a))
    y = 22.0 + 1.1 * h + o[a] + d[b] + rng.normal(0, 9.0, len(a))
    f = ratings.fit_offdef(a, b, h, y, np.ones(len(a)), 8, lam=1e-3)
    # a planted game: team 0 at home to team 1
    H_true = 22.0 + 1.1 + o[0] + d[1]
    A_true = 22.0 - 1.1 + o[1] + d[0]
    H = f["mu"] + f["eta"] + f["o"][0] + f["d"][1]
    A = f["mu"] - f["eta"] + f["o"][1] + f["d"][0]
    assert H == pytest.approx(H_true, abs=0.15) and A == pytest.approx(A_true, abs=0.15)
    assert (H + A) == pytest.approx(H_true + A_true, abs=0.25) and (H - A) == pytest.approx(H_true - A_true, abs=0.25)


def test_expected_points_table_uses_only_available_games_gives_nan_without_data_and_zero_home_edge_at_neutral_sites():
    n_t = 4
    tidx = {f"T{i}": i for i in range(n_t)}
    day = ratings.DAY_NS
    base = int(pd.Timestamp("2022-01-01", tz="UTC").value)
    # two played games; both become available 2 days after kickoff
    obs = ratings.Obs(np.array(["g0", "g1", "g2", "g3"]), np.full(4, 2022), np.array([0, 7, 14, 21], dtype="int64") * day + base,
                      np.array([2, 9, 16, 23], dtype="int64") * day + base, np.array([0, 1, 2, 3]), np.array([1, 2, 3, 0]),
                      np.array([1.0, -1.0, 0.0, 1.0]), np.array([24.0, 17.0, 31.0, 20.0]), np.ones(4))
    spec = team_points.points_spec(365.0, 1.0, 5.0)
    targets = pd.DataFrame({"game_id": ["x0", "x1", "x2"], "season": 2022, "home_team": ["T0", "T0", "T0"], "away_team": ["T1", "T1", "T1"],
                            "neutral_site": [False, False, True],
                            "cutoff_utc": [pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2022-01-17", tz="UTC"), pd.Timestamp("2022-01-17", tz="UTC")]})
    t = team_points.expected_points_table(obs, spec, targets, tidx)
    assert t.loc["x0"].isna().all()                                                # nothing available at the first cutoff: NaN, never zero
    # x1 and x2 see exactly the observations available before 2022-01-17 (games g0 and g1)
    assert np.isfinite(t.loc["x1", "home_pts"]) and np.isfinite(t.loc["x2", "home_pts"])
    assert t.loc["x1", "home_pts"] - t.loc["x1", "away_pts"] != t.loc["x2", "home_pts"] - t.loc["x2", "away_pts"]      # neutral: no home edge
    assert t.loc["x2", "margin"] == pytest.approx((t.loc["x2", "o_home"] + t.loc["x2", "d_away"]) - (t.loc["x2", "o_away"] + t.loc["x2", "d_home"]))
    assert (t["total"].dropna() == t["home_pts"].dropna() + t["away_pts"].dropna()).all()
    # control: a game available only AFTER the cutoff must not move the fit (change its points; the rows for x1/x2 stay bit-identical)
    obs2 = ratings.Obs(*(getattr(obs, f).copy() for f in ("game_id", "season", "kick_ns", "avail_ns", "a", "b", "h", "y", "w")))
    obs2.y[2:] = [100.0, -50.0]
    t2 = team_points.expected_points_table(obs2, spec, targets, tidx)
    assert t2.loc[["x1", "x2"]].equals(t.loc[["x1", "x2"]])
    obs3 = ratings.Obs(*(getattr(obs, f).copy() for f in ("game_id", "season", "kick_ns", "avail_ns", "a", "b", "h", "y", "w")))
    obs3.y[:2] = [3.0, 40.0]                                                       # but changing an AVAILABLE game does move it (the test can fail)
    assert not team_points.expected_points_table(obs3, spec, targets, tidx).loc["x1"].equals(t.loc["x1"])
