"""Adopted from the independent S3 review: location shifts, argument roles, the constructor default, the release gate, input validation, and the T1 readout checked
through `team_points` itself against `ratings_table` and a planted truth. Synthetic data only."""
import math, numpy as np, pandas as pd, pytest
from nflpred.features import ratings, team_points
from nflpred.models import joint as J

def pool_loc(n=40000, seed=0, loc=(2.0, -3.0), sd=(13.0, 5.0), rho=0.3):
    rng = np.random.default_rng(seed)
    cov = np.array([[sd[0]**2, rho*sd[0]*sd[1]], [rho*sd[0]*sd[1], sd[1]**2]])
    r = rng.multivariate_normal(loc, cov, size=n)
    return J.ResidualPool(r[:, 0], r[:, 1])

@pytest.mark.parametrize("family", ["gaussian", "empirical"])
def test_location_shift_in_mean_draws_region_and_joint(family):
    pool = pool_loc()
    mu_m, mu_t = np.array([3.0, -1.0]), np.array([45.0, 50.0])
    d = J.build(mu_m, mu_t, pool, family, joint_released=True)
    loc = pool.mean
    assert np.allclose(d.mean("margin"), mu_m + loc[0]) and np.allclose(d.mean("total"), mu_t + loc[1])
    assert np.allclose(d.mean("home"), (mu_m + mu_t) / 2 + (loc[0] + loc[1]) / 2)
    x = d.draw(40000, np.random.default_rng(1))
    assert np.allclose(x[..., 0].mean(0), d.mean("margin"), atol=0.4) and np.allclose(x[..., 1].mean(0), d.mean("total"), atol=0.2)
    # the centre of the region is the shifted mean: the predictive mean is inside the 50% region, and a point at the OLD (unshifted) centre has d2 > 0
    assert d.region_contains(0.5, d.mean("margin"), d.mean("total")).all()
    fresh = x[:, 0, :]
    assert abs(np.mean(d.at(0).region_contains(0.8, fresh[:, 0], fresh[:, 1])) - 0.8) < 0.02
    # joint probability roles: margin value and total value are NOT interchangeable (sd 13 vs 5)
    p = d.p_both_over(5.0, 47.0)
    mc = np.mean((x[..., 0] > 5.0) & (x[..., 1] > 47.0), axis=0)
    assert np.allclose(p, mc, atol=0.01)

def test_default_constructor_withholds_and_at_preserves_the_flag():
    pool = pool_loc()
    fam = J.GaussianFamily.from_pool(pool)
    d = J.GamePredictiveDistribution([0.0, 1.0], [45.0, 46.0], fam)
    assert isinstance(d.p_both_over(0.0, 45.0), J.Withheld) and isinstance(d.region_contains(0.5, 0.0, 45.0), J.Withheld)
    rel = J.GamePredictiveDistribution([0.0, 1.0], [45.0, 46.0], fam, joint_released=True)
    assert not isinstance(rel.at(1).p_both_over(0.0, 45.0), J.Withheld)

def test_pool_covariance_is_ddof1_and_boundary_sizes():
    r = np.random.default_rng(3).normal(size=(30, 2))
    p = J.ResidualPool(r[:, 0], r[:, 1])                     # exactly MIN_POOL pairs is allowed
    assert np.allclose(p.cov, np.cov(r.T, ddof=1)) and p.n == 30
    with pytest.raises(J.JointError):
        J.ResidualPool(r[:29, 0], r[:29, 1])
    bad = r[:, 0].copy(); bad[0] = np.inf
    with pytest.raises(J.JointError):
        J.ResidualPool(bad, r[:, 1])
    src = r[:, 0].copy(); q = J.ResidualPool(src, r[:, 1]); src[:] = 99.0
    assert not (q.r_m == 99.0).any()                         # the pool owns its data

def test_empirical_quantile_is_linear_interpolation_of_the_pool():
    r = np.random.default_rng(4).normal(size=(40, 2))
    f = J.EmpiricalFamily(J.ResidualPool(r[:, 0], r[:, 1]))
    assert f.quantile("margin", 0.37) == pytest.approx(np.quantile(r[:, 0], 0.37, method="linear"))
    with pytest.raises(J.JointError):
        f.quantile("margin", 0.0)

def test_p_home_win_uses_strict_cdf_at_atoms():
    pool = J.ResidualPool(np.repeat([-2.0, 0.0, 2.0], 20), np.repeat([1.0, -1.0, 0.5], 20))
    d = J.build([1.0], [45.0], pool, "empirical")
    # M* in {-1, 1, 3}: P(M*>=0.5) = 2/3, no mass in [-0.5, 0.5) -> 2/3
    assert d.p_home_win()[0] == pytest.approx(2 / 3)
    d0 = J.build([0.0], [45.0], pool, "empirical")        # M* in {-2,0,2}: 1/3 + 0.5*1/3
    assert d0.p_home_win()[0] == pytest.approx(0.5)
    assert d0.p_over("margin", 0.0)[0] == pytest.approx(1 / 3)       # P(M* > 0), the atom at 0 is not counted

# ---------------- T1 readout through team_points itself
def _league(seed=3, NT=10, mu=22.0, eta=1.3):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(NT)]; tidx = {t: i for i, t in enumerate(teams)}
    o = rng.normal(0, 2.5, NT); o -= o.mean(); d = rng.normal(0, 2.5, NT); d -= d.mean()
    day = ratings.DAY_NS; base = int(pd.Timestamp("2010-09-01", tz="UTC").value)
    rows = []; gid = 0
    for s in range(6):
        for wk in range(17):
            perm = rng.permutation(NT)
            for k in range(0, NT, 2):
                h, a = perm[k], perm[k + 1]; neutral = rng.random() < 0.08
                kick = base + (s * 365 + wk * 7) * day
                e = 0.0 if neutral else eta
                rows.append((f"g{gid}", 2010 + s, teams[h], teams[a], neutral, kick, kick + int(1.5 * day),
                             mu + e + o[h] + d[a] + rng.normal(0, 9), mu - e + o[a] + d[h] + rng.normal(0, 9))); gid += 1
    G = pd.DataFrame(rows, columns=["game_id", "season", "home_team", "away_team", "neutral_site", "kick", "avail", "hp", "ap"])
    ob = pd.concat([pd.DataFrame({"game_id": G.game_id, "season": G.season, "kick": G.kick, "avail": G.avail, "a": G[f"{s}_team"].map(tidx), "b": G[f"{t}_team"].map(tidx),
                                  "h": np.where(G.neutral_site, 0.0, sg), "y": G[f"{s[0]}p"]}) for s, t, sg in (("home", "away", 1.0), ("away", "home", -1.0))], ignore_index=True)
    obs = ratings._sorted(ratings.Obs(ob.game_id.to_numpy(), ob.season.to_numpy("int64"), ob.kick.to_numpy("int64"), ob.avail.to_numpy("int64"),
                                      ob.a.to_numpy("int64"), ob.b.to_numpy("int64"), ob.h.to_numpy(float), ob.y.to_numpy(float), np.ones(len(ob))))
    tg = G.assign(cutoff_utc=pd.to_datetime(G.kick - int(90 * 60 * 1e9), unit="ns", utc=True), kickoff_utc=pd.to_datetime(G.kick, unit="ns", utc=True))
    Ht = np.array([mu + (0 if n else eta) + o[tidx[h]] + d[tidx[a]] for h, a, n in zip(tg.home_team, tg.away_team, tg.neutral_site)])
    At = np.array([mu - (0 if n else eta) + o[tidx[a]] + d[tidx[h]] for h, a, n in zip(tg.home_team, tg.away_team, tg.neutral_site)])
    return obs, tg, tidx, Ht, At

def test_expected_points_table_matches_ratings_table_and_planted_truth():
    obs, tg, tidx, Ht, At = _league()
    spec = team_points.points_spec(365.0, 1.0, 6.0)
    tp = team_points.expected_points_table(obs, spec, tg, tidx)
    rt = ratings.ratings_table(obs, ratings.RatingSpec("t1", "offdef", "points", "score", 365.0, 1.0, 6.0, 4), tg, tidx)
    for a, b in (("o_home", "o_home"), ("d_home", "d_home"), ("o_away", "o_away"), ("d_away", "d_away"), ("n_home", "n_home"), ("n_away", "n_away")):
        assert np.array_equal(tp[a].to_numpy(), rt[f"t1_{b}"].to_numpy(), equal_nan=True)
    nn = ~tg.neutral_site.to_numpy()
    assert np.array_equal(tp["eta"].to_numpy()[nn], rt["t1_hfa"].to_numpy()[nn], equal_nan=True) and (tp["eta"].to_numpy()[~nn] == 0.0).all()      # eta is the EFFECTIVE edge
    late = (tg.season >= 2014).to_numpy()
    assert np.sqrt(np.mean((tp.home_pts.to_numpy()[late] - Ht[late]) ** 2)) < 2.6
    assert np.sqrt(np.mean((tp.away_pts.to_numpy()[late] - At[late]) ** 2)) < 2.6
    # unrelated (swapped) readouts would be far worse
    assert np.sqrt(np.mean((tp.home_pts.to_numpy()[late] - At[late]) ** 2)) > 4.0
    # lambda is honoured: a huge penalty shrinks the team terms toward zero
    big = team_points.expected_points_table(obs, team_points.points_spec(365.0, 1.0, 1e6), tg, tidx)
    assert big.o_home.abs().max() < 0.05 * tp.o_home.abs().max()
    # decay is honoured: a 1-day half-life differs from 3650 days
    a = team_points.expected_points_table(obs, team_points.points_spec(1.0, 1.0, 6.0), tg, tidx)
    b = team_points.expected_points_table(obs, team_points.points_spec(3650.0, 1.0, 6.0), tg, tidx)
    assert not np.allclose(a.dropna().home_pts, b.dropna().home_pts)
    with pytest.raises(ValueError):
        team_points.expected_points_table(obs, ratings.RatingSpec("x", "margin", "margin", "score", 1.0, 1.0, 1.0), tg, tidx)


# ------------------------------------------------------------------ the release gate (review MAJOR 1)
def _pool(seed=0):
    return pool_loc(n=3000, seed=seed)


@pytest.mark.parametrize("family", ["gaussian", "empirical"])
def test_home_away_distribution_outputs_are_withheld_until_the_gate_but_their_means_are_not(family):
    d = J.build([0.0, 3.0], [45.0, 50.0], _pool(), family)
    for which in ("home", "away"):
        assert isinstance(d.interval(which, 0.8), J.Withheld) and isinstance(d.quantile(which, 0.5), J.Withheld)
        assert isinstance(d.cdf(which, 20.0), J.Withheld) and isinstance(d.p_over(which, 20.0), J.Withheld)
        assert np.isfinite(d.mean(which)).all()                                      # the point forecast of H and A is always available
    for which in ("margin", "total"):
        lo, hi = d.interval(which, 0.8)
        assert (lo < hi).all() and np.isfinite(d.p_over(which, d.center(which))).all()
    assert isinstance(d.draw(5, np.random.default_rng(0)), J.Withheld)
    rel = J.build([0.0, 3.0], [45.0, 50.0], _pool(), family, joint_released=True)
    assert not isinstance(rel.interval("home", 0.8), J.Withheld) and not isinstance(rel.draw(5, np.random.default_rng(0)), J.Withheld)


def test_the_release_flag_must_be_a_real_bool_and_cannot_be_flipped_afterwards():
    fam = J.GaussianFamily.from_pool(_pool())
    for bad in ("False", 0, 1, None, np.bool_(False)):
        with pytest.raises(J.JointError):
            J.GamePredictiveDistribution([0.0], [45.0], fam, joint_released=bad)
    d = J.GamePredictiveDistribution([0.0], [45.0], fam)
    assert d.joint_released is False
    for name in ("joint_released", "_joint_released", "family", "mu_m"):
        with pytest.raises(AttributeError):
            setattr(d, name, True)
    assert isinstance(d.p_both_over(0.0, 45.0), J.Withheld)                          # still withheld after the attempts


def test_a_withheld_output_has_no_truth_value_so_it_cannot_slip_through_an_if():
    w = J.build([0.0], [45.0], _pool(), "gaussian").region_contains(0.5, 0.0, 45.0)
    assert isinstance(w, J.Withheld)
    with pytest.raises(TypeError):
        bool(w)
    with pytest.raises(TypeError):
        np.mean(w)


# ------------------------------------------------------------------ validation (review MINOR 3 and 4)
def test_the_gaussian_joint_tail_refuses_a_correlation_the_quadrature_cannot_resolve():
    ok = J.GaussianFamily([0, 0], [[169.0, 0.9 * 13 * 13], [0.9 * 13 * 13, 169.0]])
    assert np.isfinite(ok.p_both_over(0.0, 0.0)).all() and ok.p_both_over(0.0, 0.0)[()] == pytest.approx(0.25 + math.asin(0.9) / (2 * math.pi), abs=1e-6)
    hot = J.GaussianFamily([0, 0], [[169.0, 0.99 * 169.0], [0.99 * 169.0, 169.0]])
    with pytest.raises(J.JointError, match="quadrature"):
        hot.p_both_over(0.0, 0.0)


@pytest.mark.parametrize("family", ["gaussian", "empirical"])
def test_nan_inputs_raise_instead_of_returning_a_probability(family):
    d = J.build([0.0], [45.0], _pool(), family, joint_released=True)
    for call in (lambda: d.cdf("margin", np.nan), lambda: d.p_over("total", np.nan), lambda: d.p_both_over(np.nan, 45.0), lambda: d.region_contains(0.5, np.nan, 45.0)):
        with pytest.raises(J.JointError):
            call()
    assert d.p_both_over(-np.inf, -np.inf)[0] == pytest.approx(1.0)                  # infinities are legitimate bounds


def test_the_empirical_family_refuses_a_degenerate_pool_and_an_unknown_target():
    with pytest.raises(J.JointError, match="singular"):
        J.EmpiricalFamily(J.ResidualPool(np.arange(40.0), 2.0 * np.arange(40.0)))      # collinear
    with pytest.raises(J.JointError, match="singular"):
        J.EmpiricalFamily(J.ResidualPool(np.ones(40), np.arange(40.0)))                # constant margin residual
    f = J.EmpiricalFamily(_pool())
    for call in (lambda: f.cdf("spread", 0.0), lambda: f.quantile("spread", 0.5)):
        with pytest.raises(J.JointError):
            call()
    hash(_pool())                                                                    # a pool is hashable by identity


def test_the_gaussian_p_both_over_matches_the_quadrant_formula_for_moderate_correlations():
    for rho in (-0.6, -0.2, 0.0, 0.2, 0.6):
        fam = J.GaussianFamily([0, 0], [[1.0, rho], [rho, 1.0]])
        assert fam.p_both_over(0.0, 0.0)[()] == pytest.approx(0.25 + math.asin(rho) / (2 * math.pi), abs=1e-9)
