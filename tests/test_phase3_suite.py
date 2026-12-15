"""The Phase 3 tune-study machinery on SYNTHETIC residual tables with planted structure: no real outcome is scored."""
import math

import numpy as np
import pandas as pd
import pytest

from nflpred.evaluation import distribution as D
from nflpred.evaluation import phase3_splits as S
from nflpred.evaluation import phase3_suite as P


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    from test_phase3_splits import Env
    e = Env(tmp_path_factory.mktemp("suite"), git=False)
    return e.cfg, e.p2, e.p3, e.auth("tune", reason="synthetic study test")


PER = 100                                                                  # games per synthetic season (the product comparator is quadratic in the pool)


def synth_table(kind="gauss", rho=0.0, seed=0, per_season=PER, seasons=range(2003, 2016), sd_t=13.0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in seasons:
        n = per_season
        mu_m, mu_t = rng.normal(0, 5, n), rng.normal(45, 3, n)
        rm = rng.normal(0, 13, n)
        if kind == "gauss":
            rt = rho * rm * (sd_t / 13.0) + rng.normal(0, sd_t * np.sqrt(1 - rho ** 2), n)
        elif kind == "nonlinear":                                        # the total's mean rises with the SIZE of the margin miss: zero correlation, strong dependence
            rt = 0.09 * (rm ** 2 - 169.0) + rng.normal(0, 9, n)
        cutoff = pd.Timestamp(f"{s}-09-01", tz="UTC").value + np.arange(n) * 3_600_000_000_000
        rows.append(pd.DataFrame({"game_id": [f"{s}_{i:03d}" for i in range(n)], "season": s, "week": 1 + np.arange(n) % 17, "mu_m": mu_m, "mu_t": mu_t,
                                  "m": mu_m + rm, "t": mu_t + rt, "train_max_known_ns": cutoff - 3_600_000_000_000, "cutoff_ns": cutoff,
                                  "origin": S.POOL if s < 2009 else S.SCORED}))
    return S.ResidualTable(pd.concat(rows, ignore_index=True))


def study(table, env, **kw):
    cfg, p2, p3, tok = env
    return P.distribution_study(table, tok, p3, draws=2500, n_boot=200, **kw)


def test_the_study_uses_expanding_out_of_sample_pools_and_scores_only_the_authorised_seasons(env):
    res = study(synth_table(rho=0.4), env)
    assert res["seasons"] == list(range(2009, 2016))
    assert res["pool_sizes"] == {s: PER * (s - 2003) for s in range(2009, 2016)}       # pool of S = seasons 2003..S-1, never S itself
    assert res["n"] == PER * 7 and set(res["per_game"]) == {"gaussian", "empirical"}


def test_a_later_season_cannot_change_an_earlier_seasons_scores(env):
    t1 = synth_table(rho=0.4, seed=3)
    df2 = t1.df.copy()
    later = df2["season"] >= 2013
    df2.loc[later, "m"] += 50.0                                                       # wreck every outcome of 2013-2015
    r1, r2 = study(t1, env), study(S.ResidualTable(df2), env)
    for f in ("gaussian", "empirical"):
        a, b = r1["per_game"][f], r2["per_game"][f]
        early = a["season"] <= 2012
        for col in ("es", "crps_m", "crps_t", "cov_margin_0.8", "p_home"):
            assert np.allclose(a.loc[early, col], b.loc[early, col]), (f, col)       # seasons <= 2012 see pools of earlier seasons only
        assert not np.allclose(a.loc[~early, "es"], b.loc[~early, "es"])


def test_with_gaussian_truth_the_families_agree_the_dependence_gate_tracks_the_planted_correlation_and_coverage_is_nominal(env):
    dep = study(synth_table(rho=0.5, seed=4), env)
    ind = study(synth_table(rho=0.0, seed=4), env)
    ev = dep["empirical_vs_gaussian"]
    assert abs(ev["relative_energy_reduction"]) < 0.01                                 # nothing for the empirical family to find: below the adoption threshold
    for f in ("gaussian", "empirical"):
        assert dep["j3"][f]["mean_gain"] > 0 and dep["j3"][f]["ci_low"] > 0 and dep["j3"][f]["relative_gain"] > 0.003
        assert abs(ind["j3"][f]["relative_gain"]) < 0.0005                                       # control: no dependence, no gain (an order of magnitude below the planted case)
        for w in ("margin", "total", "home", "away", "joint"):
            for lvl in (0.5, 0.8, 0.9):
                assert abs(dep["summary"][f]["coverage"][f"{w}_{lvl}"]["z_pooled"]) < 3.5, (f, w, lvl)      # 30 synthetic checks: a 2-SE flag would fire by chance
    assert dep["dependence"]["corr_pearson"]["ci_low"] > 0.3 and ind["dependence"]["corr_pearson"]["ci_low"] < 0 < ind["dependence"]["corr_pearson"]["ci_high"]


def test_planted_nonlinear_dependence_makes_the_empirical_family_win_by_more_than_the_adoption_threshold(env):
    res = study(synth_table(kind="nonlinear", seed=5), env)
    ev = res["empirical_vs_gaussian"]
    assert ev["relative_energy_reduction"] > 0.01 and ev["diff_ci"]["ci_low"] > 0 and ev["season_share_improved"] >= 0.7
    assert abs(res["dependence"]["corr_pearson"]["value"]) < 0.12 and res["dependence"]["corr_rm2_rt"]["ci_low"] > 0.3
    assert P.adoption_check_tune(res, env[2])["meets_gain"] and P.adoption_check_tune(res, env[2])["meets_season_share"]
    gauss_truth = P.adoption_check_tune(study(synth_table(rho=0.3, seed=5), env), env[2])
    assert not gauss_truth["meets_gain"]                                               # control: the rule does not adopt the empirical family without a reason


def test_j4_implied_covariance_matches_the_observed_one_when_the_pool_is_right_and_misses_when_the_variances_drift(env):
    ok = study(synth_table(rho=0.2, seed=6), env)
    assert ok["j4"]["inside"]
    t = synth_table(rho=0.2, seed=6)
    df = t.df.copy()
    scored = df["season"] >= 2009
    df.loc[scored, "t"] = df.loc[scored, "mu_t"] + (df.loc[scored, "t"] - df.loc[scored, "mu_t"]) * 1.8      # scored seasons' totals are far noisier than the pool says
    bad = study(S.ResidualTable(df), env)
    assert not bad["j4"]["inside"]
    assert not bad["summary"]["gaussian"]["coverage"]["total_0.8"]["pooled_ok"]


def test_win_probability_scores_are_computed_without_ties_and_match_across_calls(env):
    res = study(synth_table(rho=0.1, seed=7), env)
    w = res["win_probability"]["gaussian"]
    assert w["n"] == int(res["win_probability"]["gaussian"]["non_tie"].sum()) and 0.55 < w["logloss"] < 0.80
    assert 0.8 < w["calibration"]["slope"] < 1.2


def test_head_selection_helpers():
    assert P.pick_best_baseline({"Bt0": 13.30, "Bt1": 13.30, "Bt2": 13.31}) == "Bt0"
    assert P.pick_best_baseline({"Bt0": 13.30, "Bt1": 13.29}) == "Bt1"
    y = np.array([10.0, 12.0, 8.0, 15.0])
    g = P.paired_rmse_gain(y, np.full(4, 11.25), y + 1.0, np.array([2009, 2009, 2010, 2010]), np.array([1, 2, 1, 2]), n_boot=100, level=0.95, seed=1)
    assert g["rmse_cand"] == pytest.approx(1.0) and g["mse_gain"] > 0 and g["season_share_improved"] == 1.0


# ------------------------------------------------------------------ pins for mutants the first review found surviving
def test_each_season_is_scored_against_exactly_its_own_expanding_pool(env, monkeypatch):
    t = synth_table(rho=0.3, seed=21)
    seen = {}
    real_build = P.J.build

    def spy(mu_m, mu_t, pool, family, **kw):
        seen.setdefault(round(float(np.mean(mu_m)), 9), []).append((pool.n, float(pool.r_m.sum()), float(pool.r_t.sum())))
        return real_build(mu_m, mu_t, pool, family, **kw)
    monkeypatch.setattr(P.J, "build", spy)
    res = study(t, env)
    order = []
    for s in res["seasons"]:
        pool = t.pool_for(int(s), 2003)
        order.append((pool.n, float(pool.r_m.sum()), float(pool.r_t.sum())))
    got = [x for v in seen.values() for x in v]
    for o in order:
        assert sum(1 for g in got if g[0] == o[0] and abs(g[1] - o[1]) < 1e-9 and abs(g[2] - o[2]) < 1e-9) == 2        # both families, the pool of exactly seasons 2003..S-1


def test_a_seasons_own_outcomes_never_change_its_own_scores_but_do_change_every_later_seasons_pool(env):
    t1 = synth_table(rho=0.3, seed=22)
    df2 = t1.df.copy()
    sel = df2["season"] == 2011
    df2.loc[sel, "t"] += 25.0                                                          # 2011's totals are wrecked
    r1, r2 = study(t1, env), study(S.ResidualTable(df2), env)
    for f in ("gaussian", "empirical"):
        a, b = r1["per_game"][f], r2["per_game"][f]
        same = a["season"] <= 2011
        # 2011's own forecasts used the pool of 2003..2010: unchanged, EXCEPT that the observed totals of 2011 enter the score through y; compare the pool-only quantities
        for col in ("implied_cov_ha", "implied_corr_mt"):
            assert np.allclose(a.loc[same, col], b.loc[same, col]), (f, col)
        later = a["season"] >= 2012
        assert not np.allclose(a.loc[later, "implied_cov_ha"], b.loc[later, "implied_cov_ha"])          # the 2011 residuals entered 2012's pool


def test_exact_zero_margins_are_excluded_from_the_win_probability_scores(env):
    t = synth_table(rho=0.1, seed=23)
    df = t.df.copy()
    scored = (df["season"] >= 2009).to_numpy()
    zero = scored & (np.arange(len(df)) % 25 == 0)
    df.loc[zero, "m"] = 0.0
    res = study(S.ResidualTable(df), env)
    w = res["win_probability"]["gaussian"]
    base = res["per_game"]["gaussian"]
    n_zero = int(((df["m"] == 0) & scored).sum())
    assert w["n"] == len(base) - n_zero and int((~w["non_tie"]).sum()) == n_zero
    assert set(np.unique(w["y"][w["non_tie"]])) <= {0.0, 1.0}


def test_coverage_z_is_the_binomial_standardised_distance_and_the_tolerance_edges_are_inclusive():
    n, level = 400, 0.8
    se = math.sqrt(level * (1 - level) / n)
    hits = np.zeros(n)
    hits[: int(round(n * (level + 2.5 * se)))] = 1.0
    z = D.coverage_z(hits, level)
    assert z == pytest.approx((hits.mean() - level) / se) and 2.4 < z < 2.6
    assert D.coverage_within(hits, level, 2.6) and not D.coverage_within(hits, level, 2.3)
    assert D.coverage_within(1 - hits, level, 100.0)
    assert D.coverage_z(np.full(n, level) * 0 + np.r_[np.ones(int(n * level)), np.zeros(n - int(n * level))], level) == pytest.approx(0.0)


def test_the_j1_j2_readings_match_the_coverage_block_and_a_single_bad_season_fails_seasons_ok_but_not_the_pool(env):
    t = synth_table(rho=0.2, seed=24)
    ok = study(t, env)
    for f in ("gaussian", "empirical"):
        for w in ("home", "away"):
            for lvl in (0.5, 0.8, 0.9):
                blk = ok["summary"][f]["coverage"][f"{w}_{lvl}"]
                assert ok["j1"][f][w][str(lvl)] == {"pooled_ok": blk["pooled_ok"], "seasons_ok": blk["seasons_ok"]}
        for lvl in (0.5, 0.8, 0.9):
            blk = ok["summary"][f]["coverage"][f"joint_{lvl}"]
            assert ok["j2"][f][str(lvl)] == {"pooled_ok": blk["pooled_ok"], "seasons_ok": blk["seasons_ok"]}
    df = t.df.copy()
    sel = df["season"] == 2012
    df.loc[sel, "t"] = df.loc[sel, "mu_t"] + (df.loc[sel, "t"] - df.loc[sel, "mu_t"]) * 2.5       # one season far noisier than the pool says
    bad = study(S.ResidualTable(df), env)
    blk = bad["summary"]["gaussian"]["coverage"]["total_0.8"]
    assert abs(blk["z_by_season"][2012]) > 3.0 and blk["seasons_ok"] is False


def test_j3_keeping_the_dependence_helps_in_most_seasons_and_j4_implies_the_right_home_away_covariance(env):
    res = study(synth_table(rho=0.5, seed=25, sd_t=18.0), env)
    for f in ("gaussian", "empirical"):
        assert res["j3"][f]["season_share_improved"] >= 0.85 and res["j3"][f]["point_estimate_ok"]                 # a flipped sign would give about 0
    j4 = res["j4"]
    expected = (18.0 ** 2 - 13.0 ** 2) / 4.0 + 0.0                                    # cov(H, A) = (var T - var M) / 4 (the correlation term cancels)
    assert j4["implied_cov_ha"] == pytest.approx(expected, rel=0.25) and j4["observed_cov_ha"] == pytest.approx(expected, rel=0.25) and j4["inside"]


def test_the_adoption_reading_flags_each_condition_independently(env):
    p3 = env[2]
    base = {"relative_energy_reduction": 0.02, "season_share_improved": 0.8, "crps_margin_diff": 0.01, "crps_total_diff": 0.01, "coverage_distance_gaussian": 0.02, "coverage_distance_empirical": 0.01}

    def read(**kw):
        return P.adoption_check_tune({"empirical_vs_gaussian": {**base, **kw}}, p3)
    ok = read()
    assert ok["meets_gain"] and ok["meets_season_share"] and ok["crps_not_worse"] and ok["coverage_not_worse"]
    assert not read(relative_energy_reduction=0.0099)["meets_gain"] and read(relative_energy_reduction=0.01)["meets_gain"]
    assert not read(season_share_improved=0.69)["meets_season_share"] and read(season_share_improved=0.70)["meets_season_share"]
    assert not read(crps_margin_diff=-0.001)["crps_not_worse"] and not read(crps_total_diff=-0.001)["crps_not_worse"] and read(crps_margin_diff=0.0)["crps_not_worse"]
    assert not read(coverage_distance_empirical=0.03)["coverage_not_worse"] and read(coverage_distance_empirical=0.02)["coverage_not_worse"]
    assert "stays Gaussian" in ok["note"]


def test_a_cluster_bootstrap_resamples_whole_clusters_not_rows():
    rng = np.random.default_rng(26)
    clusters = np.repeat(np.arange(40), 25)
    x = rng.normal(0, 1.0, 40)[clusters] + rng.normal(0, 0.1, 1000)                    # a strong shared cluster effect
    ci = D.cluster_bootstrap_stat([x], clusters, lambda a: float(a.mean()), n_boot=1500, level=0.95, seed=3)
    width = ci["ci_high"] - ci["ci_low"]
    assert 0.45 < width < 0.9                                                          # about 2 * 1.96 / sqrt(40) = 0.62; a row bootstrap would give 0.12
    from nflpred.evaluation.bootstrap import mean_ci
    m = mean_ci(x, clusters, n_boot=1500, level=0.95, seed=3)
    assert 0.45 < m["ci_high"] - m["ci_low"] < 0.9


def test_the_data_for_the_pool_is_never_silently_filtered(env):
    t = synth_table(rho=0.2, seed=27)
    df = t.df.copy()
    df.loc[df.index[5], "mu_t"] = np.nan
    with pytest.raises(S.Phase3ScopeError, match="missing or non-finite"):
        S.ResidualTable(df)


# ------------------------------------------------------------------------------------------------ equal-terms comparison, PIT, paired gains
def _rows(seed=3, per=40, seasons=(1, 2, 3, 4), bias=1.0, sd=5.0):
    rng = np.random.default_rng(seed)
    out = []
    for s in seasons:
        mu = rng.normal(0, 3, per)
        out.append(pd.DataFrame({"game_id": [f"{s}_{i:03d}" for i in range(per)], "season": s, "week": 1 + np.arange(per) % 17, "mu": mu, "y": mu + rng.normal(bias, sd, per)}))
    return pd.concat(out, ignore_index=True)


def _phi_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def test_pooled_marginal_crps_equals_brute_force_for_both_families_and_uses_only_earlier_seasons():
    rows = _rows()
    out = P.pooled_marginal_crps(rows, [3], start=1)
    pool = (rows[rows["season"].isin([1, 2])]["y"] - rows[rows["season"].isin([1, 2])]["mu"]).to_numpy()
    cur = rows[rows["season"] == 3].sort_values("game_id")
    assert (out["game_id"].to_numpy() == cur["game_id"].to_numpy()).all() and (out["season"] == 3).all()
    pair = np.abs(pool[:, None] - pool[None, :]).mean()
    brute_emp = np.array([np.abs(mu + pool - y).mean() - 0.5 * pair for mu, y in zip(cur["mu"], cur["y"])])
    assert np.allclose(out["crps_empirical"], brute_emp, atol=1e-10)
    m, sd = pool.mean(), pool.std(ddof=1)

    def closed(y, mu):
        z = (y - mu - m) / sd
        return sd * (z * (2 * _phi_cdf(z) - 1) + 2 * math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi))
    assert np.allclose(out["crps_gaussian"], [closed(y, mu) for mu, y in zip(cur["mu"], cur["y"])], atol=1e-10)
    # season 2 sees season 1 only: changing the outcomes of seasons 2 (itself), 3 and 4 in other ways cannot move season 1's pool, and a later season never enters
    changed = rows.assign(y=np.where(rows["season"] >= 3, rows["y"] + 50.0, rows["y"]))
    a, b = P.pooled_marginal_crps(rows, [2], start=1), P.pooled_marginal_crps(changed, [2], start=1)
    assert np.allclose(a[["crps_gaussian", "crps_empirical"]].to_numpy(), b[["crps_gaussian", "crps_empirical"]].to_numpy())
    with pytest.raises(S.Phase3ScopeError, match="pool"):
        P.pooled_marginal_crps(rows, [1], start=1)                                  # no earlier season: no pool


def test_the_pooled_marginal_crps_of_the_joint_model_equals_the_joint_distributions_own_marginal_crps():
    """The equal-terms comparison and the joint distribution are the SAME predictive law for H (linear in M and T), so their CRPS must agree."""
    from nflpred.models import joint as J
    table = synth_table(seed=5)
    tab = table.df
    last = 2015
    sub = tab[tab["season"] == last]
    pool = table.pool_for(last, 2003)
    dist = J.build(sub["mu_m"].to_numpy(), sub["mu_t"].to_numpy(), pool, "gaussian", joint_released=True)
    h = (sub["t"].to_numpy() + sub["m"].to_numpy()) / 2.0
    rows = pd.DataFrame({"game_id": tab["game_id"], "season": tab["season"], "week": tab["week"], "mu": (tab["mu_t"] + tab["mu_m"]) / 2.0, "y": (tab["t"] + tab["m"]) / 2.0})
    out = P.pooled_marginal_crps(rows, [last], start=2003).sort_values("game_id")
    ref = pd.Series(D.crps_marginal(dist, "home", h), index=sub["game_id"].to_numpy()).sort_index()
    assert np.allclose(out["crps_gaussian"].to_numpy(), ref.to_numpy(), atol=1e-9)


def test_paired_gain_signs_and_the_equal_terms_study_gives_zero_for_identical_heads():
    season, week = np.repeat([1, 2, 3], 20), np.tile(np.arange(20), 3)
    g = P.paired_gain(np.full(60, 2.0), np.full(60, 1.0), season, week, n_boot=50, level=0.95, seed=1)
    assert g["mean_gain"] == pytest.approx(1.0) and g["relative_gain"] == pytest.approx(0.5) and g["season_share_improved"] == 1.0
    assert g["loss_baseline"] == pytest.approx(2.0) and g["loss_candidate"] == pytest.approx(1.0)
    rows = _rows()
    d = rows.rename(columns={"y": "tgt"}).assign(tgt=rows["y"])
    same = P.equal_terms_study(d, {"same": ("tgt", rows["mu"].to_numpy(), rows["mu"].to_numpy())}, [3, 4], 1, n_boot=50, level=0.95)
    for fam in ("gaussian", "empirical"):
        assert same["same"][fam]["mean_gain"] == 0.0 and same["same"][fam]["season_share_improved"] == 0.0
    closer = rows["mu"].to_numpy() + 0.7 * (rows["y"].to_numpy() - rows["mu"].to_numpy())                                                   # a head that knows 70% of the outcome's deviation
    better = P.equal_terms_study(d, {"better": ("tgt", closer, rows["mu"].to_numpy())}, [3, 4], 1, n_boot=50, level=0.95)
    assert better["better"]["gaussian"]["mean_gain"] > 0 and better["better"]["gaussian"]["season_share_improved"] == 1.0


def test_pit_summary_is_flat_for_uniform_values_and_flags_a_pile_up():
    rng = np.random.default_rng(0)
    flat = P.pit_summary(rng.uniform(size=20000))
    assert len(flat["hist"]) == 10 and abs(sum(flat["hist"]) - 1.0) < 1e-12 and flat["max_abs_dev_se"] < 4.0
    pile = P.pit_summary(np.full(1000, 0.05))
    assert pile["hist"][0] == 1.0 and pile["max_abs_dev_se"] > 50.0


def test_pit_summary_pins_the_chi_square_and_the_distance_of_an_EMPTY_bin_from_flat():
    n = 9000
    v = np.concatenate([np.full(1000, (k + 0.5) / 10.0) for k in range(9)])               # nine deciles hold 1000 each; the tenth is empty
    r = P.pit_summary(v)
    se = math.sqrt(0.1 * 0.9 / n)
    assert r["hist"][9] == 0.0 and r["max_abs_dev_se"] == pytest.approx(0.1 / se)           # the largest miss is an EMPTY bin: a signed maximum would report 0.0111 / se
    assert r["chi2"] == pytest.approx(1000.0) and r["chi2_df"] == 9 and r["chi2_crit_5pct"] == pytest.approx(16.919)
    flat = P.pit_summary((np.arange(5000) + 0.5) / 5000.0)
    assert flat["chi2"] == pytest.approx(0.0, abs=1e-9) and flat["max_abs_dev_se"] == pytest.approx(0.0, abs=1e-9)


def test_j4_fails_on_the_upper_side_too_when_the_observed_covariance_is_far_below_the_implied_one(env):
    t = synth_table(rho=0.2, seed=6)
    df = t.df.copy()
    scored = df["season"] >= 2009
    df.loc[scored, "t"] = df.loc[scored, "mu_t"] + (df.loc[scored, "t"] - df.loc[scored, "mu_t"]) * 0.4      # scored totals far QUIETER than the pool says: observed cov(H, A) falls
    low = study(S.ResidualTable(df), env)["j4"]
    assert low["implied_cov_ha"] > low["ci_high"] and not low["inside"]


def test_season_t_interval_is_the_student_t_interval_over_seasons():
    per = dict(zip(range(2009, 2016), [7.69, 1.33, -0.43, 12.10, 1.21, 7.04, -1.77]))
    r = P.season_t_interval(per)
    v = np.array(list(per.values()))
    half = 2.447 * v.std(ddof=1) / math.sqrt(7)
    assert r["mean"] == pytest.approx(v.mean()) and r["ci_low"] == pytest.approx(v.mean() - half) and r["ci_high"] == pytest.approx(v.mean() + half) and r["n_seasons"] == 7
    assert math.isnan(P.season_t_interval({2009: 1.0})["ci_low"]) and math.isnan(P.season_t_interval(dict.fromkeys(range(2000, 2020), 1.0))["ci_low"])    # outside the table: NaN, not a guess


def test_paired_rmse_gain_reports_each_seasons_own_gain():
    rng = np.random.default_rng(3)
    season = np.repeat([2009, 2010, 2011], 30)
    week = np.tile(np.arange(30), 3)
    y = rng.normal(0, 10, 90)
    base, cand = y + rng.normal(0, 3, 90), y + rng.normal(0, 2, 90)
    g = P.paired_rmse_gain(y, base, cand, season, week, n_boot=50, level=0.95, seed=1)
    for s in (2009, 2010, 2011):
        m = season == s
        assert g["per_season_mse_gain"][s] == pytest.approx(np.mean((y[m] - base[m]) ** 2 - (y[m] - cand[m]) ** 2))
    assert np.mean(list(g["per_season_mse_gain"].values())) == pytest.approx(g["mse_gain"])           # equal-sized seasons: the mean of the seasons is the game-level mean
    assert g["season_t_interval"]["n_seasons"] == 3


def _brute_selection(y, season, cands, base, scheme, min_train=2):
    seasons = sorted(set(season.tolist()))
    keys = list(cands)
    gains, picks = [], {}
    for s in seasons:
        train = (season != s) if scheme == "loso" else (season < s)
        if len(set(season[train].tolist())) < (2 if scheme == "loso" else min_train):
            continue
        mse = {k: np.mean((y[train] - cands[k][train]) ** 2) for k in keys}
        best = min(keys, key=lambda k: (round(float(mse[k]), 9), keys.index(k)))
        picks[int(s)] = best
        te = season == s
        gains.append((y[te] - base[te]) ** 2 - (y[te] - cands[best][te]) ** 2)
    return picks, float(np.concatenate(gains).mean()), [float(g.mean()) for g in gains]


def test_selection_optimism_equals_a_brute_force_loop_and_a_truly_better_config_loses_nothing():
    rng = np.random.default_rng(11)
    season = np.repeat(np.arange(2009, 2016), 40)
    week = np.tile(np.arange(40), 7)
    y = rng.normal(45, 13, 280)
    base = y + rng.normal(0, 4, 280)
    cands = {f"c{i}": y + rng.normal(0, 4, 280) for i in range(6)}                          # six configurations with NO skill beyond the baseline's
    r = P.selection_optimism(y, season, week, cands, {"b": base}, n_boot=50, level=0.95, seed=1)
    for scheme in ("loso", "forward"):
        picks, gain, per = _brute_selection(y, season, cands, base, scheme)
        assert r[scheme]["picks"] == picks and r[scheme]["vs"]["b"]["selected_mse_gain"] == pytest.approx(gain)
        assert r[scheme]["vs"]["b"]["season_share_improved"] == pytest.approx(np.mean([x > 0 for x in per]))
    assert set(r["forward"]["picks"]) == set(range(2011, 2016)) and set(r["loso"]["picks"]) == set(range(2009, 2016))     # forward needs two earlier seasons
    # picking among noise configurations on the SAME games can only look as good or better than picking on the other seasons (equal when every held-out season picks the in-sample winner)
    assert r["loso"]["vs"]["b"]["in_sample_mse_gain_same_games"] >= r["loso"]["vs"]["b"]["selected_mse_gain"] - 1e-12
    assert any(len(set(v["picks"].values())) > 1 for v in (r["loso"], r["forward"]))                # the scheme does re-select by season, so the brute-force equality above is not trivial
    # one configuration that really is better in every season: it is picked everywhere, so nothing is lost to selection
    cands["good"] = y + rng.normal(0, 1, 280)
    r2 = P.selection_optimism(y, season, week, cands, {"b": base}, n_boot=50, level=0.95, seed=1)
    assert set(r2["loso"]["picks"].values()) == {"good"} and r2["in_sample_pick"] == "good"
    assert r2["loso"]["vs"]["b"]["selected_mse_gain"] == pytest.approx(r2["loso"]["vs"]["b"]["in_sample_mse_gain_same_games"])
    assert r2["loso"]["vs"]["b"]["selected_mse_gain"] > 0


def test_held_out_selection_never_scores_a_season_with_the_configuration_that_was_best_only_in_that_season():
    """Configuration c_k is exact in season k and off by 3.5 (plus a small per-configuration step) everywhere else. Chosen on ALL seasons, c_2009 wins; chosen on the
    OTHER seasons (leave-one-season-out), season 2009 must be scored with c_2010, so the held-out gain is below the in-sample gain on the same games."""
    seasons = list(range(2009, 2016))
    season = np.repeat(seasons, 10)
    week = np.tile(np.arange(10), 7)
    y = np.zeros(70)
    base = np.full(70, 4.0)
    cands = {f"c{k}": np.where(season == k, 0.0, 3.5 + 0.01 * i) for i, k in enumerate(seasons)}
    r = P.selection_optimism(y, season, week, cands, {"b": base}, n_boot=20, level=0.95, seed=1)
    assert r["in_sample_pick"] == "c2009"
    assert r["loso"]["picks"] == {2009: "c2010", **{s: "c2009" for s in seasons[1:]}}            # the scored season is NOT in the choosing set
    held = {s: 16.0 - (3.51 ** 2 if s == 2009 else 3.5 ** 2) for s in seasons}
    v = r["loso"]["vs"]["b"]
    assert v["per_season_mse_gain"] == pytest.approx(held)
    assert v["selected_mse_gain"] == pytest.approx(np.mean(list(held.values())))
    assert v["in_sample_mse_gain_same_games"] == pytest.approx((16.0 + 6 * (16.0 - 3.5 ** 2)) / 7)          # the in-sample pick scored on the same games, not the held-out picks
    assert v["in_sample_mse_gain_same_games"] - v["selected_mse_gain"] > 1.5
    assert r["forward"]["picks"] == {s: "c2009" for s in seasons[2:]}                             # 2009 is always in the earlier seasons
    assert r["forward"]["vs"]["b"]["selected_mse_gain"] == pytest.approx(16.0 - 3.5 ** 2)


def test_the_t2_gate_needs_a_strictly_better_mean_and_enough_strictly_improved_seasons():
    season = np.repeat([1, 2, 3], 2)
    y = np.zeros(6)
    base = np.ones(6)
    assert P.t2_gate_passes(y, np.full(6, 0.5), base, season, 1.0)                                 # better everywhere
    cand = np.array([0.5, 0.5, 0.5, 0.5, 1.0, 1.0])                                                 # season 3 tied: not improved
    assert P.t2_gate_passes(y, cand, base, season, 2 / 3) and not P.t2_gate_passes(y, cand, base, season, 0.67)
    assert not P.t2_gate_passes(y, base, base, season, 0.0)                                         # equal mean: the point estimate must be strictly better
    worse = np.array([0.0, 0.0, 0.0, 0.0, 3.0, 3.0])                                                # two seasons better, but the mean is worse
    assert not P.t2_gate_passes(y, worse, base, season, 0.5)


def test_the_real_data_total_head_rule_and_the_placebo_t2_gate_agree():
    # the study decides T2 with total_head_rule(paired_rmse_gain(...)); the placebos use t2_gate_passes. They must be the same rule.
    rng = np.random.default_rng(31)
    agree_true = agree_false = 0
    for i in range(300):
        n_s = int(rng.integers(3, 8))
        season = np.repeat(np.arange(n_s), 20)
        week = np.tile(np.arange(20), n_s)
        y = rng.normal(44, 13, len(season))
        base = y + rng.normal(0, 13, len(season))
        cand = y + rng.normal(0, 13 - rng.uniform(-0.6, 0.8), len(season))
        need = float(rng.choice([0.5, 5 / 7, 0.7]))
        gain = P.paired_rmse_gain(y, base, cand, season, week, n_boot=10, level=0.95, seed=i)
        met = P.total_head_rule(gain, need)[0]["met"]
        assert met == P.t2_gate_passes(y, cand, base, season, need), i
        agree_true += met
        agree_false += not met
    assert agree_true > 20 and agree_false > 20                                                    # both branches exercised


def test_the_placebo_summary_counts_a_tie_with_the_real_gain_as_reaching_it():
    s = P._placebo_summary([1.0, 2.0, 3.0, 3.0], 3.0)
    assert s["share_placebo_ge_real"] == 0.5 and s["placebo_max"] == 3.0 and s["n"] == 4 and s["placebo_mean"] == 2.25
    assert P._placebo_summary([1.0, 2.0], 2.0000001)["share_placebo_ge_real"] == 0.0


def _sleepy(x):
    import time
    time.sleep(x)
    return x


def test_the_worker_pool_returns_in_order_and_a_hung_pool_times_out_instead_of_waiting_forever():
    import multiprocessing as mp
    assert P._pool_map(_sleepy, [0.0, 0.01, 0.0], 1, 1.0) == [0.0, 0.01, 0.0]
    assert P._pool_map(_sleepy, [0.0, 0.01, 0.0], 2, 30.0) == [0.0, 0.01, 0.0]
    with pytest.raises(mp.TimeoutError):
        P._pool_map(_sleepy, [5.0, 5.0], 2, 0.5)
