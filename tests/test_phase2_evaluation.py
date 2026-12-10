"""Phase 2 step 3: regression walk-forward, calibration, family-wise inference, window guard."""
import numpy as np
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.evaluation import calibration as C
from nflpred.evaluation import multiplicity as MP
from nflpred.evaluation.phase2_splits import Phase2ScopeError, authorize_window
from nflpred.evaluation.regression import (GaussianLinear, OracleLeakError, RegressionSpec, summarize_regression,
                                           walk_forward_regression)
from nflpred.evaluation.splits import LockboxError, Splits
from nflpred.features.config import load_phase2_config
from nflpred.models.base import MarketLeakError


# ------------------------------------------------------------------ calibration
def test_calibration_slope_recovers_known_miscalibration():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.15, 0.85, 40000)
    y = rng.random(40000) < p
    assert C.calibration_slope_intercept(y, p)["slope"] == pytest.approx(1.0, abs=0.06)
    logit = np.log(p / (1 - p))
    over = 1 / (1 + np.exp(-2.0 * logit))        # predictions twice as extreme as the truth -> slope ~0.5
    assert C.calibration_slope_intercept(y, over)["slope"] == pytest.approx(0.5, abs=0.06)
    under = 1 / (1 + np.exp(-0.5 * logit))       # too timid -> slope ~2
    assert C.calibration_slope_intercept(y, under)["slope"] == pytest.approx(2.0, abs=0.25)
    assert np.isnan(C.calibration_slope_intercept(y, np.full(len(y), 0.5))["slope"])


def test_calibration_slope_ci_brackets_the_estimate():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.2, 0.8, 3000)
    y = rng.random(3000) < p
    groups = np.repeat(np.arange(150), 20)
    r = C.calibration_slope_ci(y, p, groups, n_boot=200, level=0.95, seed=3)
    assert r["slope_ci_low"] < r["slope"] < r["slope_ci_high"]


def test_gaussian_scores():
    rng = np.random.default_rng(2)
    y = rng.normal(0, 13.0, 50000)
    nll = {s: C.gaussian_nll_per_game(y, 0, s).mean() for s in (8, 13, 18)}
    assert nll[13] < nll[8] and nll[13] < nll[18]                       # minimised at the true spread
    crps = {s: C.gaussian_crps_per_game(y, 0, s).mean() for s in (8, 13, 18)}
    assert crps[13] < crps[8] and crps[13] < crps[18]
    # closed-form CRPS against numerical integration for one forecast
    z = np.linspace(-12, 12, 200001)
    F = C.normal_cdf(z)
    obs = 1.7
    numeric = np.trapezoid((F - (z >= obs)) ** 2, z)
    assert C.gaussian_crps_per_game([obs], [0.0], [1.0])[0] == pytest.approx(numeric, rel=1e-4)
    cov = C.interval_coverage(y, np.zeros_like(y), np.full_like(y, 13.0))
    assert cov["0.5"] == pytest.approx(0.5, abs=0.01) and cov["0.95"] == pytest.approx(0.95, abs=0.01)


# ------------------------------------------------------------------ regression walk-forward
def margin_frame(seed=0, seasons=range(2003, 2012), per=120, noise=10.0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in seasons:
        for i in range(per):
            x = rng.normal()
            rows.append({"game_id": f"{s}_{i}", "season": s, "week": i // 8 + 1, "x": x, "margin": 3 * x + rng.normal(0, noise)})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def spec(**kw):
    base = dict(name="m", version="1", features=("x",), factory=lambda: GaussianLinear(1.0))
    base.update(kw)
    return RegressionSpec(**base)


def test_regression_recovers_the_signal_and_spread(cfg):
    df = margin_frame()
    scored = Splits(cfg.splits).authorize([2009, 2010, 2011], "dev", "test")
    pred = walk_forward_regression(df, spec(), scored)
    assert set(pred["season"]) == {2009, 2010, 2011}
    r = summarize_regression(pred, n_boot=300, level=0.95, seed=1)
    assert r["rmse"]["value"] == pytest.approx(10.0, abs=0.8) and r["rmse"]["ci_low"] < r["rmse"]["value"] < r["rmse"]["ci_high"]
    assert r["interval_coverage"]["0.95"] == pytest.approx(0.95, abs=0.04)
    assert abs(r["bias"]) < 2.0                      # 360 scored games: standard error ~0.55


def test_regression_training_never_sees_the_scored_season_or_later(cfg):
    df = margin_frame()
    scored = Splits(cfg.splits).authorize([2010], "dev", "test")
    a = walk_forward_regression(df, spec(), scored)
    df2 = df.copy()
    df2.loc[df2["season"] >= 2010, "margin"] += 500.0          # corrupt the scored season and everything after it
    b = walk_forward_regression(df2, spec(), scored)
    assert np.allclose(a["yhat"], b["yhat"]) and np.allclose(a["sigma"], b["sigma"])   # predictions cannot move


def test_regression_requires_an_authorisation_token(cfg):
    with pytest.raises(TypeError):
        walk_forward_regression(margin_frame(), spec(), [2009])


def test_regression_refuses_market_and_oracle_features(cfg):
    df = margin_frame().assign(spread_line=1.0, oracle_qb=1.0)
    scored = Splits(cfg.splits).authorize([2009], "dev", "test")
    with pytest.raises(MarketLeakError):
        walk_forward_regression(df, spec(features=("x", "spread_line")), scored)
    with pytest.raises(OracleLeakError):
        walk_forward_regression(df, spec(features=("x", "oracle_qb")), scored)
    walk_forward_regression(df, spec(features=("x", "oracle_qb"), diagnostic_only=True), scored)   # explicit diagnostics are allowed


def test_gaussian_linear_imputes_from_training_medians_not_zero():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(5, 1, 500)})
    y = 2 * X["x"] + rng.normal(0, 1, 500)
    m = GaussianLinear(0.1).fit(X, y)
    miss = m.predict(pd.DataFrame({"x": [np.nan]}))[0]
    at_median = m.predict(pd.DataFrame({"x": [X["x"].median()]}))[0]
    assert miss == pytest.approx(at_median) and abs(miss) > 5          # a zero-fill would give ~ -10 or 0, not ~10
    assert m.predict_sigma(X)[0] == pytest.approx(1.0, abs=0.1)


# ------------------------------------------------------------------ family-wise inference
def simulate_family(rng, k=10, clusters=60, per=20, effects=None):
    groups = np.repeat(np.arange(clusters), per)
    cluster_fx = rng.normal(0, 0.3, (k, clusters))[:, groups]
    d = rng.normal(0, 1.0, (k, clusters * per)) + cluster_fx
    if effects:
        for i, e in effects.items():
            d[i] += e
    return {f"F{i + 1}": d[i] for i in range(k)}, groups


def test_family_wise_error_is_controlled_while_naive_intervals_are_not():
    rng = np.random.default_rng(7)
    sim_hits = naive_hits = holm_hits = maxt_hits = 0
    reps = 150
    for r in range(reps):
        diffs, groups = simulate_family(rng)
        res = MP.analyze_family(diffs, groups, level=0.95, n_boot=400, seed=r)
        sim_hits += bool((res.ci_simultaneous[:, 1] < 0).any() or (res.ci_simultaneous[:, 0] > 0).any())
        naive_hits += bool((res.ci_individual[:, 1] < 0).any() or (res.ci_individual[:, 0] > 0).any())
        holm_hits += bool((res.p_holm < 0.05).any())
        maxt_hits += bool((res.p_maxt < 0.05).any())
    assert naive_hits / reps > 0.25                         # ten naive 95% intervals falsely flag something far too often
    assert sim_hits / reps < 0.12                           # the simultaneous intervals do not
    assert holm_hits / reps < 0.10 and maxt_hits / reps < 0.10


def test_a_real_effect_is_still_detected_after_adjustment():
    rng = np.random.default_rng(3)
    diffs, groups = simulate_family(rng, effects={2: -0.25})
    res = MP.analyze_family(diffs, groups, n_boot=1000, seed=1)
    t = res.to_frame()
    assert t.loc["F3", "ci_sim_high"] < 0 and t.loc["F3", "p_maxt"] < 0.05
    assert not (t.drop(index="F3")["ci_sim_high"] < 0).any()


def test_adjusted_p_values_are_ordered_and_comparisons_share_resamples():
    rng = np.random.default_rng(5)
    diffs, groups = simulate_family(rng, effects={0: -0.2, 1: -0.1})
    t = MP.analyze_family(diffs, groups, n_boot=800, seed=2).to_frame()
    assert (t["p_holm"] >= t["p_raw"] - 1e-12).all() and (t["p_maxt"] >= t["p_raw"] - 1e-12).all()
    assert (t["ci_sim_high"] >= t["ci_ind_high"] - 1e-12).all()          # simultaneous intervals are wider
    same = {"A": diffs["F1"], "B": diffs["F1"].copy()}
    ts = MP.analyze_family(same, groups, n_boot=500, seed=2).to_frame()
    assert ts.loc["A", "p_raw"] == ts.loc["B", "p_raw"] and ts.loc["A", "ci_ind_low"] == ts.loc["B", "ci_ind_low"]


def test_holm_matches_the_textbook_example():
    assert np.allclose(MP.holm(np.array([0.01, 0.04, 0.03, 0.005])), [0.03, 0.06, 0.06, 0.02])


def test_screening_requires_the_adjusted_interval_and_season_consistency():
    rng = np.random.default_rng(11)
    diffs, groups = simulate_family(rng, effects={0: -0.4})
    seasons = np.repeat(np.arange(2009, 2009 + 6), len(groups) // 6)
    res = MP.analyze_family(diffs, groups, n_boot=800, seed=4)
    tab = MP.screening_table(res, diffs, seasons, min_season_share=0.7)
    assert bool(tab.loc["F1", "pass"]) and tab["pass"].sum() == 1
    flipped = {k: (v if k != "F1" else np.where(seasons == 2009, np.abs(v) + 5, v)) for k, v in diffs.items()}   # one season much worse
    tab2 = MP.screening_table(MP.analyze_family(flipped, groups, n_boot=800, seed=4), flipped, seasons, min_season_share=0.99)
    assert not tab2["pass"].any()


# ------------------------------------------------------------------ window guard
def test_windows_map_to_phase0_purposes_and_contaminated_seasons_are_unreachable(cfg):
    p2 = load_phase2_config()
    assert authorize_window(cfg, p2, "tune", "t").seasons == tuple(range(2009, 2016))
    assert authorize_window(cfg, p2, "confirm", "c").purpose == "dev"
    assert authorize_window(cfg, p2, "validation", "v").seasons == (2022, 2023)
    assert authorize_window(cfg, p2, "live", "informational", live_through=2026).seasons == (2026,)
    with pytest.raises(Phase2ScopeError, match="contaminated"):
        authorize_window(cfg, p2, "contaminated", "x")
    with pytest.raises(Phase2ScopeError):
        authorize_window(cfg, p2, "tune", "")
    with pytest.raises(LockboxError):                                    # the Phase 0 guard still refuses it independently
        Splits(cfg.splits).authorize([2024], "dev", "x")
