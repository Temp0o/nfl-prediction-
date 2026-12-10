"""Step 5b: ladder specifications, the oracle/market guards and the margin-to-probability wrapper."""
import numpy as np
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.evaluation import metrics as M
from nflpred.evaluation.phase2_splits import authorize_window
from nflpred.evaluation.regression import OracleLeakError, walk_forward_regression
from nflpred.evaluation.walkforward import walk_forward
from nflpred.features.config import load_phase2_config
from nflpred.models import game_model as G
from nflpred.models.base import MarketLeakError


def test_b0_has_no_quarterback_or_oracle_or_market_columns():
    b = G.b0()
    assert b.features == G.B0_FEATURES and not b.diagnostic_only
    assert not any(("qb" in f) or f.startswith("oracle_") for f in b.features)


def test_oracle_features_need_a_diagnostic_spec_and_stay_visibly_diagnostic():
    with pytest.raises(OracleLeakError):
        G.LadderSpec("x", (), G.B0_FEATURES + ("oracle_qb_diff",))
    d = G.LadderSpec("x", (), G.B0_FEATURES + ("oracle_qb_diff",), diagnostic_only=True)
    assert d.regression().diagnostic_only and d.classifier().name.startswith("DIAGNOSTIC-oracle:")
    nd = G.LadderSpec("x", (), G.B0_FEATURES + ("oracle_qb_diff",), diagnostic_only=True)
    assert d.spec_hash() == nd.spec_hash()                          # hashing is by content, not by object identity


def test_market_features_are_refused_even_for_diagnostics():
    for flag in (False, True):
        with pytest.raises(MarketLeakError):
            G.LadderSpec("x", (), G.B0_FEATURES + ("spread_line",), diagnostic_only=flag)


def test_duplicate_features_are_refused():
    with pytest.raises(ValueError):
        G.LadderSpec("x", (), ("elo_diff", "elo_diff"))


def test_family_specs_are_b0_plus_exactly_one_group_each():
    p2 = load_phase2_config()
    fam = tuple(f for f in p2.screening_family if int(f.split("_")[0][1:]) <= 8)
    specs = G.family_specs(fam)
    assert list(specs) == list(fam)
    for fid, s in specs.items():
        extra = set(s.features) - set(G.B0_FEATURES)
        assert extra == set(G.GROUP_FEATURES[fid.split("_", 1)[1]]) and len(s.groups) == 1
    assert len({s.spec_hash() for s in specs.values()}) == len(specs)


def test_every_group_feature_column_is_a_registered_column():
    from nflpred.features import registry
    for g, cols in G.GROUP_FEATURES.items():
        assert set(cols) <= set(registry.get(g).columns), g


def test_spec_hash_is_stable_and_sensitive():
    a, b = G.with_groups("sack_rates"), G.with_groups("sack_rates")
    assert a.spec_hash() == b.spec_hash() and a.classifier().spec_hash() == b.classifier().spec_hash()
    assert a.spec_hash() != G.with_groups("explosive_rates").spec_hash()


# ------------------------------------------------------------------ margin -> probability
def test_margin_to_win_prob_properties():
    p = G.margin_to_win_prob(np.array([-20.0, -3, 0, 3, 20]), 13.0)
    assert np.all(np.diff(p) > 0) and abs(p[2] - 0.5) < 1e-12 and np.allclose(p + p[::-1], 1.0)
    assert G.margin_to_win_prob(10.0, 1e-3) == pytest.approx(1.0) and G.margin_to_win_prob(-10.0, 1e-3) == pytest.approx(0.0, abs=1e-9)
    assert G.margin_to_win_prob(3.0, 5.0) > G.margin_to_win_prob(3.0, 20.0)          # wider spread -> less certain
    with pytest.raises(ValueError):
        G.margin_to_win_prob(1.0, 0.0)


def test_margin_to_win_prob_is_calibrated_on_gaussian_data():
    rng = np.random.default_rng(0)
    mu = rng.normal(1.5, 6, 20000)
    margin = np.rint(mu + rng.normal(0, 13, 20000))
    win = np.where(margin > 0, 1.0, np.where(margin == 0, 0.5, 0.0))
    p = G.margin_to_win_prob(mu, 13.0)
    assert abs(p.mean() - win.mean()) < 0.01


# ------------------------------------------------------------------ plumbing through the Phase 0 / Phase 2 evaluation paths
def _toy(n_per_season=300, seasons=range(2005, 2013), seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for s in seasons:
        for i in range(n_per_season):
            strength, noise_feat = rng.normal(0, 1), rng.normal(0, 1)
            margin = round(4 * strength + rng.normal(0, 12))
            rows.append({"game_id": f"{s}_{i}", "season": s, "week": 1 + i % 17, "elo_diff": strength * 20 + rng.normal(0, 40),
                         "rest_diff": rng.integers(-3, 4), "neutral_site": 0.0, "is_playoff": 0.0, "div_game": float(rng.integers(0, 2)),
                         "indoor_prior": rng.random(), "score_margin_edge": strength + rng.normal(0, 0.5), "sack_rate_edge": noise_feat,
                         "margin": float(margin), "home_win": float(margin > 0), "tie": int(margin == 0)})
    return pd.DataFrame(rows)


def test_ladder_specs_run_through_both_evaluation_paths_and_signal_beats_noise():
    cfg, p2 = load_config(), load_phase2_config()
    df = _toy(seasons=range(2005, 2016))
    scored = authorize_window(cfg, p2, "tune", "unit test on synthetic data")
    ll = {}
    for g in (None, "score_ridge", "sack_rates"):
        s = G.b0() if g is None else G.with_groups(g)
        pred = walk_forward(df, s.classifier(), scored)
        ll[g] = M.logloss_per_game(pred["y"], pred["p"]).mean()
        reg = walk_forward_regression(df, s.regression(), scored)
        assert reg["sigma"].notna().all() and len(reg) == len(pred) + int((df["season"].isin(scored.seasons) & (df["tie"] == 1)).sum())   # the classifier path drops ties
    assert ll["score_ridge"] < ll[None] - 0.01          # a real signal helps
    assert ll["sack_rates"] > ll[None] - 0.003          # pure noise does not
