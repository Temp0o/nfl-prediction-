import numpy as np
import pytest

from nflpred.evaluation.promotion import decide


def data(effect, seasons=10, weeks=17, per_week=16, noise=0.2, seed=0, season_effects=None):
    rng = np.random.default_rng(seed)
    s = np.repeat(np.arange(2010, 2010 + seasons), weeks * per_week)
    wk = np.tile(np.repeat(np.arange(weeks), per_week), seasons)
    groups = np.array([f"{a}-{b}" for a, b in zip(s, wk)])
    eff = np.full(len(s), effect, dtype=float)
    if season_effects is not None:
        eff = np.array([season_effects.get(int(x), 0.0) for x in s])
    return rng.normal(eff, noise), groups, s


def test_clear_consistent_improvement_is_promoted(cfg):
    d, g, s = data(-0.02)
    out = decide(d, g, s, cfg.promotion, cfg.evaluation)
    assert out.promote and out.ci_high < 0 and out.season_consistency >= 0.7


def test_no_real_difference_is_not_promoted(cfg):
    d, g, s = data(0.0)
    out = decide(d, g, s, cfg.promotion, cfg.evaluation)
    assert not out.promote and any("exclude zero" in r for r in out.reasons)


def test_worse_model_is_not_promoted_and_is_called_worse(cfg):
    d, g, s = data(+0.02)
    out = decide(d, g, s, cfg.promotion, cfg.evaluation)
    assert not out.promote
    assert any("significantly WORSE" in r for r in out.reasons)
    assert not any("does not exclude zero" in r for r in out.reasons)


def test_big_win_in_one_season_cannot_carry_the_rule(cfg):
    d, g, s = data(0, season_effects={2010: -0.5, **{y: 0.01 for y in range(2011, 2020)}}, seed=3)
    out = decide(d, g, s, cfg.promotion, cfg.evaluation)
    assert not out.promote and out.season_consistency < cfg.promotion.min_season_consistency
