"""QB2: plain-number model equals the fitted pipeline, factors add up, the change feature ignores the actual starter, seasons are respected."""
import numpy as np
import pandas as pd
import pytest

from nflpred.models import game_model as G
from nflpred.models import qb2
from nflpred.features.qb_change import qb_change
from test_phase2_qb import ctx_of, p2, small_training_floor, team_game_of, world  # noqa: F401  (pytest fixtures)


def table(n=900, seed=3) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    f = list(qb2.spec().features)
    d = pd.DataFrame(r.normal(size=(n, len(f))), columns=f)
    d.loc[r.random(n) < 0.1, "indoor_prior"] = np.nan
    d["season"] = r.integers(2010, 2020, n)
    d["margin"] = np.round(3 * d["elo_diff"] + 2 * d["qb_change_diff"] + r.normal(0, 12, n))
    d["home_win"], d["tie"], d["game_id"] = (d["margin"] > 0).astype(float), (d["margin"] == 0).astype(float), [f"g{i}" for i in range(n)]
    return d


def test_plain_numbers_equal_the_pipeline_and_survive_json(tmp_path):
    d = table()
    train, new = d[d["season"] < 2019], d[d["season"] == 2019]
    m = qb2.fit(train, 2019, offset=False)
    t = train[train["tie"] == 0]
    f = list(qb2.spec().features)
    pipe = G.logreg_factory().fit(t[f], t["home_win"])
    np.testing.assert_allclose(m.predict(new), pipe.predict_proba(new[f])[:, 1], atol=1e-12)
    h = G.margin_factory().fit(t[f], t["margin"])
    np.testing.assert_allclose(m.margin(new), h.predict(new[f]), atol=1e-9)
    p = tmp_path / "m.json"
    p.write_text('{"model": ' + m.to_json() + "}")
    np.testing.assert_allclose(qb2.Fitted.load(p).predict(new), m.predict(new), atol=1e-15)


def test_factors_add_up_to_the_probability():
    d = table()
    m = qb2.fit(d[d["season"] < 2019], 2019, offset=True)
    new = d[d["season"] == 2019]
    f = m.factors(new)
    assert list(f.columns) == [*qb2.FACTORS, "Home field"]
    np.testing.assert_allclose(1 / (1 + np.exp(-f.sum(axis=1))), m.predict(new), atol=1e-12)
    assert m.offset != 0.0


def test_every_model_column_belongs_to_one_factor():
    cols = [c for v in qb2.FACTORS.values() for c in v]
    assert sorted(cols) == sorted(qb2.spec().features)


def test_training_on_the_target_season_is_refused():
    d = table()
    with pytest.raises(ValueError):
        qb2.fit(d, 2019, offset=False)


def test_change_ignores_who_really_started_the_game_and_reacts_to_who_started_before(world, p2):  # noqa: F811
    def swapped(ctx, game_id, team):
        q = ctx.qb_game.copy()
        q.loc[(q["game_id"] == game_id) & (q["team"] == team) & q["started"].astype(bool), "qb_id"] = "SOMEONE_NEW"
        return q
    from dataclasses import replace
    ctx = ctx_of(world, p2)
    now, before = (team_game_of(ctx, "KC", k)["game_id"] for k in (6, 5))
    base = qb_change(ctx_of(world, p2))["qb_change_diff"]
    same = qb_change(replace(ctx_of(world, p2), qb_game=swapped(ctx, now, "KC")))["qb_change_diff"]
    moved = qb_change(replace(ctx_of(world, p2), qb_game=swapped(ctx, before, "KC")))["qb_change_diff"]
    assert np.isclose(base[now], same[now], atol=1e-12, equal_nan=True)
    assert np.isfinite(base[now]) and not np.isclose(base[now], moved[now], atol=1e-9)
