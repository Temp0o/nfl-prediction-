import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from nflpred.evaluation.splits import LockboxError, ScoredSeasons, SplitError, Splits
from nflpred.evaluation.walkforward import walk_forward
from nflpred.models.base import ModelSpec


@pytest.fixture
def splits(cfg):
    return Splits(cfg.splits)


def spec(factory=lambda: LogisticRegression()):
    return ModelSpec(name="t", version="1", features=("x",), factory=factory)


def test_partitions(splits):
    got = {s: splits.partition_of(s) for s in (1999, 2008, 2009, 2021, 2022, 2023, 2024, 2025, 2026, 2030)}
    assert got == {1999: "warmup", 2008: "warmup", 2009: "dev", 2021: "dev", 2022: "validation", 2023: "validation",
                   2024: "lockbox", 2025: "lockbox", 2026: "live", 2030: "live"}


def test_each_purpose_only_scores_its_own_partition(splits):
    assert splits.authorize([2015], "dev").seasons == (2015,)
    assert splits.authorize([2022, 2023], "validation").purpose == "validation"
    assert splits.authorize([2026, 2027], "live").seasons == (2026, 2027)
    with pytest.raises(SplitError):
        splits.authorize([2022], "dev")            # validation season, dev purpose
    with pytest.raises(SplitError):
        splits.authorize([2005], "dev")            # warm-up seasons are never scored
    with pytest.raises(SplitError):
        splits.authorize([2015], "nonsense")
    with pytest.raises(SplitError):
        splits.authorize([], "dev")


@pytest.mark.parametrize("purpose", ["dev", "validation", "live"])
def test_lockbox_is_sealed_for_ordinary_purposes(splits, purpose):
    with pytest.raises(LockboxError):
        splits.authorize([2024], purpose)
    with pytest.raises(LockboxError):
        splits.authorize([2021, 2022, 2024], purpose, reason="please")   # a reason does not unlock it


def test_lockbox_needs_explicit_reason_and_only_lockbox_seasons(splits):
    with pytest.raises(LockboxError):
        splits.authorize([2024, 2025], "lockbox")
    ok = splits.authorize([2024, 2025], "lockbox", reason="final frozen-model evaluation")
    assert ok.touches_lockbox
    with pytest.raises(SplitError):
        splits.authorize([2023, 2024], "lockbox", reason="x")


def test_legacy_reproduction_requires_reason_and_flags_contamination(splits):
    with pytest.raises(SplitError):
        splits.authorize(range(2020, 2027), "legacy_reproduction")
    sc = splits.authorize(range(2020, 2027), "legacy_reproduction", reason="reproduce v0")
    assert sc.touches_lockbox
    assert not splits.authorize(range(2010, 2020), "legacy_reproduction", reason="r").touches_lockbox


def test_walk_forward_rejects_unauthorised_season_lists(games, splits):
    with pytest.raises(TypeError, match="authorised"):
        walk_forward(games, spec(), [2010, 2011])
    forged = ScoredSeasons((2024,), "dev", None, False, object())
    with pytest.raises(TypeError):
        walk_forward(games, spec(), forged)


class Spy(LogisticRegression):
    """Records which rows each fold trained on."""
    seen = []

    def fit(self, X, y, **kw):
        Spy.seen.append(X.index.to_numpy())
        return super().fit(X, y, **kw)


def test_walk_forward_never_trains_on_the_season_it_predicts(games, splits):
    Spy.seen = []
    seasons = [2010, 2011, 2012]
    pred = walk_forward(games, spec(Spy), splits.authorize(seasons, "dev"))
    assert len(Spy.seen) == 3
    for s, idx in zip(seasons, Spy.seen):
        assert games.loc[idx, "season"].max() < s
        assert (games.loc[idx, "season"] == s - 1).any(), "expanding window includes all earlier seasons"
    assert sorted(pred.season.unique()) == seasons
    assert set(pred.game_id) == set(games[games.season.isin(seasons)].game_id)


def test_walk_forward_filters_ties_and_is_deterministic(games, splits):
    g = games.copy()
    g.loc[g.index[::7], "tie"] = 1
    sc = splits.authorize([2015, 2016], "dev")
    a, b = walk_forward(g, spec(), sc), walk_forward(g, spec(), sc)
    pd.testing.assert_frame_equal(a, b)
    assert not set(a.game_id) & set(g[g.tie == 1].game_id)
    assert a.p.between(0, 1).all() and {"game_id", "season", "week", "y", "p"} <= set(a.columns)


def test_walk_forward_actually_learns_the_signal(games, splits):
    pred = walk_forward(games, spec(), splits.authorize(range(2012, 2022), "dev"))
    assert ((pred.p > 0.5) == pred.y).mean() > 0.62


def test_walk_forward_needs_prior_training_data(games, splits):
    with pytest.raises(SplitError):
        walk_forward(games[games.season >= 2009], spec(), splits.authorize([2009], "dev"))


def test_spec_hash_tracks_model_config_but_not_description():
    a = ModelSpec("m", "1", ("x",), lambda: LogisticRegression(C=1.0))
    b = ModelSpec("m", "1", ("x",), lambda: LogisticRegression(C=0.5))
    c = ModelSpec("m", "1", ("x",), lambda: LogisticRegression(C=1.0), description="different words")
    assert a.spec_hash() != b.spec_hash() and a.spec_hash() == c.spec_hash()


def test_market_features_are_flagged_and_cannot_be_independent():
    from nflpred.models.base import MarketLeakError, assert_independent
    clean = ModelSpec("i", "1", ("elo_diff", "qb_diff", "rest_diff"), LogisticRegression)
    dirty = ModelSpec("m", "1", ("elo_diff", "market_margin"), LogisticRegression)
    assert not clean.uses_market and dirty.uses_market
    assert_independent(clean)
    with pytest.raises(MarketLeakError, match="market_margin"):
        assert_independent(dirty)
    for f in ("spread_line", "home_moneyline", "total_line", "vegas_wp"):
        assert ModelSpec("x", "1", (f,), LogisticRegression).uses_market
