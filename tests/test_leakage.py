import numpy as np
import pandas as pd
import pytest

from nflpred.data.asof import LeakageError
from nflpred.evaluation.leakage import assert_no_lookahead, assert_no_outcome_features


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    n = 120
    return pd.DataFrame({"game_id": [f"g{i}" for i in range(n)],
                         "gameday": pd.date_range("2022-09-01", periods=n, freq="D"),
                         "margin": rng.normal(size=n), "rest": rng.integers(3, 10, n)})


def clean_fn(f):
    """Form feature from strictly earlier games (shifted) + a pre-game attribute."""
    out = f[["game_id", "rest"]].copy()
    out["form"] = f["margin"].shift(1).expanding(min_periods=1).mean()
    return out


def leaky_fn(f):
    """Peeks: the 'form' average includes the game's own result."""
    out = f[["game_id", "rest"]].copy()
    out["form"] = f["margin"].expanding(min_periods=1).mean()
    return out


def far_future_leak_fn(f):
    """Subtle: uses the next game's result."""
    out = f[["game_id", "rest"]].copy()
    out["form"] = f["margin"].shift(-1)
    return out


CUTS = ["2022-10-15", "2022-12-01"]


def test_clean_pipeline_passes(frame):
    assert_no_lookahead(clean_fn, frame, cutoffs=CUTS, outcome_cols=["margin"])


@pytest.mark.parametrize("fn", [leaky_fn, far_future_leak_fn])
def test_detector_catches_leaks_negative_control(frame, fn):
    with pytest.raises(LeakageError, match="look-ahead"):
        assert_no_lookahead(fn, frame, cutoffs=CUTS, outcome_cols=["margin"])


def test_outcome_columns_cannot_be_used_as_features():
    assert_no_outcome_features(["elo_diff", "rest_diff"], ["home_score", "margin"])
    with pytest.raises(LeakageError, match="margin"):
        assert_no_outcome_features(["elo_diff", "margin"], ["home_score", "margin"])
