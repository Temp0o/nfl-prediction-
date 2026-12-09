"""Leakage tests against the REAL original feature pipeline (src/features.py), plus a negative control
proving these tests would catch a leak if one existed."""
import pandas as pd
import pytest

from nflpred.data import legacy
from nflpred.data.asof import LeakageError
from nflpred.evaluation.leakage import assert_no_lookahead, assert_no_outcome_features
from nflpred.models import baseline_v0 as v0

pytestmark = pytest.mark.baseline
CUTOFFS = ["2019-11-03", "2022-10-09", "2026-10-11"]      # mid-season Sundays: past, recent, and in-progress


@pytest.fixture(scope="module")
def parts(cfg, store, v0_snapshot_id):
    enr = store.read_csv(v0_snapshot_id, "games_enriched.csv", parse_dates=["gameday"])
    up = store.read_csv(v0_snapshot_id, "games_upcoming.csv", parse_dates=["gameday"])
    frame = pd.concat([enr, up], ignore_index=True)
    frame = frame[frame.season >= 2016].reset_index(drop=True)    # Elo etc. still warm up; keeps tests fast
    return frame, list(enr.columns)


def test_original_feature_pipeline_has_no_lookahead(cfg, parts):
    frame, cols = parts
    out = legacy.outcome_columns(cols)
    assert len(out) > 50
    fn = lambda f: legacy.build_legacy_features(f, cfg.paths.root, cols)
    assert_no_lookahead(fn, frame, cutoffs=CUTOFFS, outcome_cols=out)


def test_detector_catches_a_leak_injected_into_the_real_pipeline(cfg, parts, monkeypatch):
    """Negative control: make the real Elo feature peek at the game's own margin; the test must fail."""
    frame, cols = parts
    f = legacy.legacy_module("features", cfg.paths.root)
    real_add_elo = f.add_elo

    def leaky_add_elo(g, *a, **k):
        g = real_add_elo(g, *a, **k)
        g["elo_diff"] = g["elo_diff"] + 0.5 * (g["home_score"] - g["away_score"]).fillna(0)
        return g

    monkeypatch.setattr(f, "add_elo", leaky_add_elo)
    fn = lambda fr: legacy.build_legacy_features(fr, cfg.paths.root, cols)
    with pytest.raises(LeakageError, match="elo"):
        assert_no_lookahead(fn, frame, cutoffs=CUTOFFS[:1], outcome_cols=legacy.outcome_columns(cols))


def test_no_v0_model_uses_an_outcome_column(parts, store, v0_snapshot_id):
    frame, cols = parts
    out = legacy.outcome_columns(cols)
    feats = store.read_csv(v0_snapshot_id, "features.csv", nrows=2).columns
    for name, spec in v0.all_specs(feats).items():
        assert_no_outcome_features(spec.features, out)
