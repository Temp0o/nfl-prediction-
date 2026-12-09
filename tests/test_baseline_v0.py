"""The permanent baseline: frozen code, frozen numbers, and proof the new engine reproduces them.

Tests marked `baseline` need the v0 snapshot in the local store (see README to restore it from git)."""
import hashlib
from pathlib import Path

import pytest

from nflpred.config import REPO_ROOT
from nflpred.data import legacy
from nflpred.evaluation import baseline_suite as bs
from nflpred.models import baseline_v0 as v0
from nflpred.models.base import MarketLeakError, assert_independent


def test_legacy_source_files_are_byte_identical_to_the_frozen_baseline():
    """Requirement: don't alter existing functionality until its replacement is verified. If you change
    src/ on purpose, update tests/golden/legacy_src.sha256 in the same commit."""
    for line in (REPO_ROOT / "tests" / "golden" / "legacy_src.sha256").read_text().split("\n"):
        if not line.strip():
            continue
        sha, rel = line.split()
        assert hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() == sha, f"{rel} was modified"


def test_golden_file_is_complete(golden):
    assert len(golden["models"]) == 28                     # 7 feature sets x 2 estimators x 2 windows
    assert golden["meta"]["source_commit"] == "463ef60"
    assert set(golden["rule_baselines"]) == {"legacy_dev", "legacy_holdout"}


def test_v0_specs_independence_flags():
    cols = ["d_a_ew4", "d_b_ew12", "elo_diff", "d_inj_out"]
    specs = v0.all_specs(cols)
    assert len(specs) == 14
    assert_independent(specs[v0.INDEPENDENT])
    assert_independent(specs["v0_elo_logreg"])
    for name in (v0.MARKET_ONLY, v0.MARKET_AWARE, "v0_all_logreg"):
        assert specs[name].uses_market
        with pytest.raises(MarketLeakError):
            assert_independent(specs[name])
    assert specs["v0_elo+form_logreg"].features[-2:] == ("d_a_ew4", "d_b_ew12")


@pytest.mark.baseline
def test_new_engine_reproduces_original_logreg_results(cfg, store, golden, v0_snapshot_id):
    keys = [f"v0_{fs}_logreg" for fs in ("elo", "elo+qb", "elo+form", "elo+form+inj", "market", "elo+qb+market", "all")]
    report = bs.verify_against_golden(cfg, store, golden, v0_snapshot_id, keys=keys)
    assert len(report) == 14
    for r in report:
        assert r["n_match"] and r["game_ids_match"], r
        assert r["metrics_match"], f"{r['model']}@{r['window']} drifted by {r['max_abs_diff']:.2e}"


@pytest.mark.baseline
@pytest.mark.slow
def test_new_engine_reproduces_all_28_original_configurations(cfg, store, golden, v0_snapshot_id):
    report = bs.verify_against_golden(cfg, store, golden, v0_snapshot_id)
    assert len(report) == 28
    assert all(r["n_match"] and r["game_ids_match"] and r["metrics_match"] for r in report)


@pytest.mark.baseline
def test_headline_numbers_still_match_what_was_reported(cfg, store, golden, v0_snapshot_id):
    """The figures quoted to the user earlier: 64.8% / 0.628 (independent), 67.1% / 0.609 (with spread)."""
    m = golden["models"]
    assert round(m["legacy_holdout|elo+qb|logreg"]["acc"], 4) == 0.6479
    assert round(m["legacy_holdout|elo+qb|logreg"]["logloss"], 4) == 0.6283
    assert round(m["legacy_holdout|elo+qb+market|logreg"]["acc"], 4) == 0.6713
    assert round(m["legacy_holdout|market|logreg"]["logloss"], 4) == 0.6080


@pytest.mark.baseline
def test_rule_baselines_match_original(cfg, store, golden, v0_snapshot_id):
    from nflpred.evaluation.splits import Splits
    df = bs.load_frame(store, v0_snapshot_id)
    sp = Splits(cfg.splits)
    for window in ("legacy_dev", "legacy_holdout"):
        seasons = cfg.legacy.seasons("dev" if window == "legacy_dev" else "holdout")
        got = bs.rule_baselines(df, sp.authorize(seasons, "legacy_reproduction", "t"), cfg)
        want = golden["rule_baselines"][window]
        for old, new in (("always home", "always_home"), ("elo only", "elo_sign"), ("vegas spread", "vegas_pick")):
            assert got[new]["accuracy"]["value"] == pytest.approx(want[old], abs=1e-12)


@pytest.mark.baseline
def test_differential_against_the_live_original_code(cfg, store, v0_snapshot_id):
    """Run the ORIGINAL src/backtest.py and the new engine on the same data: predictions must be identical."""
    disk = cfg.paths.data / "processed" / "features.csv"
    if not disk.exists() or store.load(v0_snapshot_id).files["features.csv"]["sha256"] != __import__(
            "nflpred.provenance", fromlist=["x"]).sha256_file(disk):
        pytest.skip("on-disk data/processed/features.csv differs from (or is missing for) the frozen snapshot")
    import numpy as np
    from nflpred.evaluation.splits import Splits
    from nflpred.evaluation.walkforward import walk_forward
    old = legacy.legacy_module("backtest", REPO_ROOT)
    df = bs.load_frame(store, v0_snapshot_id)
    specs = bs.specs_for(df)
    assert old.FEATURE_SETS == {k: list(specs[f"v0_{k}_logreg"].features) for k in old.FEATURE_SETS}
    sc = Splits(cfg.splits).authorize(range(2012, 2016), "legacy_reproduction", "differential test")
    for fs in ("elo+qb", "market"):
        want = old.walk_forward(df, old.FEATURE_SETS[fs], old.lr, list(sc.seasons))
        got = walk_forward(df, specs[f"v0_{fs}_logreg"], sc)
        assert (got.game_id.to_numpy() == want.game_id.to_numpy()).all()
        assert np.array_equal(got.p.to_numpy(), want.p.to_numpy())
