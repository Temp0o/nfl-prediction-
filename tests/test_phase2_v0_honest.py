"""Step 5c: v0-honest feeds the frozen v0 quarterback functions carry-forward starters; v0 itself stays untouched."""
import hashlib
import warnings

import numpy as np
import pandas as pd
import pytest

from nflpred.config import REPO_ROOT, load_config
from nflpred.data.snapshot import SnapshotStore
from nflpred.evaluation.baseline_suite import load_frame, load_golden
from nflpred.models import baseline_v0 as v0
from nflpred.models import v0_honest as H


def _frame():
    rows = []
    g = 0
    for week, (h, a, hq, aq) in enumerate([("A", "B", "a1", "b1"), ("B", "C", "b1", "c1"), ("A", "C", "a1", "c2"), ("C", "B", "c2", "b2"),
                                           ("B", "A", "b2", "a1")], start=1):
        g += 1
        rows.append({"game_id": f"g{g}", "gameday": pd.Timestamp("2020-09-01") + pd.Timedelta(days=7 * week), "home_team": h, "away_team": a,
                     "home_qb_name": hq, "away_qb_name": aq, "elo_home": 1500.0, "elo_away": 1500.0, "elo_diff": 55.0,
                     "neutral_site": 0, "home_score": 24.0 + week, "away_score": 17.0})
    return pd.DataFrame(rows)


def test_expected_starter_is_the_previous_games_actual_starter():
    e = H.expected_starters(_frame())
    # A: g1 (a1), g3 (a1), g5 (a1); B: g1 (b1), g2 (b1), g4 (b2), g5 (b2); C: g2 (c1), g3 (c2), g4 (c2)
    assert e.loc["g1"].isna().all()                                  # first game of every team: unknown, not filled
    assert e.loc["g2", "home_expected_qb"] == "b1" and pd.isna(e.loc["g2", "away_expected_qb"])
    assert e.loc["g3", "home_expected_qb"] == "a1" and e.loc["g3", "away_expected_qb"] == "c1"
    assert e.loc["g4", "home_expected_qb"] == "c2" and e.loc["g4", "away_expected_qb"] == "b1"      # C's starter c2, B's previous was b1
    assert e.loc["g5", "home_expected_qb"] == "b2" and e.loc["g5", "away_expected_qb"] == "a1"


def test_expected_starter_never_reads_the_games_own_starter():
    f = _frame()
    f2 = f.copy()
    f2.loc[f2["game_id"] == "g4", ["home_qb_name", "away_qb_name"]] = ["zzz", "yyy"]      # change only game 4's ACTUAL starters
    a, b = H.expected_starters(f), H.expected_starters(f2)
    assert a.loc["g4"].equals(b.loc["g4"])                                                  # g4's expectation is unchanged
    assert not a.loc["g5"].equals(b.loc["g5"])                                              # but it becomes g5's expectation, which is correct


def _lagged_actual_flags(frame, flags):
    """v0's flag of each team's previous game (0 for a team's first game), as a (home, away) pair aligned to `frame`."""
    long = pd.concat([pd.DataFrame({"game_id": frame["game_id"], "gameday": frame["gameday"], "team": frame["home_team"], "flag": flags["home"], "side": "home"}),
                      pd.DataFrame({"game_id": frame["game_id"], "gameday": frame["gameday"], "team": frame["away_team"], "flag": flags["away"], "side": "away"})])
    long = long.sort_values(["team", "gameday", "game_id"], kind="stable")
    long["lag"] = long.groupby("team", sort=False)["flag"].shift(1).fillna(0).astype(int)
    return [long[long["side"] == s].set_index("game_id")["lag"].reindex(frame["game_id"]).to_numpy() for s in ("home", "away")]


def test_honest_change_flag_is_the_actual_flag_of_the_previous_game_and_other_columns_are_untouched():
    f = _frame()
    h = H.honest_frame(f)
    actual = H.replicate_v0(f)                         # v0's own flags from the actual starters
    lag_h, lag_a = _lagged_actual_flags(f, {"home": actual["home_qb_changed"].to_numpy(), "away": actual["away_qb_changed"].to_numpy()})
    assert (h["home_qb_changed"].to_numpy() == lag_h).all() and (h["away_qb_changed"].to_numpy() == lag_a).all()
    assert h["home_qb_changed"].sum() + h["away_qb_changed"].sum() > 0          # the toy league does contain a starter change
    for c in ("elo_diff", "home_score", "away_score", "neutral_site", "game_id"):
        assert h[c].equals(f.sort_values(["gameday", "game_id"]).reset_index(drop=True)[c])


def test_loading_the_legacy_module_leaves_warning_filters_alone():
    n = len(warnings.filters)
    H.legacy_features.cache_clear()
    H.legacy_features()
    assert len(warnings.filters) == n


def test_honest_specs_use_v0s_own_feature_sets_and_estimator():
    cols = ["elo_diff"] + [f"d_x_ew{i}" for i in range(3)]
    specs = H.honest_specs(cols)
    assert set(specs) == {"v0honest_elo_logreg", "v0honest_elo+qb_logreg"}
    assert specs["v0honest_elo+qb_logreg"].features == tuple(v0.feature_sets(cols)["elo+qb"])
    assert specs["v0honest_elo+qb_logreg"].factory is v0.ESTIMATORS["logreg"]
    assert not specs["v0honest_elo+qb_logreg"].uses_market


@pytest.fixture(scope="module")
def v0_frame(cfg, golden, v0_snapshot_id):
    return load_frame(SnapshotStore(cfg.paths.store, cfg.paths.manifests), v0_snapshot_id)


@pytest.mark.baseline
def test_frozen_v0_functions_with_actual_names_reproduce_the_v0_frame(v0_frame):
    """The harness check: the same unmodified functions, given actual starters, give v0's own quarterback columns."""
    r = H.replicate_v0(v0_frame.sort_values(["gameday", "game_id"]).reset_index(drop=True))
    f = v0_frame.sort_values(["gameday", "game_id"]).reset_index(drop=True)
    for c in ("qb_diff", "qb_exp_diff", "elo_qb_diff"):
        assert np.abs(r[c].to_numpy() - f[c].to_numpy()).max() < 1e-9, c           # CSV float round trip only
    for c in ("home_qb_changed", "away_qb_changed"):
        assert (r[c].to_numpy() == f[c].to_numpy()).all(), c


@pytest.mark.baseline
def test_honest_frame_flags_are_lagged_and_most_expected_starters_did_start(v0_frame):
    f = v0_frame.sort_values(["gameday", "game_id"]).reset_index(drop=True)
    h = H.honest_frame(v0_frame)
    assert len(h) == len(f) == 7469 and (h["game_id"].to_numpy() == f["game_id"].to_numpy()).all()
    lag_h, lag_a = _lagged_actual_flags(f, {"home": f["home_qb_changed"].to_numpy(), "away": f["away_qb_changed"].to_numpy()})
    assert (h["home_qb_changed"].to_numpy() == lag_h).all() and (h["away_qb_changed"].to_numpy() == lag_a).all()
    same_names = (f["home_qb_name"].to_numpy() == h["home_expected_qb"].to_numpy()) & (f["away_qb_name"].to_numpy() == h["away_expected_qb"].to_numpy())
    assert 0.6 < same_names.mean() < 0.95                       # both teams' expected starters started, in most games


def test_legacy_sources_are_unchanged():
    """v0 scripts must stay byte-identical to the Phase 0 commit (decision D4)."""
    import subprocess
    out = subprocess.run(["git", "diff", "--quiet", "4388a70", "--", "src", "nflpred/models/baseline_v0.py", "config/default.toml", "tests/golden"],
                         cwd=REPO_ROOT).returncode
    assert out == 0
