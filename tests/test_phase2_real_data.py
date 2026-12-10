"""Phase 2 step 2 on the real Phase 1 tables: Elo parity with frozen v0, and leakage invariance at real cutoffs."""
import numpy as np
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.pregame import PregameData
from nflpred.data.settings import load_data_cfg
from nflpred.data.snapshot import SnapshotStore
from nflpred.evaluation.baseline_suite import load_frame
from nflpred.features import elo, labels, pit, pit_check
from nflpred.features.config import load_phase2_config

REAL = load_data_cfg(load_config())
needs_data = pytest.mark.skipif(not (REAL.core_dir / "dim_game.csv.gz").exists(), reason="Phase 1 data not built")
pytestmark = [needs_data, pytest.mark.data]


@pytest.fixture(scope="module")
def p2():
    return load_phase2_config()


@pytest.fixture(scope="module")
def dim_game(cfg):
    return PregameData(cfg, REAL).table("dim_game")


@pytest.fixture(scope="module")
def v0_frame(cfg, golden, v0_snapshot_id):
    return load_frame(SnapshotStore(cfg.paths.store, cfg.paths.manifests), v0_snapshot_id)


def test_elo_chain_reproduces_v0_pre_game_elo(dim_game, v0_frame):
    ch = elo.elo_chain(dim_game[dim_game["is_played"]])
    m = v0_frame.merge(ch, left_on="game_id", right_index=True, validate="1:1")
    assert len(m) == len(v0_frame) == 7469
    # 1e-9 tolerance: the v0 frame is read from CSV, whose float parsing is accurate to ~1 ulp (2e-13 at 1500)
    assert np.abs(m["pre_home"] - m["elo_home"]).max() < 1e-9 and np.abs(m["pre_away"] - m["elo_away"]).max() < 1e-9


def test_final_cutoff_features_equal_v0_for_every_game(dim_game, v0_frame, cfg, p2):
    ff = pit.build_frame(pit.make_context(dim_game, "final", p2, cfg.asof), ["elo", "context"])
    m = ff.df.merge(v0_frame, on="game_id", suffixes=("", "_v0"), validate="1:1")
    assert len(m) == 7469
    for c in ("elo_home", "elo_away", "elo_diff"):
        assert np.abs(m[c] - m[c + "_v0"]).max() < 1e-9, c
    for c in ("rest_diff", "neutral_site", "is_playoff", "div_game"):
        assert (m[c] == m[c + "_v0"]).all(), c
    assert (ff.df["elo_home_stale"].fillna(0) == 0).all() and (ff.df["elo_away_stale"].fillna(0) == 0).all()


def test_early_cutoff_differs_from_v0_only_where_the_previous_result_is_stale(dim_game, v0_frame, cfg, p2):
    ff = pit.build_frame(pit.make_context(dim_game, "early", p2, cfg.asof), ["elo"])
    m = ff.df.merge(v0_frame, on="game_id", suffixes=("", "_v0"), validate="1:1")
    home_differs = np.abs(m["elo_home"] - m["elo_home_v0"]) > 1e-9
    away_differs = np.abs(m["elo_away"] - m["elo_away_v0"]) > 1e-9
    assert not (home_differs & (m["elo_home_stale"] == 0)).any()     # a difference is always explained by a stale result
    assert not (away_differs & (m["elo_away_stale"] == 0)).any()
    assert home_differs.any() and (m["elo_home_stale"] > 0).mean() > 0.10


def test_labels_match_v0(dim_game, v0_frame, cfg, p2):
    ff = pit.build_frame(pit.make_context(dim_game, "final", p2, cfg.asof), ["context"])
    lab = labels.attach_labels(ff.df, dim_game)
    m = lab.merge(v0_frame[["game_id", "home_win", "tie", "home_score", "away_score"]], on="game_id", suffixes=("", "_v0"), validate="1:1")
    assert len(m) == 7469
    for c in ("home_win", "tie", "home_score", "away_score"):
        assert (m[c] == m[c + "_v0"]).all(), c


@pytest.mark.parametrize("cutoff", ["early", "final"])
@pytest.mark.parametrize("T,min_rows", [("2012-10-14 15:00", 3000), ("2018-11-04 15:00", 5000), ("2021-12-12 15:00", 5900)])
def test_real_data_invariance_replay_and_sensitivity(dim_game, cfg, p2, cutoff, T, min_rows):
    T = pd.Timestamp(T, tz="UTC")
    groups = ["elo", "context"]
    assert pit_check.assert_pit_invariance(dim_game, groups, cutoff, p2, cfg.asof, T) > min_rows
    assert pit_check.assert_replay_invariance(dim_game, groups, cutoff, p2, cfg.asof, T) > min_rows
    assert "elo_diff" in pit_check.assert_harness_is_sensitive(dim_game, groups, cutoff, p2, cfg.asof, T)


# ------------------------------------------------------------------ ratings (step 4) on the real tables
@pytest.fixture(scope="module")
def team_game(cfg):
    return PregameData(cfg, REAL).table("team_game")


@pytest.mark.parametrize("cutoff", ["early", "final"])
@pytest.mark.parametrize("T,min_rows", [("2012-10-14 15:00", 3000), ("2018-11-04 15:00", 5000), ("2021-12-12 15:00", 5900)])
def test_real_rating_groups_invariance_replay_and_sensitivity(dim_game, team_game, cfg, p2, cutoff, T, min_rows):
    """Scramble both the scores and the play-by-play statistics that are NOT yet available at T: no rating of a game whose
    cutoff is <= T may move. Deleting every game from T on must not move earlier ratings either. And scrambling what WAS
    available must move them (otherwise the test proves nothing)."""
    T = pd.Timestamp(T, tz="UTC")
    groups = ["score_ridge", "epa_ratings"]
    assert pit_check.assert_pit_invariance(dim_game, groups, cutoff, p2, cfg.asof, T, team_game=team_game) > min_rows
    assert pit_check.assert_replay_invariance(dim_game, groups, cutoff, p2, cfg.asof, T, team_game=team_game) > min_rows
    moved = pit_check.assert_harness_is_sensitive(dim_game, groups, cutoff, p2, cfg.asof, T, team_game=team_game)
    assert any(c.startswith("score_margin") for c in moved) and any(c.startswith("pass_epa") for c in moved)


def test_rating_groups_are_registered_with_the_lookahead_tag():
    from nflpred.features import registry
    g = registry.all_groups()
    assert "instrument_lookahead_possible" in g["epa_ratings"].tags and g["epa_ratings"].tier == "stats"
    assert g["score_ridge"].tags == () and g["score_ridge"].tier == "score"


def test_rating_features_are_nan_before_history_and_finite_after_warmup(dim_game, team_game, cfg, p2):
    ff = pit.build_frame(pit.make_context(dim_game, "final", p2, cfg.asof, team_game=team_game), ["score_ridge", "epa_ratings"])
    d = ff.df.sort_values("kickoff_utc")
    assert d.iloc[0][["score_margin_edge", "pass_epa_edge", "rush_epa_edge"]].isna().all()       # nothing known yet: NaN, not 0
    later = d[d["season"] >= 2005]
    assert later[["score_margin_edge", "pass_epa_edge", "rush_epa_edge"]].notna().all().all()
    assert (later["score_margin_n_home"] > 0).all()
    assert ff.df["score_margin_edge"].abs().max() < 40 and ff.df["pass_epa_edge"].abs().max() < 1.5     # plausible magnitudes


@pytest.mark.parametrize("cutoff", ["early", "final"])
def test_real_derived_groups_invariance_replay_and_sensitivity(dim_game, team_game, cfg, p2, cutoff):
    """F3-F8 on the real tables: scrambling statistics/scores unavailable at T moves nothing; deleting later games moves nothing."""
    T = pd.Timestamp("2018-11-04 15:00", tz="UTC")
    groups = ["early_down", "explosive_rates", "sack_rates", "turnover_penalty_rates", "cpoe_air_yards", "context_additions"]
    assert pit_check.assert_pit_invariance(dim_game, groups, cutoff, p2, cfg.asof, T, team_game=team_game) > 5000
    assert pit_check.assert_replay_invariance(dim_game, groups, cutoff, p2, cfg.asof, T, team_game=team_game) > 5000
    moved = pit_check.assert_harness_is_sensitive(dim_game, groups, cutoff, p2, cfg.asof, T, team_game=team_game)
    assert any(c.startswith("sack_rate") for c in moved) and any(c.startswith("cpoe") for c in moved)


@pytest.fixture(scope="module")
def qb_inputs(cfg):
    from nflpred.evaluation import qb_study
    return qb_study.load_qb_inputs(cfg)


@pytest.mark.parametrize("cutoff", ["early", "final"])
@pytest.mark.parametrize("T", ["2012-10-14 15:00", "2018-11-04 15:00"])
def test_real_qb_groups_invariance_replay_and_sensitivity(dim_game, cfg, p2, qb_inputs, cutoff, T):
    """F9/F10 on the real tables: scramble who played and the injury reports that are NOT yet known at T; no feature of a game whose
    cutoff is <= T may move. Deleting every game from T on must not move earlier features. Scrambling known data must move them."""
    qg, inj = qb_inputs
    T = pd.Timestamp(T, tz="UTC")
    groups = ["elo", "qb_expected_value", "qb_uncertainty"]
    kw = dict(qb_game=qg, injuries=inj[cutoff])
    assert pit_check.assert_pit_invariance(dim_game, groups, cutoff, p2, cfg.asof, T, **kw) > 3000
    assert pit_check.assert_replay_invariance(dim_game, groups, cutoff, p2, cfg.asof, T, **kw) > 3000
    moved = pit_check.assert_harness_is_sensitive(dim_game, groups, cutoff, p2, cfg.asof, T, **kw)
    assert any(c.startswith("qb_exp_value") for c in moved) and any(c.startswith("qb_sd") or c.startswith("qb_p_prior") for c in moved)


def test_real_qb_features_are_nan_only_where_nothing_is_known_and_plausible(dim_game, cfg, p2, qb_inputs):
    qg, inj = qb_inputs
    ff = pit.build_frame(pit.make_context(dim_game, "final", p2, cfg.asof, qb_game=qg, injuries=inj["final"]), ["qb_expected_value", "qb_uncertainty"])
    d = ff.df[ff.df["season"].between(2009, 2021)]
    cols = ["qb_exp_value_diff", "qb_p_prior_home", "qb_p_prior_away", "qb_sd_home", "qb_sd_away", "qb_unc_x_elo"]
    assert d[cols].isna().mean().max() < 0.01                                  # only each team's very first game of the data has no known starter
    assert d["qb_p_prior_home"].between(0, 1).all() and d["qb_exp_value_diff"].abs().max() < 4.0
    assert (d["qb_sd_home"] >= 0).all()


def test_real_features_with_shuffled_outcomes_keep_nothing(dim_game, team_game, cfg, p2, v0_frame):
    """Placebo on the real feature frame (F1-F8): outcomes are shuffled within season, so any group passing would be a false
    positive. Exercises the whole screening path at scale (missing values, early cutoff) without exposing real outcomes."""
    from nflpred.evaluation import phase2_suite as S
    fam = tuple(f for f in p2.screening_family if int(f.split("_")[0][1:]) <= 8)
    fn = S.make_frame_fn(cfg, p2, dim_game, team_game, fam)
    res = S.run_screening(cfg, p2, fn, family=fam, v0_frame=v0_frame, log=False, secondary=True, placebo_seed=7)
    assert res["placebo"] and res["kept"] == [] and res["passed_screening"] == []
    t = res["tune"].table
    assert len(t) == 8 and t["diff"].abs().max() < 0.05 and res["tune"].n_games > 1700
    assert res["missingness_tune"].loc["F1_score_ridge", "share_any_missing"] == 0.0               # no imputation needed for F1 in the tune window
    assert res["early_vs_final_tune"].shape[0] == 9
    ref = res["reference_tune"]
    assert len(ref) == 5 and (ref["n"] == res["tune"].n_games).all()                                  # v0, v0-honest, base rate, B0 all on B0's games
    assert (ref["logloss"] - 0.693).abs().max() < 0.03                                                 # shuffled outcomes: everything near chance
