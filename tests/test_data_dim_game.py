"""dim_game: game end, result availability, kickoff, cutoffs. Expected values are computed by hand from the config in
config/data.toml (buffer 36 h, fallback 6 h, estimated-kickoff fallback 14 h, plausible duration 1.5-8 h)."""
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.settings import load_data_cfg
from data_helpers import build, pbp_row, raw_game
from nflpred.data.tables import games

H = pd.Timedelta(hours=1)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def dcfg(cfg):
    return load_data_cfg(cfg)


KICK = pd.Timestamp("2023-09-08T00:20:00Z")   # 2023-09-07 20:20 America/New_York


def test_kickoff_and_cutoffs(cfg, dcfg):
    g = build(cfg, dcfg, [raw_game("2023_01_DET_KC")], [pbp_row("2023_01_DET_KC", KICK + 3.3 * H)]).iloc[0]
    assert g.kickoff_utc == KICK and not g.kickoff_estimated
    assert g.cutoff_final_utc == KICK - pd.Timedelta(minutes=90)
    assert g.cutoff_early_utc == pd.Timestamp("2023-09-05T13:00:00Z")   # Tuesday 09:00 EDT
    assert g.cutoff_early_utc < g.cutoff_final_utc < g.kickoff_utc


def test_result_available_is_game_end_plus_buffer_when_the_last_play_is_plausible(cfg, dcfg):
    last = KICK + 3.25 * H
    g = build(cfg, dcfg, [raw_game("2023_01_DET_KC")], [pbp_row("2023_01_DET_KC", last)]).iloc[0]
    assert g.game_end_utc == last and g.game_end_basis == "pbp_last_play"
    assert g.result_available_at == last + 36 * H
    assert g.result_available_basis == "rule_game_end_plus_buffer"


@pytest.mark.parametrize("last", [KICK + 12 * H,                  # next-day timestamp: duration above the plausible maximum
                                  KICK + 1.0 * H,                 # shorter than any real game
                                  KICK - 2 * H,                   # before kickoff
                                  None])                          # play-by-play without usable timestamps
def test_implausible_or_missing_last_play_falls_back_to_kickoff_plus_six_hours(cfg, dcfg, last):
    g = build(cfg, dcfg, [raw_game("2023_01_DET_KC")], [pbp_row("2023_01_DET_KC", last)]).iloc[0]
    assert g.game_end_utc == KICK + 6 * H and g.game_end_basis == "fallback_kickoff_plus_duration"
    assert g.result_available_at == KICK + 42 * H and g.result_available_basis == "rule_kickoff_plus_fallback"


def test_game_without_play_by_play_uses_the_same_fallback(cfg, dcfg):
    g = build(cfg, dcfg, [raw_game("2023_01_DET_KC")], []).iloc[0]
    assert not g.has_pbp
    assert g.result_available_at == KICK + 42 * H and g.result_available_basis == "rule_kickoff_plus_fallback"


def test_estimated_kickoff_uses_the_longer_fallback_and_is_flagged(cfg, dcfg):
    g = build(cfg, dcfg, [raw_game("1999_01_DET_KC", gameday="1999-09-12", gametime=None)], []).iloc[0]
    assert g.kickoff_estimated
    assert g.game_end_basis == "fallback_estimated_kickoff"
    assert g.game_end_utc == g.kickoff_utc + 14 * H
    assert g.result_available_at == g.kickoff_utc + 50 * H


def test_unplayed_game_has_no_end_and_no_availability(cfg, dcfg):
    g = build(cfg, dcfg, [raw_game("2026_18_DET_KC", gameday="2027-01-03", home_score=None, away_score=None)], []).iloc[0]
    assert not g.is_played
    assert pd.isna(g.game_end_utc) and pd.isna(g.result_available_at)
    assert g.game_end_basis == "not_played" and g.result_available_basis == "not_played"
    assert pd.isna(g.home_score) and pd.isna(g.away_score) and pd.isna(g.overtime)   # null, never 0-0


def test_observed_ingest_replaces_the_rule_and_is_never_earlier_than_game_end(cfg, dcfg):
    last = KICK + 3.25 * H
    ids = ["2023_01_DET_KC", "2023_02_DET_KC", "2023_03_DET_KC"]
    raws = [raw_game(i, gameday=d) for i, d in zip(ids, ["2023-09-07", "2023-09-14", "2023-09-21"])]
    kicks = [KICK + pd.Timedelta(days=7 * k) for k in range(3)]
    pbp_rows = [pbp_row(i, k + 3.25 * H) for i, k in zip(ids, kicks)]
    seen = [{"game_id": ids[0], "first_seen_at": kicks[0] + 20 * H},       # seen long before the rule would allow
            {"game_id": ids[1], "first_seen_at": kicks[1] + 1 * H}]         # "seen" before the game ended: clock skew or backfill
    g = build(cfg, dcfg, raws, pbp_rows, first_seen=seen)
    assert g.loc[ids[0], "result_available_basis"] == "observed_ingest"
    assert g.loc[ids[0], "result_available_at"] == kicks[0] + 20 * H          # real ingestion beats the 36 h assumption
    assert g.loc[ids[1], "result_available_at"] == g.loc[ids[1], "game_end_utc"]   # clamped to the game end
    assert g.loc[ids[2], "result_available_basis"] == "rule_game_end_plus_buffer"  # not in the ledger: rule applies
    assert last > KICK


def test_availability_invariants_hold_for_every_basis(cfg, dcfg):
    ids = [f"2023_{w:02d}_DET_KC" for w in range(1, 6)]
    days = ["2023-09-07", "2023-09-14", "2023-09-21", "2023-09-28", "2023-10-05"]
    raws = [raw_game(i, gameday=d) for i, d in zip(ids, days)]
    kicks = [KICK + pd.Timedelta(days=7 * k) for k in range(5)]
    pbp_rows = [pbp_row(ids[0], kicks[0] + 3 * H), pbp_row(ids[1], kicks[1] + 30 * H), pbp_row(ids[2], None)]
    g = build(cfg, dcfg, raws, pbp_rows, first_seen=[{"game_id": ids[0], "first_seen_at": kicks[0] + 5 * H}])
    played = g[g.is_played]
    assert (played.result_available_at > played.kickoff_utc).all()
    assert (played.result_available_at >= played.game_end_utc).all()
    assert played.result_available_at.notna().all() and played.game_end_utc.notna().all()


def test_unknown_team_code_fails_loudly(cfg, dcfg):
    with pytest.raises(Exception, match="XXX"):
        build(cfg, dcfg, [raw_game("2023_01_XXX_KC", away="XXX")], [])


def test_historical_team_codes_are_canonicalised_inside_their_era(cfg, dcfg):
    g = build(cfg, dcfg, [raw_game("2019_01_DEN_OAK", gameday="2019-09-09", gametime="22:00", home="OAK", away="DEN")], []).iloc[0]
    assert g.home_team == "LV" and g.away_team == "DEN"
