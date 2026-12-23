"""Availability tiers and the prior-result gap report (Phase 2, step 1).

Synthetic world: KC play DET on Mon 2023-09-25 20:15 ET (ends ~23:33 ET) and again on Sun 2023-10-01 13:00 ET.
The second game's early cutoff is Tue 2023-09-26 09:00 ET, 9.5 h after the Monday-night game ends.
"""
import dataclasses

import pandas as pd
import pytest

from data_helpers import build, pbp_row, raw_game
from nflpred.config import load_config
from nflpred.data.pregame import PregameData
from nflpred.data.settings import load_data_cfg
from nflpred.features import availability as av
from nflpred.features.config import load_phase2_config

H = pd.Timedelta(hours=1)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def p2():
    return load_phase2_config()


@pytest.fixture
def dcfg(cfg, tmp_path):
    return dataclasses.replace(load_data_cfg(cfg), root=tmp_path / "v1")


def world(cfg, dcfg, games, ends=None):
    """games: [(game_id, gameday, gametime, week)]; `ends`: game_id -> last-play UTC (default kickoff + 3.3 h; None = no PBP)."""
    raws = [raw_game(g, gameday=d, gametime=t, week=w) for g, d, t, w in games]
    pbps = []
    for (g, d, t, _), r in zip(games, raws):
        end = (ends or {}).get(g, pd.Timestamp(f"{d} {t}", tz="America/New_York") + 3.3 * H)
        pbps.append(pbp_row(g, end) if end is not None else pbp_row(g, None))
    return build(cfg, dcfg, raws, pbps).reset_index()


MNF_THEN_SUN = [("2023_03_DET_KC", "2023-09-25", "20:15", 3), ("2023_04_DET_KC", "2023-10-01", "13:00", 4)]


def gaps(dg, rule, cutoff, cfg, p2):
    a = av.game_availability(dg, rule, p2)
    t = av.prior_gap_table(dg, a, cutoff, cfg.asof, p2)
    return t[t["game_id"] == "2023_04_DET_KC"]


def test_monday_night_result_is_a_rule_induced_gap_at_the_early_cutoff_only(cfg, dcfg, p2):
    dg = world(cfg, dcfg, MNF_THEN_SUN)
    e = gaps(dg, av.PHASE1_RULE, "early", cfg, p2)
    assert len(e) == 2 and e["stats_gap"].all() and e["score_gap"].all()
    assert not e["forced"].any()                       # the game had finished: the buffer, not the schedule, is the cause
    assert not gaps(dg, av.PHASE1_RULE, "final", cfg, p2)["stats_gap"].any()


@pytest.mark.parametrize("delay,expected_gap", [(0, False), (6, False), (12, True)])
def test_score_sensitivity_moves_only_the_score_tier(cfg, dcfg, p2, delay, expected_gap):
    dg = world(cfg, dcfg, MNF_THEN_SUN)
    t = gaps(dg, av.ScoreRule(delay), "early", cfg, p2)
    assert bool(t["score_gap"].all()) is expected_gap     # 23:33 ET + 12 h = Tue 11:33 > Tue 09:00; +6 h = 05:33 <= 09:00
    assert t["stats_gap"].all()                           # play-by-play statistics keep the 36 h rule, always


def test_score_availability_never_exceeds_stats_availability_and_is_labelled(cfg, dcfg, p2):
    dg = world(cfg, dcfg, MNF_THEN_SUN)
    a = av.game_availability(dg, av.ScoreRule(6), p2)
    assert (a["score_available_at"] <= a["stats_available_at"]).all()
    assert set(a["score_basis"]) == {"game_end_plus_6h"}
    d = av.game_availability(dg, av.PHASE1_RULE, p2)
    assert (d["score_available_at"] == d["stats_available_at"]).all() and set(d["score_basis"]) == {"phase1_rule"}


def test_estimated_game_ends_keep_the_conservative_rule(cfg, dcfg, p2):
    """No PBP end -> the end is a labelled fallback; the fast path must not trust it."""
    dg = world(cfg, dcfg, MNF_THEN_SUN, ends={"2023_03_DET_KC": None})
    assert dg.loc[dg["game_id"] == "2023_03_DET_KC", "game_end_basis"].iloc[0] != "pbp_last_play"
    a = av.game_availability(dg, av.ScoreRule(0), p2).set_index("game_id")
    assert a.loc["2023_03_DET_KC", "score_basis"] == "phase1_rule"
    assert a.loc["2023_03_DET_KC", "score_available_at"] == a.loc["2023_03_DET_KC", "stats_available_at"]
    assert a.loc["2023_04_DET_KC", "score_basis"] == "game_end_plus_0h"


def test_a_delay_longer_than_the_phase1_buffer_is_refused(cfg, dcfg, p2):
    dg = world(cfg, dcfg, MNF_THEN_SUN)
    with pytest.raises(ValueError, match="later than its statistics"):
        av.game_availability(dg, av.ScoreRule(48), p2)


def test_schedule_forced_gap_is_distinguished_from_rule_induced(cfg, dcfg, p2):
    """Tuesday-night game, then a Sunday game whose early cutoff is that same Tuesday 09:00: the game is not even over."""
    dg = world(cfg, dcfg, [("2023_03_DET_KC", "2023-09-26", "20:00", 3), ("2023_04_DET_KC", "2023-10-01", "13:00", 4)])
    t = gaps(dg, av.PHASE1_RULE, "early", cfg, p2)
    assert t["forced"].all() and t["stats_gap"].all()
    assert gaps(dg, av.ScoreRule(0), "early", cfg, p2)["score_gap"].all()   # even instant scores cannot help


def test_slots(cfg):
    ko = pd.Series(pd.to_datetime(["2023-09-07 20:20", "2023-09-17 13:00", "2023-09-17 16:25", "2023-09-17 20:20",
                                   "2023-09-18 20:15", "2023-10-08 09:30", "2023-12-16 16:30"]).tz_localize(cfg.asof.timezone).tz_convert("UTC"))
    assert list(av.kickoff_slot(ko, cfg.asof.timezone)) == ["Thu", "Sun early", "Sun late", "Sun night", "Mon", "Sun early", "Sat"]


def test_phase2_config_windows_are_contiguous_and_label_contaminated(p2):
    assert [p2.window_of(s) for s in (2008, 2009, 2015, 2016, 2021, 2022, 2023, 2024, 2025, 2026)] == [
        "warmup", "tune", "tune", "confirm", "confirm", "validation", "validation", "contaminated", "contaminated", "live"]
    assert len(p2.screening_family) == 10 and p2.max_validation_candidates == 3


REAL = load_data_cfg(load_config())
needs_data = pytest.mark.skipif(not (REAL.core_dir / "dim_game.csv.gz").exists(), reason="Phase 1 data not built")


@needs_data
@pytest.mark.data
def test_real_data_reproduces_the_plan_measurements(cfg, p2):
    dg = PregameData(cfg, REAL).table("dim_game").copy()
    # measured when the data ran through 2026 week 13: later games count as unplayed, so a routine refresh cannot move the numbers
    dg.loc[(dg["season"] > 2026) | ((dg["season"] == 2026) & (dg["week"] > 13)), "is_played"] = False
    rep = av.gap_report(dg, cfg.asof, p2)
    assert (rep["early_all"]["gap"], rep["early_all"]["n"]) == (2757, 14906)
    assert rep["final_all"]["gap"] == 0
    assert (rep["forced"], rep["rule_induced"]) == (11, 2746)
    assert (rep["early_scored"]["gap"], rep["early_scored"]["n"]) == (1169, 9646)
    slot = rep["by_prev_slot_scored"]
    assert slot.loc["Sun night", "gap"] == 567 and slot.loc["Mon", "gap"] == 580
    assert slot.loc[["Thu", "Fri", "Sat", "Sun early"], "gap"].sum() == 0
