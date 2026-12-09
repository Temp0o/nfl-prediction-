"""Play-by-play aggregation on hand-built plays. Every expected number below is worked out by hand from the plays listed in
`det_plays()`; none is copied from the function's output."""
import numpy as np
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.settings import load_data_cfg
from nflpred.data.tables import pbp


@pytest.fixture(scope="module")
def dcfg():
    return load_data_cfg(load_config())


def frame(rows, season=2023, game_id="2023_01_DET_KC"):
    """Rows -> a play-by-play frame with every PBP column; columns a play does not set stay null (as in the source)."""
    df = pd.DataFrame(rows)
    for c in pbp.PBP_COLUMNS:
        if c not in df:
            df[c] = np.nan
    df["game_id"], df["season"], df["week"] = game_id, season, 1
    df["home_team"], df["away_team"], df["season_type"] = "KC", "DET", "REG"
    df["play_id"] = range(1, len(df) + 1)
    for c in pbp.STR_COLS:
        df[c] = df[c].astype("string")
    return df[pbp.PBP_COLUMNS]


def det_plays():
    D = {"posteam": "DET", "defteam": "KC", "wp": 0.5}
    return [
        # a: completion for 12, air yards 8, cpoe +5
        dict(D, play_type="pass", **{"pass": 1}, qb_dropback=1, pass_attempt=1, complete_pass=1, passing_yards=12, yards_gained=12,
             air_yards=8, cpoe=5.0, epa=0.5, success=1, down=1, passer_player_id="P1"),
        # b: interception thrown (incomplete in the yardage sense: no passing_yards), air yards 15, cpoe -30
        dict(D, play_type="pass", **{"pass": 1}, qb_dropback=1, pass_attempt=1, interception=1, air_yards=15, cpoe=-30.0,
             epa=-0.8, success=0, down=2, passer_player_id="P1"),
        # c: sack for -7; nflfastR flags pass_attempt = 1 on sacks, but a sack is not an attempt
        dict(D, play_type="pass", **{"pass": 1}, qb_dropback=1, pass_attempt=1, sack=1, yards_gained=-7, epa=-1.5, success=0,
             down=3, passer_player_id="P1"),
        # d: scramble for 6 (a dropback, also a rush attempt)
        dict(D, play_type="run", rush=1, qb_dropback=1, qb_scramble=1, rush_attempt=1, rushing_yards=6, yards_gained=6, epa=0.3,
             success=1, down=1, rusher_player_id="P1"),
        # e: designed run for 4
        dict(D, play_type="run", rush=1, rush_attempt=1, rushing_yards=4, yards_gained=4, epa=0.1, success=0, down=2,
             rusher_player_id="R1"),
        # f: explosive designed run for 12
        dict(D, play_type="run", rush=1, rush_attempt=1, rushing_yards=12, yards_gained=12, epa=0.9, success=1, down=1,
             rusher_player_id="R1"),
        # g: explosive completion for 25 and a touchdown, by the backup
        dict(D, play_type="pass", **{"pass": 1}, qb_dropback=1, pass_attempt=1, complete_pass=1, passing_yards=25, yards_gained=25,
             air_yards=20, cpoe=10.0, epa=1.2, success=1, down=1, pass_touchdown=1, passer_player_id="P2"),
        # h: designed run whose EPA is null in the source
        dict(D, play_type="run", rush=1, rush_attempt=1, rushing_yards=3, yards_gained=3, down=2, rusher_player_id="R1"),
        # i: kneel (-1), j: spike, k: two-point pass attempt. None of these is a scrimmage play.
        dict(D, play_type="qb_kneel", yards_gained=-1, qb_dropback=1, rush_attempt=1, epa=-0.1, down=1),
        dict(D, play_type="qb_spike", pass_attempt=1, qb_dropback=1, epa=-0.2, down=2),
        dict(D, play_type="pass", **{"pass": 1}, two_point_attempt=1, pass_attempt=1, qb_dropback=1, epa=0.4, passer_player_id="P1"),
        # KC: one run for 2, then a no_play whose penalty is on KC for 5 yards
        {"posteam": "KC", "defteam": "DET", "wp": 0.5, "play_type": "run", "rush": 1, "rush_attempt": 1, "rushing_yards": 2,
         "yards_gained": 2, "epa": 0.0, "success": 0, "down": 1, "rusher_player_id": "K1"},
        {"posteam": "DET", "defteam": "KC", "play_type": "no_play", "penalty": 1, "penalty_team": "KC", "penalty_yards": 5.0},
    ]


def strip(off):
    """Team rows indexed by team, with the `off_` prefix of the offence columns removed."""
    return off.rename(columns=lambda c: c[4:] if c.startswith("off_") else c).set_index("team")


@pytest.fixture(scope="module")
def agg(dcfg):
    off, qb, game = pbp.aggregate_season(frame(det_plays()), dcfg)
    return strip(off), qb.set_index("qb_id"), game.iloc[0]


def test_scrimmage_counts_and_sums(agg):
    off, _, _ = agg
    d = off.loc["DET"]
    assert d.dropback_n == 5            # a, b, c, d (scramble), g; h is a run, the two-point attempt, kneel and spike are excluded
    assert d.pass_attempts == 3         # a, b, g: the sack (pass_attempt = 1) is not an attempt
    assert d.completions == 2 and d.interceptions == 1 and d.sacks == 1 and d.pass_td == 1
    assert d.pass_yards == 12 + 25      # b has no passing_yards: skipped by the sum, not counted as 0 yards
    assert d.sack_yards_lost == 7
    assert d.scrambles == 1
    assert d.rush_attempts == 4         # d (scramble), e, f, h
    assert d.rush_yards == 6 + 4 + 12 + 3
    assert d.rush_n == 2                # e, f (designed rushes with EPA); h has no EPA, d is a dropback
    assert d.n_epa_missing == 1         # h
    assert d.explosive_pass == 1 and d.explosive_rush == 1   # g (25 >= 20) and f (12 >= 10)
    assert d.dropback_epa_sum == pytest.approx(0.5 - 0.8 - 1.5 + 0.3 + 1.2)
    assert d.rush_epa_sum == pytest.approx(0.1 + 0.9)
    assert d.dropback_success_sum == 3  # a, d, g
    assert d.dropback_early_n == 4      # a, d, g are down 1; b is down 2; c is down 3
    assert d.dropback_comp_n == 5       # wp 0.5 is inside [0.05, 0.95]


def test_kneels_spikes_and_two_point_plays_are_outside_the_scrimmage_definition(agg):
    d = agg[0].loc["DET"]
    assert d.kneels == 1 and d.kneel_yards == -1 and d.spikes == 1 and d.two_point_pass == 1
    assert d.two_point_rush == 0        # observed zero: the game has play-by-play and none occurred
    assert agg[2].n_scrimmage == 9      # a-h (8) plus KC's run


def test_penalties_belong_to_the_committing_team_and_zero_means_observed_zero(agg):
    off, _, _ = agg
    assert off.loc["KC"].penalties == 1 and off.loc["KC"].penalty_yards == 5
    assert off.loc["DET"].penalties == 0 and off.loc["DET"].penalty_yards == 0   # no penalty rows in a game with play-by-play
    assert off.loc["DET"].penalties is not pd.NA and not pd.isna(off.loc["DET"].penalties)


def test_air_yards_and_cpoe_sum_only_attempts_and_carry_their_counts(agg):
    d = agg[0].loc["DET"]
    assert d.air_yards_sum == 8 + 15 + 20 and d.air_yards_n == 3   # the sack has no air yards and is not an attempt
    assert d.cpoe_sum == pytest.approx(5 - 30 + 10) and d.cpoe_n == 3


def test_era_gate_makes_pre_2006_air_yards_and_cpoe_unavailable_not_zero(dcfg):
    off, qb, _ = pbp.aggregate_season(frame(det_plays(), season=2004, game_id="2004_01_DET_KC"), dcfg)
    d = strip(off).loc["DET"]
    for c in ("air_yards_sum", "air_yards_n", "cpoe_sum", "cpoe_n"):
        assert pd.isna(d[c]), f"{c} must be null (unavailable) before 2006, not zero"
    assert qb[["air_yards_sum", "air_yards_n", "cpoe_sum", "cpoe_n"]].isna().all().all()
    # everything the source does provide in 2004 is unaffected by the gate
    assert d.pass_attempts == 3 and d.completions == 2


def test_early_scramble_flagged_only_by_qb_scramble_is_still_a_dropback(dcfg):
    """Early seasons mark scrambles with qb_dropback == 0; the scramble flag alone must make it a dropback."""
    D = {"posteam": "DET", "defteam": "KC", "wp": 0.5}
    rows = [dict(D, play_type="run", rush=1, qb_dropback=0, qb_scramble=1, rush_attempt=1, rushing_yards=5, yards_gained=5,
                 epa=0.2, success=1, down=1, rusher_player_id="P1"),
            dict(D, play_type="run", rush=1, rush_attempt=1, rushing_yards=3, yards_gained=3, epa=0.0, success=0, down=1,
                 rusher_player_id="R1"),
            {"posteam": "KC", "defteam": "DET", "wp": 0.5, "play_type": "run", "rush": 1, "rush_attempt": 1, "rushing_yards": 1,
             "yards_gained": 1, "epa": 0.0, "success": 0, "down": 1, "rusher_player_id": "K1"}]
    off, qb, _ = pbp.aggregate_season(frame(rows, season=2001, game_id="2001_01_DET_KC"), dcfg)
    d = strip(off).loc["DET"]
    assert d.dropback_n == 1 and d.scrambles == 1 and d.rush_n == 1
    assert qb.set_index("qb_id").loc["P1"].scrambles == 1


def test_qb_table_started_primary_and_attribution(agg):
    _, qb, _ = agg
    assert set(qb.index) == {"P1", "P2"}
    p1, p2 = qb.loc["P1"], qb.loc["P2"]
    assert bool(p1.started) and not bool(p2.started)         # P1 has the first dropback
    assert bool(p1.is_primary) and not bool(p2.is_primary)   # and the most dropbacks
    assert p1.dropbacks == 4 and p1.attempts == 2 and p1.sacks == 1 and p1.scrambles == 1
    assert p1.scramble_yards == 6 and p1.sack_yards_lost == 7
    assert p2.dropbacks == 1 and p2.attempts == 1 and p2.pass_td == 1 and p2.pass_yards == 25
    assert p1.epa_n == 4 and p1.epa_sum == pytest.approx(0.5 - 0.8 - 1.5 + 0.3)


def test_qb_rows_sum_to_the_team_dropbacks(agg):
    off, qb, _ = agg
    assert qb.dropbacks.sum() == off.loc["DET"].dropback_n


def test_game_facts_times_scores_and_null_counts(dcfg):
    rows = det_plays()
    times = ["2023-09-08T00:30:00Z", "2023-09-08T00:45:00Z", "13:17:35", None, "2023-09-08T01:10:00Z", "2023-09-08T02:00:00Z",
             "2023-09-08T03:30:00Z", "2023-09-09T03:30:00Z",   # next-day outlier: ignored and counted
             None, None, None, "2023-09-08T03:40:00Z", "2023-09-08T03:41:00Z"]
    assert len(times) == len(rows)
    for r, t in zip(rows, times):
        r["time_of_day"] = t
    df = frame(rows)
    df["home_score"], df["away_score"] = [0] * (len(df) - 1) + [27], [0] * (len(df) - 1) + [20]
    _, _, game = pbp.aggregate_season(df, dcfg)
    g = game.iloc[0]
    assert g.n_plays == len(rows)
    assert g.first_time_utc == pd.Timestamp("2023-09-08T00:30:00Z")
    assert g.last_time_utc == pd.Timestamp("2023-09-08T03:41:00Z")   # not the next-day outlier
    assert g.n_time_outlier == 1
    # 7 usable stamps; the bare clock "13:17:35", four missing values and the outlier are all unusable (never guessed)
    assert g.n_time_null == len(rows) - 7
    assert (g.home_score_pbp, g.away_score_pbp) == (27, 20)


def test_market_columns_are_never_read(dcfg):
    assert not [c for c in pbp.PBP_COLUMNS if any(k in c.lower() for k in ("vegas", "spread", "total_line", "moneyline", "odds"))]
