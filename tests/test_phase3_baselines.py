"""The pre-declared baselines (features/points_baselines.py): hand-computed values, availability strictness, no peeking at the target or the future."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nflpred.features import points_baselines as B

D = pd.Timedelta(days=1)


def game(gid, season, home, away, hs, as_, kick):
    kick = pd.Timestamp(kick, tz="UTC")
    return {"game_id": gid, "season": season, "home_team": home, "away_team": away, "home_score": hs, "away_score": as_, "kickoff_utc": kick,
            "score_available_at": kick + 36 * pd.Timedelta(hours=1), "cutoff_utc": kick - pd.Timedelta(minutes=90)}


def ctx_of(games, played_ids=None):
    g = pd.DataFrame(games)
    hist = g if played_ids is None else g[g["game_id"].isin(played_ids)]
    return SimpleNamespace(targets=g, history=hist)


# two finished seasons then a third: league means are hand-computable
PRIOR = [game("a1", 2020, "X", "Y", 30, 20, "2020-09-10"), game("a2", 2020, "Y", "Z", 17, 27, "2020-09-17"),
         game("b1", 2021, "X", "Z", 24, 21, "2021-09-09"), game("b2", 2021, "Z", "Y", 10, 20, "2021-09-16")]


def test_league_means_use_only_finished_earlier_seasons_and_pool_games():
    hist = pd.DataFrame(PRIOR + [game("c1", 2022, "X", "Y", 99, 0, "2022-09-08")])
    m = B.league_means(hist, 2022, first_season=2020)
    assert m["Bh0"] == pytest.approx((30 + 17 + 24 + 10) / 4) and m["Ba0"] == pytest.approx((20 + 27 + 21 + 20) / 4)
    assert m["Bm0"] == pytest.approx(m["Bh0"] - m["Ba0"]) and m["Bt0"] == pytest.approx(m["Bh0"] + m["Ba0"])
    assert m["Bt1"] == pytest.approx(m["Bt0"])                                        # only two earlier seasons: the trailing three are all of them
    m21 = B.league_means(hist, 2021, first_season=2020)
    assert m21["Bt0"] == pytest.approx(((30 + 20) + (17 + 27)) / 2)                # season 2021 sees 2020 only: totals 50 and 44
    assert np.isnan(B.league_means(hist, 2020, first_season=2020)["Bt0"])
    far = pd.DataFrame([game("o", 2015, "X", "Y", 60, 60, "2015-09-10")] + PRIOR)
    assert B.league_means(far, 2022, first_season=2000)["Bt1"] == pytest.approx(B.league_means(pd.DataFrame(PRIOR), 2022, first_season=2000)["Bt1"])   # 2015 is outside S-3..S-1


def test_team_pace_baselines_match_hand_arithmetic_and_shrink_toward_the_league():
    cur = [game("c1", 2022, "X", "Z", 28, 14, "2022-09-08"), game("c2", 2022, "Y", "Z", 20, 23, "2022-09-15"),
           game("c3", 2022, "X", "Y", 0, 0, "2022-09-29")]                           # target: X hosts Y; scores of c3 are never used for itself
    t = B.baseline_table(ctx_of(PRIOR + cur), first_season=2020)
    lm = B.league_means(pd.DataFrame(PRIOR), 2022, first_season=2020)
    L = (lm["Bh0"] + lm["Ba0"]) / 2
    r = t.loc["c3"]
    # X played c1 (28 for, 14 against); Y played c2 (20 for, 23 against); both available (>36h) before c3's cutoff
    assert r["n_home"] == 1 and r["n_away"] == 1
    dx, dy = 1 / 9 * (42 - lm["Bt1"]), 1 / 9 * (43 - lm["Bt1"])
    assert r["Bt2"] == pytest.approx(lm["Bt1"] + dx + dy)
    assert r["Bh1"] == pytest.approx(lm["Bh0"] + 1 / 9 * (28 - L) + 1 / 9 * (23 - L))
    assert r["Ba1"] == pytest.approx(lm["Ba0"] + 1 / 9 * (20 - L) + 1 / 9 * (14 - L))
    first = t.loc["c1"]                                                              # week 1: nothing available, the baselines fall back to the league level exactly
    assert first["n_home"] == 0 and first["Bt2"] == pytest.approx(lm["Bt1"]) and first["Bh1"] == pytest.approx(lm["Bh0"]) and first["Ba1"] == pytest.approx(lm["Ba0"])
    big = [game(f"k{i}", 2022, "X", "Z", 50, 40, f"2022-0{1 + i // 3 + 1}-{10 + i}") for i in range(6)] + [game("tgt", 2022, "X", "Y", 0, 0, "2022-12-20")]
    n = B.baseline_table(ctx_of(PRIOR + big), first_season=2020).loc["tgt"]
    assert n["n_home"] == 6 and n["Bt2"] > lm["Bt1"]                                 # more games -> the team's own level carries more weight
    assert (6 / 14) * (90 - lm["Bt1"]) > (1 / 9) * (42 - lm["Bt1"])


def test_the_shrinkage_uses_each_teams_own_game_count_when_the_counts_differ():
    """Equal counts (the test above) cannot tell a home count used for the away team from the right one: here X has played three games and Y one."""
    cur = [game("c1", 2022, "X", "Z", 28, 14, "2022-09-08"), game("c2", 2022, "Z", "X", 17, 31, "2022-09-15"), game("c3", 2022, "X", "Z", 20, 13, "2022-09-22"),
           game("c4", 2022, "Y", "Z", 20, 23, "2022-09-22"), game("c5", 2022, "X", "Y", 0, 0, "2022-10-20")]
    r = B.baseline_table(ctx_of(PRIOR + cur), first_season=2020).loc["c5"]
    lm = B.league_means(pd.DataFrame(PRIOR), 2022, first_season=2020)
    L = (lm["Bh0"] + lm["Ba0"]) / 2
    assert r["n_home"] == 3 and r["n_away"] == 1
    sx, ax, sy, ay = 28 + 31 + 20, 14 + 17 + 13, 20, 23                              # X scored 79 and allowed 44 in three games; Y scored 20 and allowed 23 in one
    kx, ky = 3 / 11, 1 / 9
    assert r["Bt2"] == pytest.approx(lm["Bt1"] + kx * ((sx + ax) / 3 - lm["Bt1"]) + ky * ((sy + ay) / 1 - lm["Bt1"]))
    assert r["Bh1"] == pytest.approx(lm["Bh0"] + kx * (sx / 3 - L) + ky * (ay / 1 - L))
    assert r["Ba1"] == pytest.approx(lm["Ba0"] + ky * (sy / 1 - L) + kx * (ax / 3 - L))


def test_a_score_is_used_only_when_available_strictly_before_the_cutoff():
    thu = game("thu", 2022, "X", "Z", 40, 10, "2022-09-08")
    tgt_on_time = game("t1", 2022, "X", "Y", 0, 0, "2022-09-10")                     # 2 days later: the Thursday score (36h) is available
    tgt_too_early = game("t2", 2022, "X", "Y", 0, 0, "2022-09-09")                   # < 36h after kickoff of "thu": not yet available
    tbl = B.baseline_table(ctx_of(PRIOR + [thu, tgt_on_time, tgt_too_early]), first_season=2020)
    assert tbl.loc["t1", "n_home"] == 1 and tbl.loc["t2", "n_home"] == 0
    boundary = dict(tgt_too_early, game_id="t3", cutoff_utc=thu["score_available_at"])
    t = B.baseline_table(ctx_of(PRIOR + [thu, boundary]), first_season=2020)
    assert t.loc["t3", "n_home"] == 0                                                # available AT the cutoff is not strictly before it


def test_a_baseline_never_depends_on_the_target_or_later_results():
    games = PRIOR + [game("c1", 2022, "X", "Z", 28, 14, "2022-09-08"), game("c2", 2022, "Y", "Z", 20, 23, "2022-09-15"), game("c3", 2022, "X", "Y", 7, 9, "2022-09-29"),
                     game("c4", 2022, "Y", "X", 41, 3, "2022-10-06")]
    base = B.baseline_table(ctx_of(games), first_season=2020)
    changed = [dict(g, home_score=g["home_score"] + 17, away_score=g["away_score"] - 5) if g["game_id"] in ("c3", "c4") else g for g in games]
    alt = B.baseline_table(ctx_of(changed), first_season=2020)
    for gid in ("c1", "c2", "c3"):                                                   # c3's own score and c4's (later) score change nothing for c3 or earlier games
        assert np.allclose(base.loc[gid].to_numpy(dtype=float), alt.loc[gid].to_numpy(dtype=float), equal_nan=True), gid
    assert not np.allclose(base.loc["c4"].to_numpy(dtype=float), alt.loc["c4"].to_numpy(dtype=float), equal_nan=True)    # the change is visible once it is available


def test_an_unplayed_game_is_a_target_but_not_history():
    games = PRIOR + [game("c1", 2022, "X", "Z", 28, 14, "2022-09-08"), game("c2", 2022, "X", "Y", 0, 0, "2022-10-20")]
    t = B.baseline_table(ctx_of(games, played_ids=[g["game_id"] for g in PRIOR + games[-2:-1]]), first_season=2020)
    assert t.loc["c2", "n_home"] == 1 and np.isfinite(t.loc["c2", "Bt2"])


def test_bt1_is_the_mean_over_exactly_the_three_trailing_seasons():
    """Five earlier seasons with distinct totals: Bt1 for season S uses S-3..S-1 only (not two, not four)."""
    games = [game(f"g{y}", y, "X", "Y", 10 * (y - 2016), 10 * (y - 2016), f"{y}-09-10") for y in range(2017, 2022)]     # totals 20, 40, 60, 80, 100 for 2017..2021
    hist = pd.DataFrame(games)
    totals = {y: 20.0 * (y - 2016) for y in range(2017, 2022)}
    for target, seasons in ((2022, (2019, 2020, 2021)), (2021, (2018, 2019, 2020)), (2020, (2017, 2018, 2019)), (2019, (2017, 2018))):
        got = B.league_means(hist, target, first_season=2017)["Bt1"]
        assert got == pytest.approx(np.mean([totals[y] for y in seasons])), (target, got)
    assert np.isnan(B.league_means(hist, 2017, first_season=2017)["Bt1"])


def test_the_baseline_table_reports_the_latest_availability_time_it_used():
    cur = [game("c1", 2022, "X", "Z", 28, 14, "2022-09-08"), game("c2", 2022, "Y", "Z", 20, 23, "2022-09-15"), game("c3", 2022, "X", "Y", 0, 0, "2022-09-29")]
    t = B.baseline_table(ctx_of(PRIOR + cur), first_season=2020)
    cut = pd.Timestamp("2022-09-29", tz="UTC") - pd.Timedelta(minutes=90)
    for gid in ("c1", "c2", "c3"):
        known = pd.Timestamp(t.loc[gid, "fit_max_avail_ns"], tz="UTC")
        assert known < pd.Timestamp(PRIOR[0]["kickoff_utc"]) + pd.Timedelta(days=4000)
    # c3 used c1 and c2 (both available > 36 hours before c3): the latest is c2's availability; never c3's own
    c2_avail = pd.Timestamp("2022-09-15", tz="UTC") + pd.Timedelta(hours=36)
    assert pd.Timestamp(t.loc["c3", "fit_max_avail_ns"], tz="UTC") == c2_avail and c2_avail < cut
    # week 1 of the season used only the finished earlier seasons
    assert pd.Timestamp(t.loc["c1", "fit_max_avail_ns"], tz="UTC") == pd.Timestamp("2021-09-16", tz="UTC") + pd.Timedelta(hours=36)


def test_baseline_constants_are_tied_to_the_declared_configuration():
    from nflpred.phase3_config import load_phase3_config
    raw = load_phase3_config().raw
    assert B.N0 == float(raw["baselines"]["shrink_games"]) and int(raw["baselines"]["trailing_seasons"]) == 3
    first = [v for k, v in raw.items() if isinstance(v, dict) and "training_first_season" in v]
    assert first and B.FIRST_SEASON == int(first[0]["training_first_season"])
    assert "three seasons" in raw["baselines"]["definitions"]["total_Bt1"] or "trailing three" in raw["baselines"]["definitions"]["total_Bt1"]
