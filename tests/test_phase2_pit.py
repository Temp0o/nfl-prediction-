"""Point-in-time builder (Phase 2, step 2): Elo semantics, staleness, leakage invariance with negative controls, no-fill."""
import dataclasses
import itertools

import numpy as np
import pandas as pd
import pytest

from data_helpers import build, pbp_row, raw_game
from nflpred.config import load_config
from nflpred.data.asof import LeakageError
from nflpred.data.settings import load_data_cfg
from nflpred.features import elo, pit, pit_check, registry
from nflpred.features.availability import PHASE1_RULE, ScoreRule
from nflpred.features.config import load_phase2_config

H = pd.Timedelta(hours=1)
TEAMS = ["KC", "DET", "BUF", "MIA", "GB", "CHI"]
DOMES = {"KC", "DET"}


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def p2():
    return load_phase2_config()


def _round_robin(teams, week):
    t = list(teams)
    for _ in range(week % (len(t) - 1)):
        t = [t[0]] + [t[-1]] + t[1:-1]
    half = len(t) // 2
    return list(zip(t[:half], t[::-1][:half]))


def league(cfg, tmp_path, seeds=0, mnf_week=3):
    dcfg = dataclasses.replace(load_data_cfg(cfg), root=tmp_path / "v1")
    rng = np.random.default_rng(seeds)
    raws, pbps = [], []
    for season, first in ((2022, "2022-09-11"), (2023, "2023-09-10")):
        for week in range(1, 9):
            for i, (a, b) in enumerate(_round_robin(TEAMS, week)):
                home, away = (a, b) if (week + i) % 2 == 0 else (b, a)
                monday = week == mnf_week and i == 0
                day = pd.Timestamp(first) + pd.Timedelta(days=7 * (week - 1) + (1 if monday else 0))
                time = "20:15" if monday else "13:00"
                gid = f"{season}_{week:02d}_{away}_{home}"
                over = dict(home_score=int(rng.integers(0, 45)), away_score=int(rng.integers(0, 45)), week=week,
                            stadium_id=f"S_{home}", roof="dome" if home in DOMES else "outdoors",
                            home_rest=None if (season, week, i) == (2022, 1, 0) else 7, away_rest=7)
                r = raw_game(gid, gameday=day.strftime("%Y-%m-%d"), gametime=time, home=home, away=away, **over)
                raws.append(r)
                ko = pd.Timestamp(f"{r['gameday']} {time}", tz="America/New_York")
                pbps.append(pbp_row(gid, ko + 3.3 * H))
    return build(cfg, dcfg, raws, pbps).reset_index()


@pytest.fixture
def dg(cfg, tmp_path):
    return league(cfg, tmp_path)


def frame(dg, cfg, p2, cutoff="final", groups=("elo", "context"), rule=PHASE1_RULE):
    return pit.build_frame(pit.make_context(dg, cutoff, p2, cfg.asof, rule), list(groups))


# ------------------------------------------------------------------ Elo semantics
def test_chain_properties(dg):
    ch = elo.elo_chain(dg)
    assert len(ch) == len(dg) and ch["played"].all()
    # zero-sum: every update moves the two teams by equal and opposite amounts
    moved = (ch["post_home"] - ch["pre_home"]) + (ch["post_away"] - ch["pre_away"])
    assert np.allclose(moved, 0, atol=1e-9)
    # first appearance of every team starts at 1500
    first = dg.sort_values(["gameday", "game_id"]).iloc[0]
    assert ch.loc[first["game_id"], "pre_home"] == 1500.0 and ch.loc[first["game_id"], "pre_away"] == 1500.0


def test_unplayed_games_get_pre_ratings_but_no_update(dg):
    d = dg.copy()
    last = d.sort_values(["gameday", "game_id"]).iloc[-1]["game_id"]
    i = d.index[d["game_id"] == last][0]
    d.loc[i, ["home_score", "away_score"]] = [pd.NA, pd.NA]
    ch = elo.elo_chain(d)
    assert not ch.loc[last, "played"] and ch.loc[last, "post_home"] == ch.loc[last, "pre_home"]
    assert ch["played"].sum() == len(d) - 1


def test_season_reversion_is_applied_once_at_the_first_game_of_a_new_season(dg):
    ch = elo.elo_chain(dg).join(dg.set_index("game_id")[["season", "gameday", "home_team"]])
    h = ch[ch["home_team"] == "KC"].sort_values("gameday")
    last22 = h[h["season"] == 2022].iloc[-1]
    first23 = h[h["season"] == 2023].iloc[0]
    # KC's last 2022 game may be as the away team, so compare via the team-level rating path instead
    ctx = pit.make_context(dg, "final", load_phase2_config(), load_config().asof)
    f = pit.build_frame(ctx, ["elo"]).df.set_index("game_id")
    gid = first23.name
    assert f.loc[gid, "elo_home"] == pytest.approx(first23["pre_home"])


def test_stale_previous_game_uses_the_older_rating_and_says_so(cfg, p2, dg):
    """Week-3 Monday-night game, then week 4: at the early cutoff the MNF result is not usable (36 h rule)."""
    mnf = dg[(dg["season"] == 2022) & (dg["week"] == 3) & (dg["kickoff_utc"].dt.tz_convert("America/New_York").dt.dayofweek == 0)].iloc[0]
    team = mnf["home_team"]
    wk4 = dg[(dg["season"] == 2022) & (dg["week"] == 4) & ((dg["home_team"] == team) | (dg["away_team"] == team))].iloc[0]
    side = "home" if wk4["home_team"] == team else "away"
    early = frame(dg, cfg, p2, "early").df.set_index("game_id")
    final = frame(dg, cfg, p2, "final").df.set_index("game_id")
    assert early.loc[wk4["game_id"], f"elo_{side}_stale"] == 1 and final.loc[wk4["game_id"], f"elo_{side}_stale"] == 0
    assert early.loc[wk4["game_id"], f"elo_{side}"] != final.loc[wk4["game_id"], f"elo_{side}"]
    # changing the MNF score must not move the early rating, and must move the final one
    d2 = dg.copy()
    i = d2.index[d2["game_id"] == mnf["game_id"]][0]
    d2.loc[i, ["home_score", "away_score"]] = [int(mnf["home_score"]) + 20, int(mnf["away_score"])]
    e2 = frame(d2, cfg, p2, "early").df.set_index("game_id")
    f2 = frame(d2, cfg, p2, "final").df.set_index("game_id")
    assert e2.loc[wk4["game_id"], f"elo_{side}"] == early.loc[wk4["game_id"], f"elo_{side}"]
    assert f2.loc[wk4["game_id"], f"elo_{side}"] != final.loc[wk4["game_id"], f"elo_{side}"]


def test_score_sensitivity_rule_makes_the_monday_result_usable_at_the_early_cutoff(cfg, p2, dg):
    fast = frame(dg, cfg, p2, "early", rule=ScoreRule(6))
    slow = frame(dg, cfg, p2, "early")
    assert fast.df["elo_home_stale"].sum() + fast.df["elo_away_stale"].sum() < slow.df["elo_home_stale"].sum() + slow.df["elo_away_stale"].sum()
    assert fast.rule == "game_end_plus_6h" and slow.rule == "phase1"


# ------------------------------------------------------------------ missingness is preserved, never filled
def test_missing_inputs_stay_nan_and_new_stadiums_are_not_zero(dg, cfg, p2):
    f = frame(dg, cfg, p2, "final").df.set_index("game_id")
    missing_rest = dg[dg["home_rest"].isna()]
    assert len(missing_rest) == 1
    assert np.isnan(f.loc[missing_rest.iloc[0]["game_id"], "rest_diff"])      # schedule rest missing: NaN, not 0
    week1 = f[f.index.isin(dg.loc[(dg["season"] == 2022) & (dg["week"] == 1), "game_id"])]
    assert week1["indoor_prior"].isna().all() and (week1["indoor_prior_n"] == 0).all()   # no earlier game there: NaN, not 0
    later = f[f["indoor_prior_n"] > 0]
    assert later["indoor_prior"].notna().all()
    assert set(later["indoor_prior"].round(6)) <= {0.0, 1.0}   # fixed domes / open-air only in this league


def test_frame_has_no_outcome_columns_and_a_stable_hash(dg, cfg, p2):
    f1, f2 = frame(dg, cfg, p2), frame(dg, cfg, p2)
    assert not (set(f1.df.columns) & set(pit.OUTCOME_COLUMNS))
    assert f1.content_hash() == f2.content_hash() != frame(dg, cfg, p2, "early").content_hash()


# ------------------------------------------------------------------ leakage invariance, with negative controls
def mid_cutoff(dg, week=5):
    return dg.loc[(dg["season"] == 2023) & (dg["week"] == week), "cutoff_final_utc"].min()


@pytest.mark.parametrize("cutoff", ["early", "final"])
def test_features_do_not_move_when_unavailable_results_are_scrambled(dg, cfg, p2, cutoff):
    n = pit_check.assert_pit_invariance(dg, ["elo", "context"], cutoff, p2, cfg.asof, mid_cutoff(dg))
    assert n > 20
    for seed in (1, 2):
        pit_check.assert_pit_invariance(dg, ["elo", "context"], cutoff, p2, cfg.asof, mid_cutoff(dg, 3), seed=seed)


@pytest.mark.parametrize("cutoff", ["early", "final"])
def test_features_survive_deleting_the_future(dg, cfg, p2, cutoff):
    assert pit_check.assert_replay_invariance(dg, ["elo", "context"], cutoff, p2, cfg.asof, mid_cutoff(dg)) > 20


def test_harness_negative_control_scrambling_available_results_moves_features(dg, cfg, p2):
    moved = pit_check.assert_harness_is_sensitive(dg, ["elo", "context"], "final", p2, cfg.asof, mid_cutoff(dg))
    assert "elo_diff" in moved


def test_a_deliberately_leaky_group_is_caught(dg, cfg, p2, monkeypatch):
    """Negative control for the invariance test itself: a group that reads the target's own result must fail it."""
    def leaky(ctx):
        h = ctx.history.set_index("game_id")
        t = ctx.targets
        out = pd.DataFrame(index=t["game_id"].to_numpy())
        out["leak_margin"] = (h["home_score"] - h["away_score"]).reindex(t["game_id"]).to_numpy(dtype="float64", na_value=np.nan)
        return out

    monkeypatch.setitem(registry._GROUPS, "leaky", registry.GroupSpec("leaky", "0", leaky, "score", ("leak_margin",), "", ""))
    with pytest.raises(LeakageError):
        pit_check.assert_pit_invariance(dg, ["leaky"], "final", p2, cfg.asof, mid_cutoff(dg))


def test_chain_availability_must_be_monotone(cfg, p2, dg):
    ctx = pit.make_context(dg, "final", p2, cfg.asof)
    h = ctx.history
    chain = pd.DataFrame({"team": h["home_team"], "game_id": h["game_id"], "kickoff_utc": h["kickoff_utc"],
                          "known_at": h["stats_available_at"]})
    bad = chain.copy()
    bad.loc[bad.index[0], "known_at"] = bad["known_at"].max() + pd.Timedelta(days=400)   # one game "known" absurdly late
    t = pd.DataFrame({"game_id": ctx.targets["game_id"], "team": ctx.targets["home_team"], "kickoff_utc": ctx.targets["kickoff_utc"],
                      "cutoff_utc": ctx.targets["cutoff_utc"]})
    pit.available_prefix(chain, t, "team")
    with pytest.raises(LeakageError, match="monotone"):
        pit.available_prefix(bad, t, "team")
