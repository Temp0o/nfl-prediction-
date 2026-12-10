"""Step 5a: derived rating families (F3-F7) and the further schedule context group (F8)."""
import numpy as np
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.features import pit, pit_check, ratings, registry
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from test_phase2_pit import league


@pytest.fixture(scope="module")
def p2():
    return load_phase2_config()


@pytest.fixture
def dg(tmp_path):
    return league(load_config(), tmp_path, seeds=21)


def _ctx(dg, p2, cutoff="final", tg=None):
    return pit.make_context(dg, cutoff, p2, load_config().asof, PHASE1_RULE, team_game=tg)


# ------------------------------------------------------------------ F8
def test_context_additions_flags_follow_rest_days_and_missing_stays_missing(dg, p2):
    d = dg.copy()
    ids = list(d["game_id"][:3])
    d.loc[d["game_id"] == ids[0], ["home_rest", "away_rest"]] = [14, 4]       # home off a bye, away on a short week
    d.loc[d["game_id"] == ids[1], ["home_rest", "away_rest"]] = [10, 5]       # boundaries: 10 -> bye, 5 -> short
    d.loc[d["game_id"] == ids[2], ["home_rest", "away_rest"]] = [9, 6]        # neither
    f = registry.get("context_additions").fn(_ctx(d, p2)).loc[ids]
    assert list(f["home_bye"]) == [1, 1, 0] and list(f["away_bye"]) == [0, 0, 0]
    assert list(f["away_short_week"]) == [1, 1, 0] and list(f["home_short_week"]) == [0, 0, 0]
    full = registry.get("context_additions").fn(_ctx(dg, p2))
    nan_row = dg.index[dg["home_rest"].isna()]
    assert len(nan_row) == 1
    gid = dg.loc[nan_row[0], "game_id"]
    assert full.loc[gid, ["home_bye", "home_short_week"]].isna().all()          # unknown rest is NOT treated as a normal week
    assert full.drop(index=gid).notna().all().all()


def test_games_before_counts_each_teams_earlier_scheduled_games_per_season(dg, p2):
    f = registry.get("context_additions").fn(_ctx(dg, p2))
    for team in ("KC", "GB"):
        for season in (2022, 2023):
            g = dg[(dg["season"] == season) & ((dg["home_team"] == team) | (dg["away_team"] == team))].sort_values("kickoff_utc")
            n = [f.loc[r.game_id, "home_games_before" if r.home_team == team else "away_games_before"] for r in g.itertuples()]
            assert n == list(range(len(g)))                                       # 0,1,2,... within each season, restarting each year


def test_primetime_follows_local_kickoff_hour(dg, p2):
    f = registry.get("context_additions").fn(_ctx(dg, p2))
    et = dg["kickoff_utc"].dt.tz_convert("America/New_York")
    expect = ((et.dt.hour + et.dt.minute / 60) >= 19).astype(float).to_numpy()
    assert np.array_equal(f.loc[dg["game_id"], "primetime"].to_numpy(), expect)
    assert 0 < expect.sum() < len(expect)                                          # the league has Monday-night games and Sunday-early games


@pytest.mark.parametrize("cutoff", ["early", "final"])
def test_context_additions_is_schedule_only_and_invariant(dg, p2, cutoff):
    T = dg["kickoff_utc"].sort_values().iloc[len(dg) // 2]
    cfg = load_config()
    assert pit_check.assert_pit_invariance(dg, ["context_additions"], cutoff, p2, cfg.asof, T) > 5
    assert pit_check.assert_replay_invariance(dg, ["context_additions"], cutoff, p2, cfg.asof, T) > 5


# ------------------------------------------------------------------ F3-F7 recipes
def _tg(**cols):
    base = {"off_dropback_n": 30, "off_rush_n": 25, "off_sacks": 3, "off_interceptions": 1, "off_fumbles_lost": 1, "penalties": 5,
            "off_explosive_pass": 3, "off_explosive_rush": 2, "off_cpoe_sum": 12.0, "off_cpoe_n": 20,
            "off_air_yards_sum": 240.0, "off_air_yards_n": 24}
    base.update(cols)
    return pd.DataFrame([base])


@pytest.mark.parametrize("recipe,y,w", [
    ("sack_rate", 3 / 30, 30), ("pass_explosive", 3 / 30, 30), ("rush_explosive", 2 / 25, 25),
    ("turnover_rate", 2 / 55, 55), ("penalty_rate", 5 / 55, 55), ("cpoe", 12 / 20, 20), ("air_yards", 10.0, 24)])
def test_recipe_value_and_weight(recipe, y, w):
    val, wt = ratings.OFFDEF_RECIPES[recipe]
    t = _tg()
    assert val(t).iloc[0] == pytest.approx(y) and wt(t).iloc[0] == pytest.approx(w)


@pytest.mark.parametrize("recipe", ["sack_rate", "cpoe", "air_yards", "pass_explosive", "turnover_rate"])
def test_recipes_return_nan_not_zero_when_the_denominator_is_missing(recipe):
    val, _ = ratings.OFFDEF_RECIPES[recipe]
    t = _tg(off_dropback_n=0, off_rush_n=0, off_cpoe_n=0)
    t["off_air_yards_n"] = pd.array([pd.NA], dtype="Int64")
    assert np.isnan(float(val(t).iloc[0]))


def test_derived_families_reuse_frozen_hyper_parameters_and_declare_the_lookahead_tag(p2):
    base, der = ratings.frozen_specs(p2), ratings.derived_specs(p2)
    assert set(der) == set(ratings.DERIVED)
    for fam, (recipe, b, la) in ratings.DERIVED.items():
        s = der[fam]
        assert (s.half_life_days, s.season_carry, s.lam) == (base[b].half_life_days, base[b].season_carry, base[b].lam)
        assert s.recipe == recipe and s.instrument_lookahead_possible == la and s.kind == "offdef" and s.tier == "stats"


def test_lookahead_tags_match_the_instrument_note():
    g = registry.all_groups()
    tagged = {n for n, s in g.items() if "instrument_lookahead_possible" in s.tags}
    assert tagged == {"epa_ratings", "early_down", "cpoe_air_yards"}              # EPA/success/CPOE-derived only (docs/EPA_MEASUREMENT.md)


def test_every_declared_screening_group_that_exists_is_registered_under_its_family_id(p2):
    known = registry.all_groups()
    for fid in p2.screening_family:
        num, name = fid.split("_", 1)
        if int(num[1:]) >= 9:                 # QB groups (F9, F10) arrive in step 6; the family size K stays fixed
            continue
        assert name in known, f"{fid} -> {name} is not a registered group"
