"""Pregame accessors on a small synthetic world (KC at home to DET, 2023 weeks 1-4 plus one 2025 game). Boundaries are tested at
the exact cutoff: information known AT the cutoff is not usable, one second earlier is."""
import dataclasses
import json

import pandas as pd
import pytest

from data_helpers import build, pbp_row, raw_game
from nflpred.config import load_config
from nflpred.data.asof import LeakageError
from nflpred.data.pregame import AVAILABLE, MISSING, UNAVAILABLE, PregameData
from nflpred.data.schema import write_table, table_path
from nflpred.data.settings import load_data_cfg
from nflpred.data.tables import depth, games, injuries

S1 = pd.Timedelta(seconds=1)
H = pd.Timedelta(hours=1)

GAMES = [("2023_01_DET_KC", "2023-09-07", "20:20"),   # Thursday night
         ("2023_02_DET_KC", "2023-09-17", "13:00"),   # Sunday
         ("2023_03_DET_KC", "2023-09-25", "20:15"),   # Monday night
         ("2023_04_DET_KC", "2023-10-01", "13:00"),   # Sunday: its predecessor is the Monday-night game
         ("2025_01_DET_KC", "2025-09-04", "20:20")]


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture
def dcfg(cfg, tmp_path):
    return dataclasses.replace(load_data_cfg(cfg), root=tmp_path / "v1")


def make_dim_game(cfg, dcfg):
    raws = [raw_game(g, gameday=d, gametime=t, week=int(g[5:7])) for g, d, t in GAMES]
    dg = build(cfg, dcfg, raws, [pbp_row(g, pd.Timestamp(r["gameday"] + " " + r["gametime"], tz="America/New_York") + 3.3 * H)
                                 for (g, _, _), r in zip(GAMES, raws)])
    return dg.reset_index()


def inj_frame(rows):
    base = dict(season=2023, week=1, team="KC", gsis_id="P1", row_hash="h", game_id=None, game_type="REG", position_group="QB",
                full_name="P One", report_status="QUESTIONABLE", report_primary_injury="Knee", report_secondary_injury=None,
                practice_status="LIMITED", practice_primary_injury="Knee", practice_secondary_injury=None, known_at=None,
                known_at_basis="source_timestamp")
    return pd.DataFrame([{**base, **r} for r in rows])


@pytest.fixture
def world(cfg, dcfg):
    """(PregameData, dim_game) with injury and depth tables written to a temp core directory."""
    dg = make_dim_game(cfg, dcfg)
    write_table(dg, games.DIM_GAME, table_path(dcfg.core_dir, games.DIM_GAME))
    return PregameData(cfg, dcfg), dg.set_index("game_id")


def write_injuries(dcfg, dg, rows):
    inj = inj_frame(rows)
    inj["season"] = inj["game_id"].str[:4].astype(int)
    inj["week"] = inj["game_id"].str[5:7].astype(int)
    inj["known_at"] = pd.to_datetime(inj["known_at"], utc=True)
    inj["known_at_basis"] = inj["known_at"].notna().map({True: "source_timestamp", False: "none"})
    write_table(inj, injuries.INJURY_REPORT, table_path(dcfg.core_dir, injuries.INJURY_REPORT))
    cov = injuries.build_coverage(inj, dg.reset_index())
    write_table(cov, injuries.INJURY_COVERAGE, table_path(dcfg.core_dir, injuries.INJURY_COVERAGE))


# ------------------------------------------------------------------ table access and target-game columns
def test_market_tables_are_refused_by_every_reader(world):
    pg, _ = world
    with pytest.raises(LeakageError, match="market"):
        pg.table("market_game_lines")
    with pytest.raises(LeakageError, match="market"):
        pg.research_table("market_game_lines")


@pytest.mark.parametrize("name,accessor", [("injury_report", "injuries_asof"), ("injury_coverage", "injuries_asof"),
                                            ("depth_chart", "depth_asof")])
def test_time_sensitive_tables_cannot_be_read_around_their_cutoff_accessor(world, name, accessor):
    pg, _ = world
    with pytest.raises(LeakageError, match=accessor):
        pg.table(name)


def test_game_context_refuses_post_game_and_at_kickoff_columns(world):
    pg, _ = world
    for col in ("home_score", "away_score", "overtime", "home_qb_id", "temp", "wind", "roof", "referee", "home_coach"):
        with pytest.raises(LeakageError, match="not available before kickoff"):
            pg.game_context("final", columns=["game_id", col])


def test_game_context_default_columns_are_only_static_or_pregame(world):
    pg, _ = world
    ctx = pg.game_context("final")
    for c in ctx.columns:
        if c in ("game_id", "cutoff_utc", "availability"):
            continue
        assert pg.timing("dim_game", c) in ("static", "pre_game"), c
    assert (ctx.availability == AVAILABLE).all()


def test_cutoffs_and_snapshot_validation(world):
    pg, dg = world
    final, early = pg.cutoffs("final").set_index("game_id"), pg.cutoffs("early").set_index("game_id")
    g = "2023_02_DET_KC"
    assert final.loc[g, "cutoff_utc"] == dg.loc[g, "kickoff_utc"] - pd.Timedelta(minutes=90)
    assert early.loc[g, "cutoff_utc"] == pd.Timestamp("2023-09-12T13:00:00Z")   # Tuesday 09:00 EDT of that week
    assert (early.cutoff_utc < final.cutoff_utc).all()
    with pytest.raises(ValueError):
        pg.cutoffs("late")


# ------------------------------------------------------------------ prior results
def history(rows):
    return pd.DataFrame(rows, columns=["game_id", "team", "pts"])


def test_prior_result_is_usable_only_strictly_before_the_cutoff(world, dcfg, cfg):
    pg, dg = world
    target = pd.DataFrame({"game_id": ["2023_02_DET_KC"], "team": ["KC"]})
    hist = history([("2023_01_DET_KC", "KC", 27)])
    cutoff = pg.cutoffs("final").set_index("game_id").loc["2023_02_DET_KC", "cutoff_utc"]
    for offset, expect_rows in ((-S1, 1), (pd.Timedelta(0), 0), (S1, 0)):
        d = dg.reset_index().copy()
        d.loc[d.game_id == "2023_01_DET_KC", "result_available_at"] = cutoff + offset
        write_table(d, games.DIM_GAME, table_path(dcfg.core_dir, games.DIM_GAME))
        out = PregameData(cfg, dcfg).available_history(target, hist, "final")
        assert len(out) == expect_rows, f"availability at cutoff{offset:+}"
        if expect_rows:
            assert out.h_pts.tolist() == [27] and (out.h_result_available_at < out.cutoff_utc).all()


def test_history_never_includes_the_target_game_or_later_games(world):
    pg, _ = world
    target = pd.DataFrame({"game_id": ["2023_02_DET_KC"], "team": ["KC"]})
    hist = history([("2023_01_DET_KC", "KC", 27), ("2023_02_DET_KC", "KC", 31), ("2023_03_DET_KC", "KC", 20), ("2023_04_DET_KC", "KC", 9)])
    out = pg.available_history(target, hist, "final")
    assert out.h_game_id.tolist() == ["2023_01_DET_KC"]


def test_history_is_per_team_and_a_target_without_history_gets_no_rows(world):
    pg, _ = world
    target = pd.DataFrame({"game_id": ["2023_01_DET_KC", "2023_02_DET_KC"], "team": ["KC", "DET"]})
    hist = history([("2023_01_DET_KC", "KC", 27), ("2023_01_DET_KC", "DET", 20)])
    out = pg.available_history(target, hist, "final")
    assert out[["target_game_id", "team", "h_game_id"]].values.tolist() == [["2023_02_DET_KC", "DET", "2023_01_DET_KC"]]
    # the first game has no prior game, so nothing is returned for it; absence is not a zero


def test_max_seasons_back(world):
    pg, _ = world
    target = pd.DataFrame({"game_id": ["2025_01_DET_KC"], "team": ["KC"]})
    hist = history([("2023_04_DET_KC", "KC", 9)])
    assert len(pg.available_history(target, hist, "final")) == 1
    assert len(pg.available_history(target, hist, "final", max_seasons_back=1)) == 0


def test_conservative_rule_cost_is_visible_at_the_early_cutoff_only(world):
    pg, _ = world
    early, final = pg.prior_result_gaps("early"), pg.prior_result_gaps("final")
    assert final.empty
    # the Monday-night game ends after Tuesday 09:00 ET + 0 h but before +36 h: its successor cannot use it at the early cutoff
    assert sorted(early[["game_id", "team", "prev_game_id"]].values.tolist()) == [
        ["2023_04_DET_KC", "DET", "2023_03_DET_KC"], ["2023_04_DET_KC", "KC", "2023_03_DET_KC"]]


# ------------------------------------------------------------------ injuries
def test_injuries_missing_unavailable_and_available_are_distinct(world, dcfg):
    pg, dg = world
    cut = pg.cutoffs("final").set_index("game_id")["cutoff_utc"]
    g2f, g3f = cut["2023_02_DET_KC"], cut["2023_03_DET_KC"]
    write_injuries(dcfg, dg, [
        dict(game_id="2023_02_DET_KC", team="KC", gsis_id="P1", row_hash="a", known_at=g2f - S1),
        dict(game_id="2023_02_DET_KC", team="DET", gsis_id="P2", row_hash="b", known_at=None),             # cannot be timed
        dict(game_id="2023_03_DET_KC", team="KC", gsis_id="P1", row_hash="c", known_at=g3f + H),            # known only after its cutoff
    ])
    st, rows = PregameData(pg.cfg, dcfg).injuries_asof("final")
    st = st.set_index(["game_id", "team"])
    assert st.loc[("2023_02_DET_KC", "KC"), "availability"] == AVAILABLE
    assert st.loc[("2023_02_DET_KC", "DET"), "availability"] == UNAVAILABLE and "verifiable" in st.loc[("2023_02_DET_KC", "DET"), "reason"]
    assert st.loc[("2023_03_DET_KC", "KC"), "availability"] == UNAVAILABLE and "before the cutoff" in st.loc[("2023_03_DET_KC", "KC"), "reason"]
    assert st.loc[("2023_01_DET_KC", "KC"), "availability"] == MISSING            # no rows at all: missing, not "no injuries"
    assert st.loc[("2023_01_DET_KC", "KC"), "n_rows"] == 0
    assert set(zip(rows.game_id, rows.team)) == {("2023_02_DET_KC", "KC")}        # only 'available' team-games return rows


def test_injury_known_exactly_at_the_cutoff_is_excluded(world, dcfg):
    pg, dg = world
    cut = pg.cutoffs("final").set_index("game_id").loc["2023_02_DET_KC", "cutoff_utc"]
    for offset, available in ((-S1, True), (pd.Timedelta(0), False), (S1, False)):
        write_injuries(dcfg, dg, [dict(game_id="2023_02_DET_KC", team="KC", known_at=cut + offset)])
        st, rows = PregameData(pg.cfg, dcfg).injuries_asof("final")
        a = st.set_index(["game_id", "team"]).loc[("2023_02_DET_KC", "KC"), "availability"]
        assert (a == AVAILABLE) is available, offset
        assert (len(rows) == 1) is available


def test_latest_version_known_before_the_cutoff_is_returned(world, dcfg):
    pg, dg = world
    early = pg.cutoffs("early").set_index("game_id").loc["2023_03_DET_KC", "cutoff_utc"]
    write_injuries(dcfg, dg, [
        dict(game_id="2023_03_DET_KC", team="KC", row_hash="v1", report_status="QUESTIONABLE", known_at=early - H),
        dict(game_id="2023_03_DET_KC", team="KC", row_hash="v2", report_status="OUT", known_at=early + H)])
    p = PregameData(pg.cfg, dcfg)
    _, r_early = p.injuries_asof("early")
    _, r_final = p.injuries_asof("final")
    assert r_early.report_status.tolist() == ["QUESTIONABLE"]     # the later 'OUT' was not yet known
    assert r_final.report_status.tolist() == ["OUT"]


# ------------------------------------------------------------------ depth charts
def depth_frame(dcfg, rows):
    base = dict(regime="timestamped_2025plus", season=2025, source_row=0, team="KC", week=None, game_type=None, known_at=None,
                known_at_basis="source_snapshot_timestamp", timing_quality="timestamped_snapshot", unit="offense", slot="QB1", depth_rank=1,
                gsis_id="Q1", espn_id=None, player_name="Q One", position_group="QB")
    df = pd.DataFrame([{**base, **r, "source_row": i} for i, r in enumerate(rows)])
    df["known_at"] = pd.to_datetime(df["known_at"], utc=True)
    write_table(df, depth.DEPTH_CHART, table_path(dcfg.core_dir, depth.DEPTH_CHART))


def set_validation(dcfg, passed):
    dcfg.validation_status.parent.mkdir(parents=True, exist_ok=True)
    dcfg.validation_status.write_text(json.dumps({"depth_charts_2025plus": {"passed": passed}}))


def test_weekly_depth_charts_are_never_returned_even_when_2025_is_validated(world, dcfg):
    pg, _ = world
    weekly = dict(regime="weekly_2001_2024", season=2023, team="KC", week=1, known_at=None, known_at_basis="none", timing_quality="untimed_weekly")
    depth_frame(dcfg, [weekly])
    set_validation(dcfg, True)
    st, rows = PregameData(pg.cfg, dcfg).depth_asof("final")
    old = st[st.season < 2025]
    assert (old.availability == UNAVAILABLE).all() and old.reason.str.contains("no timestamps").all()
    assert rows.empty                                  # the only rows in the table are weekly ones
    assert (rows.get("regime", pd.Series(dtype=str)) != "weekly_2001_2024").all()


def test_depth_2025_requires_a_passed_validation(world, dcfg):
    pg, _ = world
    snap = pd.Timestamp("2025-09-01T12:00:00Z")
    depth_frame(dcfg, [dict(known_at=snap)])
    for state in (None, False):
        if state is not None:
            set_validation(dcfg, state)
        st, rows = PregameData(pg.cfg, dcfg).depth_asof("final")
        assert rows.empty
        assert (st.availability == UNAVAILABLE).all()
        assert st[st.season == 2025].reason.str.contains("not validated").all()


def test_depth_picks_the_latest_snapshot_strictly_before_the_cutoff(world, dcfg):
    pg, _ = world
    g = "2025_01_DET_KC"
    c = pg.cutoffs("final").set_index("game_id").loc[g, "cutoff_utc"]
    e = pg.cutoffs("early").set_index("game_id").loc[g, "cutoff_utc"]
    s_early, s_final = e - H, c - H
    depth_frame(dcfg, [dict(known_at=s_early, slot="QB1", gsis_id="Q_EARLY"), dict(known_at=s_final, slot="QB1", gsis_id="Q_FINAL"),
                       dict(known_at=c, slot="QB1", gsis_id="Q_AT_CUTOFF"), dict(known_at=c + H, slot="QB1", gsis_id="Q_AFTER")])
    set_validation(dcfg, True)
    p = PregameData(pg.cfg, dcfg)
    for snapshot, expect_at, expect_id in (("early", s_early, "Q_EARLY"), ("final", s_final, "Q_FINAL")):
        st, rows = p.depth_asof(snapshot)
        s = st.set_index(["game_id", "team"])
        assert s.loc[(g, "KC"), "availability"] == AVAILABLE
        assert set(rows.known_at) == {expect_at} and rows.gsis_id.tolist() == [expect_id]
        # DET has no snapshots: unavailable with a reason, never an empty-but-"available" chart
        assert s.loc[(g, "DET"), "availability"] == UNAVAILABLE and "no snapshot" in s.loc[(g, "DET"), "reason"]


def test_snapshot_exactly_at_the_cutoff_is_not_used(world, dcfg):
    pg, _ = world
    g = "2025_01_DET_KC"
    c = pg.cutoffs("final").set_index("game_id").loc[g, "cutoff_utc"]
    depth_frame(dcfg, [dict(known_at=c, gsis_id="Q_AT_CUTOFF")])
    set_validation(dcfg, True)
    st, rows = PregameData(pg.cfg, dcfg).depth_asof("final")
    assert rows.empty and st.set_index(["game_id", "team"]).loc[(g, "KC"), "availability"] == UNAVAILABLE


def test_weekly_rows_stored_next_to_validated_2025_rows_never_come_back(world, dcfg):
    pg, _ = world
    g = "2025_01_DET_KC"
    c = pg.cutoffs("final").set_index("game_id").loc[g, "cutoff_utc"]
    weekly = dict(regime="weekly_2001_2024", season=2023, team="KC", week=1, known_at=None, known_at_basis="none",
                  timing_quality="untimed_weekly", gsis_id="W_WEEKLY")
    depth_frame(dcfg, [weekly, dict(known_at=c - H, gsis_id="Q_FINAL")])
    set_validation(dcfg, True)
    for snapshot in ("early", "final"):
        _, rows = PregameData(pg.cfg, dcfg).depth_asof(snapshot)
        assert "W_WEEKLY" not in set(rows.gsis_id) and set(rows.regime) <= {"timestamped_2025plus"}
