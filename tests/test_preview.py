"""The read-only preview: it shows the ledger path's numbers, flags stale data, refuses what it cannot serve, and writes nothing."""
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.settings import load_data_cfg
from nflpred.features import pit
from nflpred.features import provenance as prov
from nflpred.features.config import load_phase2_config
from nflpred.predictions import engine as E
from nflpred.serving import preview as pv
from nflpred.serving.extract import build_extracts
from test_phase2_pit import league
from test_phase3_artifact import fit, synth
from test_phase3_pit import as_of_mid, truncate_at


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def art():
    return fit(synth(), target=2023)                       # serves season 2023, the synthetic league's second season


@pytest.fixture(scope="module")
def dg(cfg, tmp_path_factory):
    return league(cfg, tmp_path_factory.mktemp("lg"))


def rows_at(cfg, art, dg, now, **kw):
    return pv.preview_rows(cfg, art, truncate_at(dg, now), None, now=now, **kw)


def mid(dg, week=5):
    return as_of_mid(dg, week) + pd.Timedelta(minutes=1)     # just after the week's first final cutoff, before its kickoffs


def test_the_default_is_the_next_week_only_and_all_shows_every_remaining_game(cfg, art, dg):
    now = mid(dg)
    week = rows_at(cfg, art, dg, now)
    assert week and {(r["season"], r["week"]) for r in week} == {(2023, 5)}
    every = rows_at(cfg, art, dg, now, all_weeks=True)
    assert len(every) == int((pd.to_datetime(dg["kickoff_utc"], utc=True) > now).sum()) > len(week)
    assert [r["kickoff_utc"] for r in every] == sorted(r["kickoff_utc"] for r in every)
    only7 = rows_at(cfg, art, dg, now, week=7)
    assert only7 and {r["week"] for r in only7} == {7}


def test_the_numbers_are_the_ledger_path_numbers_for_the_same_tables_and_instant(cfg, art, dg):
    now = mid(dg)
    d = truncate_at(dg, now)
    ctx = pit.make_asof_context(d, now, load_phase2_config(), cfg.asof)
    ex = build_extracts(ctx, art.features, prov.schedule_witness(d, None, list(ctx.targets["game_id"])))
    for r in pv.preview_rows(cfg, art, d, None, now=now):
        raw, _ = E.predict_from_extract(art, ex[r["game_id"]])
        assert r["status"] == "ok"
        assert r["p_home_win"] == raw.p_home_win and r["margin_home"] == raw.margin_mean and r["margin_sd"] == raw.margin_sd
        assert r["pick"] == (r["home"] if raw.p_home_win >= 0.5 else r["away"])
        assert r["pick_probability"] == pytest.approx(max(raw.p_home_win, 1 - raw.p_home_win))


def test_a_finished_game_with_no_result_marks_both_its_teams_stale(cfg, art, dg):
    now = mid(dg, 6)
    clean = rows_at(cfg, art, dg, now)
    assert not any(r["missing_results"]["home"] or r["missing_results"]["away"] for r in clean)          # negative control
    d = truncate_at(dg, now)
    lost = d[(d["season"] == 2023) & (d["week"] == 5)].iloc[0]
    d.loc[d["game_id"] == lost["game_id"], ["home_score", "away_score"]] = pd.NA
    d.loc[d["game_id"] == lost["game_id"], "is_played"] = False
    assert pv.missing_results(d, now)["game_id"].tolist() == [lost["game_id"]]
    rows = pv.preview_rows(cfg, art, d, None, now=now)
    teams = {lost["home_team"], lost["away_team"]}
    hit = [r for r in rows if {r["home"], r["away"]} & teams]
    assert hit
    for r in hit:
        assert r["missing_results"]["home"] == int(r["home"] in teams) and r["missing_results"]["away"] == int(r["away"] in teams)
    assert "STALE" in pv.render(hit, model_id="m", model_name="B0", as_of=now, warnings=[])
    for r in rows:
        if not {r["home"], r["away"]} & teams:
            assert r["missing_results"] == {"home": 0, "away": 0}


def test_a_game_that_just_kicked_off_is_not_called_missing(cfg, dg):
    d = truncate_at(dg, mid(dg))
    ko = pd.Timestamp(d.loc[(d["season"] == 2023) & (d["week"] == 5), "kickoff_utc"].min())
    assert pv.missing_results(d, ko + pd.Timedelta(hours=1)).empty
    assert not pv.missing_results(d, ko + pv.FINISHED_AFTER + pd.Timedelta(minutes=1)).empty


def test_games_without_history_are_withheld_and_say_why(cfg, art, dg):
    now = mid(dg)
    d = truncate_at(dg, now)
    newcomer = d[(d["season"] == 2023) & (d["week"] == 5)].iloc[0]["game_id"]
    d.loc[d["game_id"] == newcomer, "home_team"] = "XYZ"                     # a team with no earlier game: its rating would be a made-up default
    rows = pv.preview_rows(cfg, art, d, None, now=now)
    bad = [r for r in rows if r["game_id"] == newcomer]
    assert bad and bad[0]["status"] == "withheld" and "UnseenTeamError" in bad[0]["why"]
    assert bad[0]["p_home_win"] is None and bad[0]["pick"] is None
    assert all(r["status"] == "ok" for r in rows if r["game_id"] != newcomer)       # negative control
    assert "withheld: UnseenTeamError" in pv.render(bad, model_id="m", model_name="B0", as_of=now, warnings=[])


def test_a_model_fitted_for_another_season_is_refused(cfg, dg):
    with pytest.raises(pv.PreviewError, match="season 2022, not \\[2023\\]"):
        rows_at(cfg, fit(synth(), target=2022), dg, mid(dg))


def test_asking_for_a_finished_week_or_an_empty_schedule_is_an_error(cfg, art, dg):
    with pytest.raises(pv.PreviewError, match="no upcoming game matches"):
        rows_at(cfg, art, dg, mid(dg), week=2)
    last = pd.Timestamp(dg["kickoff_utc"].max()) + pd.Timedelta(days=30)
    with pytest.raises(pv.PreviewError, match="no upcoming games"):
        rows_at(cfg, art, dg, last)


def test_it_flags_a_wrong_looking_kickoff_and_a_neutral_game_at_a_home_stadium(cfg, art, dg):
    now = mid(dg)
    d = truncate_at(dg, now)
    games = d[(d["season"] == 2023) & (d["week"] == 6)]["game_id"].tolist()
    early, neutral = games[0], games[1]
    d.loc[d["game_id"] == early, "kickoff_utc"] = pd.Timestamp(d.loc[d["game_id"] == early, "kickoff_utc"].iloc[0]) - pd.Timedelta(hours=4)   # 09:00 ET
    d.loc[d["game_id"] == neutral, "neutral_site"] = True
    rows = {r["game_id"]: r for r in pv.preview_rows(cfg, art, d, None, now=now, week=6)}
    assert not rows[early]["kickoff_plausible"] and rows[neutral]["kickoff_plausible"]
    assert rows[neutral]["neutral_at_home_of"] == [rows[neutral]["home"]] and rows[early]["neutral_at_home_of"] == []
    assert not rows[early]["kickoff_listed_late"]                    # early is only a prompt to check; it does not block official status
    text = pv.render(list(rows.values()), model_id="m", model_name="B0", as_of=now, warnings=[])
    assert "CHECK: kickoff time or venue looks wrong" in text and f"it is {rows[neutral]['home']}'s own stadium" in text
    assert all(r["kickoff_plausible"] and not r["neutral_at_home_of"] for g, r in rows.items() if g not in (early, neutral))


def test_the_table_always_says_it_records_nothing_and_shows_warnings(cfg, art, dg):
    now = mid(dg)
    text = pv.render(rows_at(cfg, art, dg, now), model_id="mdl-x", model_name="B0", as_of=now, warnings=["the last data validation FAILED"])
    assert "PREVIEW ONLY: not recorded" in text and "WARNING: the last data validation FAILED" in text
    assert "mdl-x" in text and "2023 week 5" in text


def _state(*roots: Path) -> dict:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for r in roots if r.exists() for p in sorted(r.rglob("*")) if p.is_file()}


REAL = load_data_cfg(load_config())


@pytest.mark.data
@pytest.mark.skipif(not (REAL.core_dir / "dim_game.csv.gz").exists(), reason="Phase 1 data not built")
def test_the_cli_command_changes_no_file(capsys):
    from nflpred.cli import main
    cfg = load_config()
    before = _state(cfg.paths.experiments, REAL.core_dir)
    code = main(["predict", "preview"])
    out = capsys.readouterr().out
    assert code in (0, 1)                                   # 1 once the season this model serves is over
    assert "PREVIEW ONLY" in out or code == 1
    assert _state(cfg.paths.experiments, REAL.core_dir) == before


# ------------------------------------------------------------------ fitting next season's model
def test_fit_live_refuses_until_the_previous_season_is_complete():
    from nflpred.cli_phase3 import season_not_finished
    d = pd.DataFrame({"season": [2025, 2025, 2026], "game_type": ["REG", "SB", "REG"], "home_score": [20.0, 27.0, 13.0]})
    assert season_not_finished(d, 2025) is None
    assert "no Super Bowl result" in season_not_finished(d, 2026)                       # playoffs not yet listed
    d = pd.concat([d, pd.DataFrame({"season": [2026], "game_type": ["SB"], "home_score": [float("nan")]})])
    assert season_not_finished(d, 2026) is not None                                      # listed, not yet played


def test_fit_live_refuses_when_a_result_is_newer_than_the_horizon(monkeypatch, capsys):
    from types import SimpleNamespace

    from nflpred import cli_phase3
    from nflpred.data.asof import LeakageError
    from nflpred.serving import runner

    done = pd.DataFrame({"season": [2025], "game_type": ["SB"], "home_score": [21.0]})
    monkeypatch.setattr(cli_phase3, "_setup", lambda a, cfg: (None, SimpleNamespace(dim_game=done), None, None))
    monkeypatch.setattr(runner, "code_commit", lambda cfg, require_clean: "abc")

    def too_new(*args, **kwargs):
        raise LeakageError("a training row's result was known at X, not strictly before as_of Y")

    monkeypatch.setattr(runner, "fit_live_artifact", too_new)
    a = SimpleNamespace(target_season=2026, model="B0", dry_run=True)
    assert cli_phase3.cmd_fit_live(a, None) == 1
    out = capsys.readouterr().out
    assert out.startswith("refused:") and "data update" in out

