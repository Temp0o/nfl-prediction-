"""The unattended routine: missing information is never "healthy", the injury record only grows, a failure stops the run and is shown, nothing old is replaced."""
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.live import availability as A
from nflpred.live import extra, run, state
from nflpred.ui import forward

UTC = timezone.utc
SUNDAY = datetime(2027, 1, 3, 18, tzinfo=UTC)          # 1 pm Eastern


# ------------------------------------------------------------------ the five states
def test_reports_are_due_on_the_leagues_days_at_4_pm_eastern():
    due = {"Sunday": SUNDAY, "Monday": datetime(2027, 1, 5, 1, 15, tzinfo=UTC), "Thursday": datetime(2027, 1, 1, 1, 15, tzinfo=UTC), "Saturday": datetime(2027, 1, 2, 21, 30, tzinfo=UTC)}
    got = {k: A.final_report_due(v) for k, v in due.items()}
    assert [(k, f"{v:%a %H:%M}") for k, v in got.items()] == [("Sunday", "Fri 16:00"), ("Monday", "Sat 16:00"), ("Thursday", "Wed 16:00"), ("Saturday", "Thu 16:00")]
    assert got["Sunday"].astimezone(UTC).hour == 21     # winter time


def test_a_blank_status_is_unknown_until_the_final_report_and_missing_is_never_healthy():
    due = A.final_report_due(SUNDAY)
    before, after = due - timedelta(hours=1), due + timedelta(hours=9)
    assert not A.is_final(SUNDAY, before) and A.is_final(SUNDAY, after)
    assert not A.is_final(SUNDAY, None) and not A.is_final(SUNDAY, pd.NaT)
    assert A.state(None, "ACT", False)[0] == A.UNKNOWN and A.state(None, None, False)[0] == A.UNKNOWN
    assert A.state(None, "ACT", True)[0] == A.EXPECTED


@pytest.mark.parametrize("report,roster,want", [("OUT", "ACT", A.OUT), ("DOUBTFUL", None, A.LIKELY_OUT), ("QUESTIONABLE", "ACT", A.QUESTIONABLE), (None, "RES", A.OUT), ("QUESTIONABLE", "SUS", A.OUT)])
def test_official_statuses_map_to_the_plain_states(report, roster, want):
    assert A.state(report, roster, False)[0] == want and A.state(report, roster, True)[0] == want


# ------------------------------------------------------------------ the injury record
def dirs(tmp_path):
    cfg = SimpleNamespace(paths=SimpleNamespace(root=tmp_path))
    raw = tmp_path / "data" / "raw"
    return cfg, SimpleNamespace(raw_dir=raw, ledger_dir=raw / "_first_seen")


def put(dcfg, csv="a\n1\n", ledger='{"n":1}\n'):
    for p, t in ((dcfg.raw_dir / "injuries" / "injuries_2026.csv", csv), (dcfg.raw_dir / "injuries" / "injuries_2026.csv.meta.json", '{"etag":"x"}'), (dcfg.ledger_dir / state.LEDGER, ledger)):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(t)


def test_the_injury_record_survives_an_empty_machine_and_only_grows(tmp_path):
    cfg, d = dirs(tmp_path)
    put(d)
    assert state.save(cfg, d, 2026) == "kept"
    import shutil
    shutil.rmtree(d.raw_dir)
    assert state.restore(cfg, d, 2026) == "restored"
    assert (d.ledger_dir / state.LEDGER).read_text() == '{"n":1}\n' and (d.raw_dir / "injuries" / "injuries_2026.csv").read_text() == "a\n1\n"
    with open(d.ledger_dir / state.LEDGER, "a") as fh:
        fh.write('{"n":2}\n')
    assert state.restore(cfg, d, 2026) == "the data folder already has this record"            # a longer local record is not cut back
    assert (d.ledger_dir / state.LEDGER).read_text().count("\n") == 2
    assert state.save(cfg, d, 2026) == "kept"
    (d.ledger_dir / state.LEDGER).write_text('{"n":9}\n')
    with pytest.raises(ValueError, match="no longer continues"):
        state.save(cfg, d, 2026)
    with pytest.raises(ValueError, match="disagree"):
        state.restore(cfg, d, 2026)


def test_a_new_season_starts_without_a_record(tmp_path):
    cfg, d = dirs(tmp_path)
    assert state.restore(cfg, d, 2027) == "nothing kept yet" and state.save(cfg, d, 2027) == "no injury file to keep"


def test_the_record_carries_over_into_a_new_season_and_its_first_file_gets_times(tmp_path):
    """On a machine that starts empty: the old record comes back without the new season's file, and rows of the first new file are first seen now, because we had looked and found none."""
    import shutil
    from nflpred.data import ledger
    cfg, d = dirs(tmp_path)
    head = "season,week,team,gsis_id,report_status\n"
    put(d, csv=head + "2026,18,KC,1,Out\n")
    state.save(cfg, d, 2026)
    raw = d.raw_dir / "injuries" / "injuries_2027.csv"

    shutil.rmtree(d.raw_dir)                                                                        # summer 2027: the source has no file yet
    state.restore(cfg, d, 2027)
    assert not raw.exists() and state.save(cfg, d, 2027, "2027-08-30T10:00:00Z") == "no injury file to keep"
    shutil.rmtree(d.raw_dir)                                                                        # again: a stand-in is put there and taken away before the tables are built
    state.restore(cfg, d, 2027)
    assert raw.read_text() == head
    state.save(cfg, d, 2027, "2027-09-06T10:00:00Z")
    assert not raw.exists()

    shutil.rmtree(d.raw_dir)                                                                        # September: the first file replaces the stand-in
    state.restore(cfg, d, 2027)
    old = raw.rename(raw.with_suffix(".old"))
    raw.write_text(head + "2027,1,KC,1,Questionable\n")
    raw.with_name("injuries_2027.csv.meta.json").write_text('{"fetch_kind": "refresh"}')
    rows = ledger.diff_injuries(old, raw, "2027-09-08T21:00:00Z", "x")
    assert [(x["first_seen_at"], x["row"]["report_status"]) for x in rows] == [("2027-09-08T21:00:00Z", "Questionable")]
    with open(d.ledger_dir / state.LEDGER, "a") as fh:
        fh.write(json.dumps(rows[0]) + "\n")
    assert state.save(cfg, d, 2027) == "kept"
    shutil.rmtree(d.raw_dir)
    assert state.restore(cfg, d, 2027) == "restored" and (d.ledger_dir / state.LEDGER).read_text().startswith('{"n":1}\n') and "Questionable" in raw.read_text()
    assert not list((state.folder(cfg) / "injuries").glob("*.absent.json"))


# ------------------------------------------------------------------ extra sources
def test_only_the_latest_espn_snapshot_counts_and_an_unknown_team_is_refused():
    d = pd.DataFrame({"as_of_date": ["2026-12-29", "2026-12-30", "2026-12-30"], "team_display_name": ["Houston Texans"] * 3, "athlete_display_name": ["C.J. Stroud", "C.J. Stroud", "Will Anderson Jr."],
                      "status": ["Out", "Questionable", "Out"]})
    e = extra.latest_espn(d, {"Houston Texans": "HOU"})
    assert e["as_of"] == "2026-12-30" and e["by_player"] == {("HOU", extra.name_key("CJ Stroud")): "Questionable", ("HOU", extra.name_key("Will Anderson")): "Out"}
    with pytest.raises(ValueError, match="cannot match"):
        extra.latest_espn(d, {"Dallas Cowboys": "DAL"})


def test_roster_changes_are_logged_once_and_never_rewritten(tmp_path, monkeypatch):
    cfg, d = dirs(tmp_path)
    rows = [["17", "KC", "QB", "A B", "00-1", "ACT", "A01"], ["17", "KC", "WR", "C D", "00-2", "ACT", "A01"]]

    def serve(rows):
        p = tmp_path / "r.csv"
        pd.DataFrame(rows, columns=["week", "team", "position", "full_name", "gsis_id", "status", "status_description_abbr"]).to_csv(p, index=False)
        monkeypatch.setattr(extra, "fetch", lambda url, dcfg: (p, "2026-12-30T17:04:11Z"))
    serve(rows)
    assert extra.rosters(cfg, d, 2026)["changes"] == 0
    log = state.folder(cfg) / "roster_changes_2026.jsonl"
    first = log.read_text()
    assert extra.rosters(cfg, d, 2026)["changes"] == 0 and log.read_text() == first
    serve([rows[0][:5] + ["RES", "R01"]])
    r = extra.rosters(cfg, d, 2026)
    new = [json.loads(x) for x in log.read_text()[len(first):].splitlines()]
    assert r["changes"] == 2 and log.read_text().startswith(first) and [(x["id"], x["status"]) for x in new] == [("00-1", "RES"), ("00-2", "GONE")]


# ------------------------------------------------------------------ what counts as a change
def file(p=0.6, qb="A B", inj=(), kick="2027-01-03T18:00:00Z"):
    side = lambda q: {"quarterback": {"name": q, "injury_status": "not_listed"}, "injuries": {"known": True, "final": False, "players": list(inj)}}  # noqa: E731
    return {"games": [{"game_id": "2026_17_KC_LAC", "home": "LAC", "away": "KC", "kickoff_utc": kick, "p_home_win": {"QB2": p, "B0": 0.55}, "teams": {"home": side(qb), "away": side("Z")}}]}


def test_changes_are_named_and_no_change_is_no_new_file():
    assert forward.differences(None, file()) == ["first forecast for this week"]
    assert forward.differences(file(), file()) == [] and forward.differences(file(), file(p=0.6002)) == []
    assert forward.differences(file(), file(p=0.62)) == ["KC at LAC: probability 60.0% to 62.0% for LAC"]
    assert "KC at LAC: LAC quarterback A B to C D" in forward.differences(file(), file(qb="C D"))
    assert forward.differences(file(), file(kick="2027-01-03T21:25:00Z")) == ["KC at LAC: kickoff moved"]
    assert forward.differences(file(), file(inj=[{"name": "X", "status": "Out", "state": A.OUT}])) == ["KC at LAC: LAC injury report", "KC at LAC: KC injury report"]


def test_stage_and_warnings_say_what_is_missing():
    k, H = pd.Timestamp("2027-01-03T18:00:00Z"), pd.Timedelta(hours=1)
    assert [forward.stage(k, (k - h * H).to_pydatetime()) for h in (100, 48, 3)] == ["early", "midweek", "final"]
    q = {"name": "A B", "started_last_game": True, "roster_status": "ACT", "second_source": None}
    g = {"home": "LAC", "away": "KC", "teams": {"home": {"quarterback": q, "injuries": {"known": True}}, "away": {"quarterback": q, "injuries": {"known": True}}}}
    assert forward.warnings(g) == []
    g["teams"]["away"] = {"quarterback": {**q, "started_last_game": False, "second_source": "Out"}, "injuries": {"known": False}}
    assert forward.warnings(g) == ["KC: no injury report for this week yet", "KC: A B did not start the last game", "KC: ESPN lists A B as out"]


def test_an_old_file_is_named():
    now = datetime(2026, 12, 31, 12, tzinfo=UTC)
    rows = [{"source": "injuries", "what": "injury reports", "updated_utc": u} for u in ("2026-12-30T17:01:15Z", "2026-12-29T17:01:15Z", None)]
    assert forward.old_sources(rows, now) == ["injury reports: the newest file is from 2026-12-29 17:01 UTC"]


# ------------------------------------------------------------------ the run itself
def test_a_repeated_trigger_is_skipped_but_not_after_a_failure():
    now = datetime(2026, 12, 31, 12, tzinfo=UTC)
    assert run.too_soon({"result": "ok", "finished_utc": "2026-12-31T11:55:00Z"}, now)
    assert not run.too_soon({"result": "ok", "finished_utc": "2026-12-31T11:40:00Z"}, now)
    assert not run.too_soon({"result": "failed", "finished_utc": "2026-12-31T11:59:00Z"}, now) and not run.too_soon({}, now)


def test_the_season_in_progress():
    assert [run.season_of(datetime(*d, tzinfo=UTC)) for d in ((2026, 9, 10), (2027, 1, 3), (2027, 2, 14), (2027, 3, 1))] == [2026, 2026, 2026, 2027]


@pytest.fixture()
def fake(tmp_path, monkeypatch):
    cfg = SimpleNamespace(paths=SimpleNamespace(root=tmp_path))
    d = dirs(tmp_path)[1]
    (tmp_path / "site").mkdir()
    (tmp_path / "site" / "index.html").write_text("last good page")
    monkeypatch.setattr(run, "load_data_cfg", lambda c: d)
    calls = []

    def shell(step, args, root, steps, tries=1, wait=0.0, until=None):
        calls.append(step)
        steps.append({"step": step, "ok": step != fake_state["fail"], "seconds": 0.0})
        if step == "page":
            (tmp_path / "site" / "index.html").write_text("new page")
        if step == fake_state["fail"]:
            raise run.StepFailed(step, "boom")
        return ""
    fake_state = {"fail": None}
    monkeypatch.setattr(run, "shell", shell)

    monkeypatch.setattr(run, "gather", lambda c, s, n: None)
    monkeypatch.setattr(run, "freshness", lambda c, e: {"sources": [{"source": "injuries"}], "last_result_utc": "2026-12-29T01:15:00Z"})

    def forecast(c, season, steps, notes, extras):
        calls.append("forecast")
        p = tmp_path / "experiments" / "forward" / "2026_w17_x.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
        return "ok", p.name, ["first forecast for this week"]
    monkeypatch.setattr(run, "forecast", forecast)
    return cfg, tmp_path, calls, fake_state


def test_a_failed_check_stops_everything_after_it_and_is_reported(fake):
    cfg, root, calls, st = fake
    ok = run.run(cfg, force=True)
    assert ok["result"] == "ok" and ok["last_good_utc"] and ok["failures_in_a_row"] == 0
    calls.clear()
    st["fail"] = "validate"
    bad = run.run(cfg, force=True)
    assert bad["result"] == "failed" and bad["failed_step"] == "validate" and "forecast" not in calls and "page" not in calls
    assert bad["last_good_utc"] == ok["last_good_utc"] and bad["failures_in_a_row"] == 1 and json.loads((root / "site" / "status.json").read_text()) == bad
    assert len((root / "experiments" / "live" / "runs_2026.jsonl").read_text().splitlines()) == 2


def test_a_page_that_fails_its_check_is_not_published_but_the_forecast_stays(fake):
    cfg, root, calls, st = fake
    st["fail"] = "check page"
    bad = run.run(cfg, force=True)
    assert bad["result"] == "failed" and (root / "site" / "index.html").read_text() == "last good page"
    assert (root / "experiments" / "forward" / "2026_w17_x.json").exists() and bad["saved_file"] == "2026_w17_x.json"


def test_betting_lines_that_cannot_be_saved_do_not_stop_the_football_forecast(fake):
    cfg, root, calls, st = fake
    st["fail"] = "betting lines"
    out = run.run(cfg, force=True)
    assert out["result"] == "ok" and out["saved_file"] and "page" in calls and any("betting lines" in n for n in out["notes"])


@pytest.mark.parametrize("step,word", [("odds", "fresh betting lines"), ("market forecasts", "market-informed"), ("combined forecasts", "combined"), ("weather", "weather")])
def test_extras_that_fail_are_named_and_do_not_stop_the_page(fake, step, word):
    cfg, root, calls, st = fake
    st["fail"] = step
    out = run.run(cfg, force=True)
    assert out["result"] == "ok" and "page" in calls and any(word in n for n in out["notes"])


def test_any_crash_is_reported_and_never_leaves_an_old_ok(fake, monkeypatch):
    cfg, root, calls, st = fake
    assert run.run(cfg, force=True)["result"] == "ok"

    def broken(*a):
        raise OSError("disk full")
    monkeypatch.setattr(run, "gather", broken)
    bad = run.run(cfg, force=True)
    assert bad["result"] == "failed" and "disk full" in bad["message"] and json.loads((root / "site" / "status.json").read_text())["result"] == "failed"


def test_a_command_that_hangs_is_stopped_and_a_late_run_starts_nothing_new(tmp_path, monkeypatch):
    import time
    monkeypatch.setattr(run, "STEP_SECONDS", 0.5)
    steps = []
    with pytest.raises(run.StepFailed, match="without finishing"):
        run.shell("slow", ["-c", "import time; time.sleep(30)"], tmp_path, steps)
    with pytest.raises(run.StepFailed, match="already taken too long"):
        run.shell("late", ["-c", "pass"], tmp_path, steps, tries=3, until=time.monotonic() - 1)
    assert [x["ok"] for x in steps] == [False, False]


def test_in_season_a_run_is_asked_for_every_half_hour_of_every_day():
    import re
    text = (load_config().paths.root / ".github" / "workflows" / "live.yml").read_text()
    crons = [c.split() for c in re.findall(r'cron: "([^"]+)"', text)]

    def has(field, v):
        return field == "*" or any(int(a.split("-")[0]) <= v <= int(a.split("-")[-1]) for a in field.split(","))
    (season,) = [c for c in crons if c[0] == "13,43"]
    assert season[1:3] == ["*", "*"] and season[4] == "*" and all(has(season[3], m) for m in (1, 2, 8, 9, 10, 11, 12))


def test_a_timed_run_does_work_only_when_there_is_something_to_do(tmp_path):
    import importlib.util
    import json
    root = load_config().paths.root
    spec = importlib.util.spec_from_file_location("run_due", root / "scripts" / "run_due.py")
    due = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(due)
    kick = datetime(2027, 1, 3, 18, 0, tzinfo=timezone.utc)
    (tmp_path / "site").mkdir()
    (tmp_path / "experiments" / "live").mkdir(parents=True)
    (tmp_path / "experiments" / "live" / "odds_2026.json").write_text(json.dumps({"games": {"g": {"kickoff_utc": "2027-01-03T18:00:00Z"}}}))

    def at(hours_from_kickoff, last):
        (tmp_path / "site" / "status.json").write_text(json.dumps({"finished_utc": (kick + timedelta(hours=last)).strftime("%Y-%m-%dT%H:%M:%SZ")}))
        return due.reason(tmp_path, kick + timedelta(hours=hours_from_kickoff))
    assert "kicks off" in at(-2.0, -4) and "kicks off" in at(-0.2, -1.2)                     # a game is close
    assert at(-2.0, -2.5) is None and at(-4, -6) is None and at(1, -0.5) is None             # just ran, too early, or being played
    assert "ended" in at(4, -0.5) and at(5, 4) is None                                       # fetch the result, once
    assert "8 hours" in at(-30, -39)
    (tmp_path / "site" / "status.json").write_text("{not json")
    assert due.reason(tmp_path, kick)
    assert due.kickoffs(root)                                                                # the real saved files are read


def test_the_workflow_skips_only_on_a_clear_no():
    text = (load_config().paths.root / ".github" / "workflows" / "live.yml").read_text()
    assert "needs: due" in text and "needs.due.outputs.run != 'false'" in text and 'if [ "$TRIGGER" != schedule ]' in text


def test_the_ages_shown_are_from_the_last_good_run(fake):
    cfg, root, calls, st = fake
    good = run.run(cfg, force=True)
    st["fail"] = "download"
    bad = run.run(cfg, force=True)
    assert good["sources"] == bad["sources"] == [{"source": "injuries"}] and bad["last_result_utc"] == "2026-12-29T01:15:00Z"


def test_an_unbelievable_forecast_is_never_written():
    g = {"game_id": "g", "kickoff_utc": "2027-01-03T18:00:00Z", "p_home_win": {"QB2": 0.6}, "margin_home": 3.0}
    body = {"captured_at_utc": "2026-12-31T00:00:00Z", "games": [g]}
    forward.check(body)
    for bad in ({"p_home_win": {"QB2": None}}, {"p_home_win": {"QB2": 0.999}}, {"margin_home": -6.0}, {"kickoff_utc": "2026-12-30T18:00:00Z"}):
        with pytest.raises(ValueError):
            forward.check({**body, "games": [{**g, **bad}]})
    with pytest.raises(ValueError, match="already kicked off"):
        forward.check(body, datetime(2027, 1, 3, 18, 0, 5, tzinfo=timezone.utc))                      # kickoff passed while the file was being made
    with pytest.raises(ValueError, match="twice"):
        forward.check({**body, "games": [g, g]})


def test_pyarrow_stays_out_of_the_routine():
    """With pyarrow installed pandas changes its text type and the frozen table builder fails (first run on GitHub, 2026-12-31)."""
    for f in ("requirements-live.txt", "requirements-lock.txt"):
        assert not any(x.lower().startswith("pyarrow") for x in (load_config().paths.root / f).read_text().splitlines())


# ------------------------------------------------------------------ what is in the repository
def test_the_kept_injury_record_is_well_formed():
    f = state.folder(load_config()) / "injuries"
    rows = [json.loads(x) for x in (f / state.LEDGER).read_text().splitlines()]
    assert rows and all(r["fetch_kind"] == "refresh" and r["first_seen_at"].endswith("Z") for r in rows)
    assert [r["first_seen_at"] for r in rows] == sorted(r["first_seen_at"] for r in rows)
