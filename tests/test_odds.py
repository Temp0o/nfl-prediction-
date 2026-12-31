"""Fresh bookmaker lines: invented answers only, never the network; the key never gets out; without a fresh line everything is as before."""
import io
import json
import socket
import traceback
import urllib.error
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from nflpred.combined import live as C
from nflpred.config import load_config
from nflpred.live import run
from nflpred.market import live as M
from nflpred.market import odds as O
from nflpred.ui import page
from test_ui import cap, game

NOW = datetime(2026, 12, 31, 12, tzinfo=timezone.utc)
KICK = datetime(2027, 1, 3, 18, tzinfo=timezone.utc)
KEY = "SECRETKEY0123456789"
NAMES = {"Miami Dolphins": "MIA", "Buffalo Bills": "BUF", "New York Jets": "NYJ"}
SCHEDULE = [{"game_id": "g", "home": "MIA", "away": "BUF", "kickoff": KICK}]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried to use the network")
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.delenv(O.KEY_VAR, raising=False)


def book(i, home=-200, away=170, point=-4.5, age=timedelta(hours=1), names=("Miami Dolphins", "Buffalo Bills")):
    at = O.stamp(NOW - age)
    h, a = names
    return {"key": f"b{i}", "last_update": at, "markets": [{"key": "h2h", "last_update": at, "outcomes": [{"name": h, "price": home}, {"name": a, "price": away}]},
                                                           {"key": "spreads", "last_update": at, "outcomes": [{"name": h, "price": -110, "point": point}, {"name": a, "price": -110, "point": -point}]}]}


def event(books=None, home="Miami Dolphins", away="Buffalo Bills", start=KICK):
    return {"id": "e", "commence_time": O.stamp(start), "home_team": home, "away_team": away, "bookmakers": [book(i) for i in range(3)] if books is None else books}


def match(*events, now=NOW, schedule=SCHEDULE):
    return O.match(list(events), schedule, NAMES, now)


def test_the_median_with_each_margin_removed_and_the_spread_in_the_projects_sign():
    books = [book(0, -200, 170, -4.5), book(1, -110, -110, -1.0), book(2, -300, 250, -6.0)]
    found, dropped = match(event(books))
    g = found["g"]
    p = lambda h, a: O.implied(h) / (O.implied(h) + O.implied(a))  # noqa: E731
    assert not dropped and g["bookmakers"] == 3 and g["p_home_win"] == round(p(-200, 170), 6) and (g["p_low"], g["p_high"]) == (0.5, round(p(-300, 250), 6))
    assert g["margin_home"] == 4.5 and g["p_home_win"] > 0.5                        # the home favourite: -4.5 at the bookmaker, +4.5 here
    assert g["fetched_at_utc"] == O.stamp(NOW) and g["last_update_utc"] == O.stamp(NOW - timedelta(hours=1))


def test_swapped_home_and_away_is_read_from_the_schedules_side():
    books = [book(i, names=("Buffalo Bills", "Miami Dolphins")) for i in range(3)]                       # the feed calls Buffalo the home side and favourite
    swapped = match(event(books, home="Buffalo Bills", away="Miami Dolphins"))[0]["g"]
    assert swapped["p_home_win"] < 0.5 and swapped["margin_home"] == -4.5


@pytest.mark.parametrize("books", [[book(0), book(1)], [book(i, age=timedelta(hours=25)) for i in range(3)], [book(0), book(1), book(2, home=50)], [book(0), book(1), book(1)],
                                   [book(0), book(1), book(2, home=-400, away=-400)]])
def test_too_few_fresh_and_possible_bookmakers_gives_nothing(books):
    found, dropped = match(event(books))
    assert not found and "fewer than 3" in dropped[0]


def test_started_unknown_doubled_and_far_games_are_never_guessed():
    assert match(event(start=NOW - timedelta(minutes=1)), schedule=[SCHEDULE[0] | {"kickoff": NOW - timedelta(minutes=1)}]) == ({}, [])
    assert match(event(), now=KICK) == ({}, [])
    for e, why in ((event(home="Miami Sharks"), "name not known"), (event(start=KICK + timedelta(hours=37)), "not in the schedule")):
        found, dropped = match(e)
        assert not found and why in dropped[0]
    assert "listed twice" in match(event(), event())[1][0]
    assert "two games" in match(event(), schedule=SCHEDULE + [SCHEDULE[0] | {"game_id": "h"}])[1][0]


def update(path, get, now=NOW, schedule=SCHEDULE):
    return O.update(path, KEY, schedule, NAMES, now, get)


def test_only_derived_values_are_saved_and_a_bad_answer_replaces_nothing(tmp_path):
    path = tmp_path / "odds.json"
    update(path, lambda k: ([event()], 480))
    good = json.loads(path.read_text())
    assert good["requests_remaining"] == 480 and KEY not in path.read_text() and "outcomes" not in path.read_text() and "b0" not in path.read_text()
    update(path, lambda k: ([event([book(0)]), {"junk": 1}, 7], 478))
    assert json.loads(path.read_text())["games"] == good["games"]

    def fail(k):
        raise O.OddsError("the key was refused (401)")
    with pytest.raises(O.OddsError):
        update(path, fail)
    assert json.loads(path.read_text())["games"] == good["games"] and list(tmp_path.iterdir()) == [path]


def test_no_request_without_a_game_in_8_days_or_with_under_20_credits(tmp_path):
    path, asked = tmp_path / "odds.json", []

    def get(k):
        asked.append(k)
        return [], 19
    assert "8 days" in update(path, get, now=KICK - timedelta(days=9)) and not asked
    update(path, get)
    assert "19 credits" in update(path, get) and len(asked) == 1
    later = datetime(2027, 1, 1, 12, tzinfo=timezone.utc)                          # a new month: the count has started again
    update(path, get, now=later)
    assert len(asked) == 2


def test_no_key_does_nothing(tmp_path, capsys):
    assert O.main(2026, get=lambda k: pytest.fail("asked without a key")) == 0 and capsys.readouterr().out.strip() == "odds: no key"


@pytest.fixture()
def one_game(monkeypatch, tmp_path):
    """`main` on an invented schedule, so that it goes on asking whatever the real season has played."""
    tables = {"dim_team": pd.DataFrame({"team_name": ["Miami Dolphins", "Buffalo Bills"], "team": ["MIA", "BUF"]}),
              "dim_game": pd.DataFrame([{"game_id": "g", "season": 2026, "is_played": False, "home_team": "MIA", "away_team": "BUF", "kickoff_utc": KICK}])}
    monkeypatch.setattr(O, "load_config", lambda: None)
    monkeypatch.setattr(O, "load_data_cfg", lambda cfg: None)
    monkeypatch.setattr(O, "PregameData", lambda cfg, dcfg: type("T", (), {"table": lambda self, name: tables[name]})())
    monkeypatch.setattr(O, "path_of", lambda cfg, season: tmp_path / "odds.json")


def test_what_is_left_out_is_named_on_the_line_the_runner_logs(tmp_path):
    line = update(tmp_path / "odds.json", lambda k: ([event(), event(home="Miami\nSharks")], 480))
    assert "\n" not in line and line.startswith("odds: 1 games priced, 480 credits left") and "Miami Sharks: team name not known" in line


def http_error(code):
    def opener(url):
        assert KEY in url
        raise urllib.error.HTTPError(url, code, f"refused {url}", {"x-requests-remaining": "0"}, io.BytesIO(url.encode()))
    return opener


def timeout(url):
    raise TimeoutError(f"timed out: {url}")


class Answer(io.BytesIO):
    headers = {"x-requests-remaining": "7"}


@pytest.mark.parametrize("opener", [http_error(401), http_error(429), http_error(302), timeout, lambda url: Answer(url.encode()), lambda url: Answer(json.dumps({"message": url}).encode())])
def test_the_key_never_gets_out(monkeypatch, tmp_path, capsys, one_game, opener):
    asked = []
    monkeypatch.setattr(O, "_open", lambda url: asked.append(url) or opener(url))
    with pytest.raises(O.OddsError) as err:
        O.fetch(KEY)
    assert KEY not in "".join(traceback.format_exception(err.value)) and err.value.__context__ is None and err.value.__cause__ is None
    monkeypatch.setenv(O.KEY_VAR, KEY)
    assert O.main(2026, now=NOW, get=O.fetch) == 1 and len(asked) == 2
    out = capsys.readouterr()
    assert KEY not in out.out + out.err and out.out.startswith("odds: ") and all(KEY not in f.read_text() for f in tmp_path.iterdir())


def test_even_an_unexpected_error_is_not_echoed(monkeypatch, capsys, one_game):
    asked = []

    def broken(k):
        asked.append(k)
        raise RuntimeError(f"address was ...apiKey={k}")
    monkeypatch.setenv(O.KEY_VAR, KEY)
    assert O.main(2026, now=NOW, get=broken) == 1 and asked == [KEY] and KEY not in "".join(capsys.readouterr())


def test_the_runner_gives_the_key_to_the_odds_step_only(monkeypatch, tmp_path):
    monkeypatch.setenv(O.KEY_VAR, KEY)
    code = ["-c", "import os; print(os.environ.get('ODDS_API_KEY', 'none'))"]
    assert run.shell("odds", code, tmp_path, []).strip() == KEY and run.shell("page", code, tmp_path, []).strip() == "none"


def test_market_2_when_fresh_else_market_1_and_old_files_stay(tmp_path, monkeypatch):
    cfg, books = load_config(), tmp_path / "odds.json"
    monkeypatch.setattr(M, "record_dir", lambda cfg: tmp_path / "b")
    monkeypatch.setattr(O, "path_of", lambda cfg, season: books)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    first = M.capture(cfg, 2026, now)
    if first is None:
        pytest.skip("the data holds no coming game with a line")
    old = first.read_text()
    a = json.loads(old)
    gid, kick = a["games"][0]["game_id"], a["games"][0]["kickoff_utc"]
    assert a["model"] == "market-1" and all("model" not in g for g in a["games"])

    def save(at, p=0.61):
        entry = {"p_home_win": p, "margin_home": 2.5, "bookmakers": 5, "p_low": 0.6, "p_high": 0.63, "last_update_utc": O.stamp(at), "fetched_at_utc": O.stamp(at), "kickoff_utc": kick}
        books.write_text(json.dumps({"games": {gid: entry}}))

    save(now - timedelta(hours=37))
    assert M.capture(cfg, 2026, now + timedelta(seconds=1)) is None                  # too old: nothing changes
    books.write_text("not json")
    assert M.capture(cfg, 2026, now + timedelta(seconds=2)) is None
    save(now)
    second = M.capture(cfg, 2026, now + timedelta(seconds=3))
    body = json.loads(second.read_text())
    g = {x["game_id"]: x for x in body["games"]}[gid]
    assert body["model"] == g["model"] == "market-2" and g["basis"] == "median of 5 bookmakers" and (g["p_home_win"], g["margin_home"], g["bookmakers"]) == (0.61, 2.5, 5)
    assert first.read_text() == old and sum("model" in x for x in body["games"]) == 1
    save(now + timedelta(seconds=4))                                                 # read again, nothing moved
    assert M.capture(cfg, 2026, now + timedelta(seconds=5)) is None

    rec = M.of_record(M.load(tmp_path / "b"))
    assert rec[gid]["model"] == "market-2" and rec[gid]["lines_fetched_at_utc"] == O.stamp(now)
    assert {r["model"] for k, r in rec.items() if k != gid} <= {"market-1"}
    football = {k: {"kickoff_utc": r["kickoff_utc"], "home": r["home"], "away": r["away"], "week": r["week"], "file": "f", "p_home_win": {"QB2": 0.5}} for k, r in rec.items()}
    rows = {r["game_id"]: r for r in C.combine(football, rec, now)}
    assert rows[gid]["model"] == "combined-2" and all("model" not in r for k, r in rows.items() if k != gid) and C.FOOTBALL_SHARE == 0.1
    monkeypatch.setattr(C, "record_dir", lambda cfg: tmp_path / "c")
    monkeypatch.setattr(C.forward, "of_record", lambda x: football)
    saved = C.capture(cfg, 2026, now + timedelta(seconds=6))
    assert json.loads(saved.read_text())["model"] == "combined-2" and C.of_record(C.load(tmp_path / "c"))[gid]["model"] == "combined-2"


def test_an_entry_older_than_the_nflverse_line_or_from_after_kickoff_is_not_used():
    e = {"p_home_win": 0.6, "margin_home": None, "bookmakers": 3, "p_low": 0.6, "p_high": 0.6, "last_update_utc": O.stamp(NOW), "fetched_at_utc": O.stamp(NOW)}
    assert M.fresh(e, KICK, NOW, O.stamp(NOW - timedelta(hours=1)))["model"] == "market-2"
    old = e | {"fetched_at_utc": O.stamp(NOW - timedelta(hours=11))}                              # a failed fetch right before a game must not bring back the source file's older line
    assert M.fresh(old, KICK, NOW, O.stamp(NOW))["model"] == "market-2"
    old = e | {"fetched_at_utc": O.stamp(NOW - timedelta(hours=13))}
    assert M.fresh(old, KICK, NOW, O.stamp(NOW)) is None and M.fresh(old, KICK, NOW, O.stamp(NOW - timedelta(hours=14)))["model"] == "market-2"
    assert M.fresh(e, NOW, NOW, None) is None and M.fresh(e | {"p_home_win": 1.2}, KICK, NOW, None) is None and M.fresh(None, KICK, NOW, None) is None


@pytest.mark.parametrize("margin", [2.5, None])
def test_the_page_is_built_from_the_new_versions(margin):
    gid, kick = "2026_17_BAL_CIN", "2027-01-01T01:15:00Z"
    old = {"game_id": gid, "kickoff_utc": kick, "home": "CIN", "away": "BAL", "p_home_win": 0.4, "margin_home": -2.0, "basis": "moneylines", "total_line": 44.0}
    entry = {"p_home_win": 0.6, "margin_home": margin, "bookmakers": 5, "p_low": 0.6, "p_high": 0.6, "last_update_utc": O.stamp(NOW), "fetched_at_utc": O.stamp(NOW)}
    new = old | M.fresh(entry, O.when(kick), NOW, None)
    assert new["total_line"] == (None if margin is None else 44.0)                   # no spread: no expected score either
    f = lambda at, model, g: {"schema": 1, "model": model, "season": 2026, "week": 17, "file": at, "captured_at_utc": at, "lines_fetched_at_utc": at, "games": [g]}  # noqa: E731
    lines = [f("2026-12-31T10:00:00+00:00", "market-1", old), f("2026-12-31T11:00:00+00:00", "market-2", new)]
    both = [f("2026-12-31T11:00:00+00:00", "combined-2", {"game_id": gid, "kickoff_utc": kick, "p_home_win": 0.58, "model": "combined-2"})]
    data = page.payload(load_config(), [cap("2026-12-30T10:00:00+00:00", [game()], "a")], {}, {}, {}, NOW, lines, both)
    shown = data["weeks"][0]["games"][0]
    assert (data["line_model"], data["both_model"]) == ("market-2", "combined-2") and shown["line"]["p_home_win"] == 0.6 and shown["line"]["margin_home"] == margin
    assert "market-2" in page.render(data)
