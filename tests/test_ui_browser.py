"""The page in a real browser: old information must never look current. Skipped where Node or Playwright is missing (the unattended routine does not need them)."""
import json
import re
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
READY = shutil.which("node") and subprocess.run(["node", "-e", "require('playwright')"], cwd=ROOT, capture_output=True).returncode == 0
pytestmark = pytest.mark.skipif(not READY, reason="needs Node with Playwright")


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture(scope="module")
def seen(tmp_path_factory):
    html = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    d = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1))
    built = datetime.fromisoformat(d["built_at_utc"].replace("Z", "+00:00")).astimezone(timezone.utc)
    now, H = built + timedelta(minutes=5), timedelta(hours=1)
    src = [{"source": "injuries", "what": "injury reports", "publisher": "nflverse", "updated_utc": iso(now - 5 * H), "checked_utc": iso(now)}]
    ok = {"result": "ok", "finished_utc": iso(built), "last_good_utc": iso(built), "sources": src, "last_result_utc": d["last_result_utc"], "notes": []}
    week = [{**g, "final": None, "kickoff_utc": iso(now + 50 * H)} for g in d["weeks"][-1]["games"]]
    week = [{**g, "line": {"p_home_win": 0.9 - 0.02 * i, "margin_home": 9.0, "basis": "moneylines", "captured_at_utc": iso(now), "lines_fetched_at_utc": iso(now), "total_line": 44.0, "moves": []},
             "both": {"p_home_win": 0.88 - 0.02 * i, "captured_at_utc": iso(now), "moves": []}, "weather": None} for i, g in enumerate(week)]
    first = week[0]
    swap = lambda **k: {"weeks": weeks[:-1] + [{**weeks[-1], "games": [{**first, **k}] + week[1:]}], "withheld": {}, "sources": src}  # noqa: E731
    sky = {"state": "forecast", "temperature_f": 28, "wind_mph": 21, "wind_direction": "NW", "rain_chance": 70, "text": "Snow <b>likely</b>", "fetched_at_utc": iso(now)}
    weeks = d["weeks"][:-1] + [{**d["weeks"][-1], "games": week, "tally": {k: {"games": 0, "ties": 0} for k in d["weeks"][-1]["tally"]}}]
    begun = d["weeks"][:-1] + [{**weeks[-1], "games": [{**first, "kickoff_utc": iso(now - 4 * H)}] + week[1:]}]
    data = {"weeks": weeks, "withheld": {}, "sources": src}
    cases = {
        "good": {"status": ok}, "left_open": {"status": ok, "hours": 48}, "missing": {"status": None}, "broken": {"status": "{not json"}, "empty": {"status": {}},
        "failed": {"status": {**ok, "result": "failed", "finished_utc": iso(now)}}, "failed_undated": {"status": {**ok, "result": "failed", "finished_utc": None, "notes": ["", "a note"]}},
        "old_injuries": {"status": {**ok, "sources": [{**src[0], "updated_utc": iso(now - 40 * H)}]}}, "undated_injuries": {"status": {**ok, "sources": [{**src[0], "updated_utc": None}]}},
        "newer": {"status": {**ok, "last_good_utc": iso(now + 2 * H)}, "now": iso(now + 2.1 * H)}, "kicked_off": {"status": ok, "data": {**data, "weeks": begun}},
        "withheld": {"status": ok, "find": "KC", "data": {**data, "withheld": {"2026_17_KC_LAC": "its last result is missing"}, "weeks": d["weeks"][:-1] + [{**weeks[-1], "games": [g for g in week if g["game_id"] != "2026_17_KC_LAC"]}]}},
        "letters": {"status": ok, "find": "la"}, "tablet": {"status": ok, "width": 780, "hash": "#teams"}, "phone": {"status": ok, "width": 360, "hash": "#record"},
        "football": {"status": ok, "pick": "football", "open": 1}, "line": {"status": ok, "pick": "line", "open": 1, "reload": 1}, "both": {"status": ok, "pick": "both", "open": 1}, "phone_open": {"status": ok, "width": 360, "open": 1},
        "no_line": {"status": ok, "pick": "both", "data": swap(line=None, both=None)}, "no_line_football": {"status": ok, "pick": "football", "data": swap(line=None, both=None)}, "no_facts": {"status": ok, "open": 1, "data": {**swap(about=None), "scores": {}, "held": [], "figures": []}},
        "weather": {"status": ok, "open": 1, "find": first["home"], "data": swap(weather=sky)}, "old_week": {"status": ok, "week": d["weeks"][0]["week"], "open": 1},
        "scores": {"status": ok, "hash": "#scores", "team": "KC", "against": "BUF"}, "scores_phone": {"status": ok, "width": 360, "hash": "#scores", "team": "PIT"},
        "walk": {"status": ok, "width": 390, "height": 700, "walk": 1}, "address": {"status": ok, "width": 360, "hash": "#game/" + week[2]["game_id"], "direct": 1},
        "old_address": {"status": ok, "width": 360, "hash": "#game/" + d["weeks"][0]["games"][0]["game_id"]}, "unknown": {"status": ok, "width": 360, "hash": "#game/%3Cb%3Enope"},
        "bar": {"status": ok, "width": 360, "height": 740, "bar": 1}}
    body = [{"now": iso(now), "data": data, **c} for c in cases.values()]
    r = subprocess.run(["node", str(ROOT / "tests" / "page_check.js"), str(ROOT / "site")], cwd=ROOT, input=json.dumps(body), capture_output=True, text=True, timeout=150)
    assert r.returncode == 0, r.stderr[-1500:]
    return dict(zip(cases, json.loads(r.stdout)))


def test_a_good_state_has_no_warning_and_no_state_breaks_the_page(seen):
    assert seen["good"]["alerts"] == "" and "Last checked 5 minutes ago" in seen["good"]["ages"]
    assert all(x["errors"] == [] for x in seen.values()), {k: x["errors"] for k, x in seen.items() if x["errors"]}


def test_a_page_left_open_grows_old(seen):
    assert "has not been updated for" in seen["left_open"]["alerts"] and "2 days ago" in seen["left_open"]["ages"] + seen["left_open"]["alerts"] or "48 hours ago" in seen["left_open"]["ages"]


@pytest.mark.parametrize("case", ["missing", "broken", "empty"])
def test_an_unreadable_status_is_said(seen, case):
    assert "could not be read" in seen[case]["alerts"]


def test_failures_ages_and_newer_picks_are_said(seen):
    assert "last update failed on" in seen["failed"]["alerts"]
    assert "last update failed." in seen["failed_undated"]["alerts"] and "A note." in seen["failed_undated"]["alerts"]
    assert "more than a day and a half old" in seen["old_injuries"]["alerts"] and "not known how old" in seen["undated_injuries"]["alerts"]
    assert "Reload" in seen["newer"]["ages"] and "Reload" not in seen["good"]["ages"]


def test_a_game_that_has_started_is_not_shown_as_upcoming(seen):
    x = seen["kicked_off"]
    assert "Kicked off, no result here yet" in x["board"] and "1 game has kicked off without a result" in x["line"] and x["title"].startswith("Week")


def test_a_withheld_game_and_letters_are_found(seen):
    assert "No pick yet for KC at LAC: its last result is missing" in seen["withheld"]["board"] and "KC at LAC" in seen["withheld"]["alerts"]
    assert seen["letters"]["games"] == 1


def test_nothing_runs_off_the_side(seen):
    assert all(x["wide"] <= 0 and x["cut"] == 0 for x in seen.values()), str({k: (x["wide"], x["cut"]) for k, x in seen.items() if x["wide"] > 0 or x["cut"]})


def test_the_three_options_change_the_picks_and_the_choice_is_remembered(seen):
    assert [seen[k]["option"] for k in ("good", "football", "line", "both")] == ["both", "football", "line", "both"]
    assert "88%" in seen["both"]["title"] and "90%" in seen["line"]["title"] and seen["football"]["title"] not in (seen["line"]["title"], seen["both"]["title"])
    assert all("small enough to be luck" in seen[k]["line"] for k in ("good", "football", "line", "both"))
    assert "never sees betting odds" in seen["football"]["note"] and "Nine parts betting line" in seen["both"]["note"]
    for k in ("football", "line", "both"):
        assert all(x in seen[k]["board"] for x in ("What each option says", "Your choice", "How they compare this season", "Past meetings", "Conditions", "Expected quarterback")), k


def test_a_game_without_a_line_has_no_made_up_pick(seen):
    assert "No betting line saved for this game yet" in seen["no_line"]["board"] and "No pick yet" in seen["no_line"]["board"] and seen["no_line"]["title"].startswith("Week")
    assert "No betting line saved" not in seen["no_line_football"]["board"]


def test_a_week_with_only_the_older_model_says_so(seen):
    x = seen["old_week"]
    assert x["option"] == "football" and x["closed"] == ["line", "both"] and "older football model" in x["line"]


def test_missing_facts_do_not_hide_the_picks_and_weather_text_is_escaped(seen):
    assert seen["no_facts"]["games"] == seen["good"]["games"] and "What each option says" in seen["no_facts"]["board"] and "How they compare" not in seen["no_facts"]["board"]
    assert "Snow <b>likely</b>, 28°F, wind up to 21 mph from NW, 70% chance of rain or snow" in seen["weather"]["board"] and "28°F, wind 21 mph, 70% rain or snow" in seen["weather"]["board"]


def test_past_scores_can_be_searched(seen):
    assert re.match(r"Kansas City Chiefs against Buffalo Bills: \d+-\d+", seen["scores"]["past"]) and seen["scores"]["scores"].count("BUF") >= 24
    assert "Won the Super Bowl" in seen["scores_phone"]["scores"] and "2005" in seen["scores_phone"]["scores"]


def test_every_pick_carries_a_confidence_score_out_of_ten(seen):
    n = seen["both"]["board"].count("Confidence ")
    assert n >= 4 and "Confidence 8/10" in seen["both"]["board"] and "Confidence 9/10" in seen["line"]["board"]      # the first game: 88% combined, 90% on the line
    assert "picks scored 8 or higher were right" in seen["both"]["board"]


def test_a_tapped_game_opens_its_own_page_and_back_returns_to_the_same_place(seen):
    w = seen["walk"]["walk"]
    gid = w["id"][2:]
    assert w["inside"]["game"] and not w["inside"]["list"] and w["inside"]["hash"] == "#game/" + gid and w["inside"]["y"] == 0
    assert w["next"]["game"] and w["next"]["hash"].startswith("#game/") and w["next"]["hash"] != w["inside"]["hash"]
    for back, row in ((w["back"], "g-" + w["next"]["hash"].split("/")[1]), (w["button"], w["id"])):        # the browser's back, then the page's own; focus goes to the game last seen
        assert back["list"] and not back["game"] and w["from"] > 0 and abs(back["y"] - w["from"]) <= 2 and back["focus"] == row, back


def test_a_game_has_an_address_of_its_own(seen):
    x = seen["address"]
    assert x["direct"]["before"]["game"] and "Previous" in x["direct"]["before"]["head"] and x["direct"]["after"]["list"] and x["direct"]["after"]["rows"] == seen["good"]["games"]
    assert x["tabs"] and "What each option says" in x["board"] and "Expected quarterback" in x["board"] and "Past meetings" in x["board"] and "do not change the football model" in x["board"]
    assert all(seen[k]["tabs"] for k in ("football", "line", "both", "phone_open", "no_facts", "weather", "old_week"))
    assert "Older version" not in seen["good"]["board"] and "older football model" in seen["old_address"]["note"]


def test_an_unknown_game_address_offers_a_way_back(seen):
    assert "That game is not on this page" in seen["unknown"]["game"] and "See this week’s games" in seen["unknown"]["game"] and "nope" not in seen["unknown"]["game"]


def test_the_bottom_bar_fits_a_small_phone(seen):
    bar = seen["bar"]["bar"]
    assert [a["label"] for a in bar] == ["Games", "Teams", "Scores", "Accuracy", "About"]
    assert all(a["h"] >= 44 and a["w"] >= 44 and a["left"] >= 0 and a["right"] <= 360.5 and abs(a["bottom"] - a["view"]) < 1 and 20 <= a["icon"] <= 28 for a in bar), bar
