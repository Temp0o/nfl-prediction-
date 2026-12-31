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
    first = week[0]
    weeks = d["weeks"][:-1] + [{**d["weeks"][-1], "games": week, "tally": {k: {"games": 0, "ties": 0} for k in d["weeks"][-1]["tally"]}}]
    begun = d["weeks"][:-1] + [{**weeks[-1], "games": [{**first, "kickoff_utc": iso(now - 4 * H)}] + week[1:]}]
    data = {"weeks": weeks, "withheld": {}, "sources": src}
    cases = {
        "good": {"status": ok}, "left_open": {"status": ok, "hours": 48}, "missing": {"status": None}, "broken": {"status": "{not json"}, "empty": {"status": {}},
        "failed": {"status": {**ok, "result": "failed", "finished_utc": iso(now)}}, "failed_undated": {"status": {**ok, "result": "failed", "finished_utc": None, "notes": ["", "a note"]}},
        "old_injuries": {"status": {**ok, "sources": [{**src[0], "updated_utc": iso(now - 40 * H)}]}}, "undated_injuries": {"status": {**ok, "sources": [{**src[0], "updated_utc": None}]}},
        "newer": {"status": {**ok, "last_good_utc": iso(now + 2 * H)}, "now": iso(now + 2.1 * H)}, "kicked_off": {"status": ok, "data": {**data, "weeks": begun}},
        "withheld": {"status": ok, "find": "KC", "data": {**data, "withheld": {"2026_17_KC_LAC": "its last result is missing"}, "weeks": d["weeks"][:-1] + [{**weeks[-1], "games": [g for g in week if g["game_id"] != "2026_17_KC_LAC"]}]}},
        "letters": {"status": ok, "find": "la"}, "tablet": {"status": ok, "width": 780, "hash": "#teams"}, "phone": {"status": ok, "width": 360, "hash": "#record"}}
    body = [{"now": iso(now), "data": data, **c} for c in cases.values()]
    r = subprocess.run(["node", str(ROOT / "tests" / "page_check.js"), str(ROOT / "site")], cwd=ROOT, input=json.dumps(body), capture_output=True, text=True, timeout=110)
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
    assert "Kicked off, no result here yet" in x["board"] and "1 game has kicked off without a result" in x["sub"] and x["title"].startswith("Week")


def test_a_withheld_game_and_letters_are_found(seen):
    assert "No pick yet for KC at LAC: its last result is missing" in seen["withheld"]["board"] and "KC at LAC" in seen["withheld"]["alerts"]
    assert seen["letters"]["games"] == 1


def test_nothing_runs_off_the_side(seen):
    assert all(x["wide"] <= 0 and x["cut"] == 0 for x in seen.values()), {k: (x["wide"], x["cut"]) for k, x in seen.items()}
