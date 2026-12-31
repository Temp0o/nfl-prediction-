"""The web page: what it shows is exactly what was saved before kickoff; the market stays out; closed seasons stay closed; values cannot break the page."""
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.ui import forward, model_store, page

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2027, 1, 5, tzinfo=timezone.utc)


def game(gid="2026_17_BAL_CIN", p=0.7, kick="2027-01-01T01:15:00Z"):
    return {"game_id": gid, "kickoff_utc": kick, "home": gid[-3:], "away": gid[8:11], "p_home_win": {"QB2": p, "B0": 0.6}, "margin_home": 5.0}


def cap(at, games, name, schema=2):
    return {"schema": schema, "captured_at_utc": at, "season": 2026, "week": 17, "games": games, "file": name, "teams": [], "models": {}, "margin_sd": 13.0, "last_result_utc": "x"}


def shown():
    html = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1))


def test_the_last_file_before_kickoff_counts_and_a_later_one_never_does():
    caps = [cap("2026-12-30T10:00:00+00:00", [game(p=0.60)], "a"), cap("2026-12-31T10:00:00+00:00", [game(p=0.65)], "b"), cap("2027-01-01T01:15:00+00:00", [game(p=0.99)], "late")]
    assert forward.of_record(caps)["2026_17_BAL_CIN"]["file"] == "b"


def test_tally_counts_ties_as_neither():
    g = [{**game("2026_17_BAL_CIN", 0.7), "final": {"home": 20, "away": 10}}, {**game("2026_17_KC_LAC", 0.7), "final": {"home": 3, "away": 10}},
         {**game("2026_17_IND_CLE", 0.7), "final": {"home": 9, "away": 9}}, {**game("2026_17_SEA_CAR", 0.7), "final": None}]
    t = page.tally(g, "QB2")
    assert (t["games"], t["correct"], t["ties"]) == (2, 1, 1)
    assert t["logloss"] == round(-(math.log(0.7) + math.log(0.3)) / 2, 4)


def test_a_week_of_ledger_picks_appears_only_when_every_game_is_over():
    led = {g: {**game(g), "week": 16, "season": 2026, "p_home_win": {"B0": 0.6}} for g in ("2026_16_BAL_CIN", "2026_16_KC_LAC")}
    caps = [cap("2026-12-30T10:00:00+00:00", [game()], "a")]
    some = page.payload(load_config(), caps, led, {"2026_16_BAL_CIN": {"home": 1, "away": 0}}, {}, NOW)
    both = page.payload(load_config(), caps, led, {g: {"home": 1, "away": 0} for g in led}, {}, NOW)
    assert [w["week"] for w in some["weeks"]] == [17] and [(w["week"], w["model"]) for w in both["weeks"]] == [(16, "B0"), (17, "QB2")]


def test_values_cannot_close_the_script_element():
    html = page.render({"x": "</script><script>alert(1)</script>"})
    assert "</script><script>alert(1)" not in html and "\\u003c/script>" in html
    assert "@@" not in re.sub(r"base64,[^)]*", "", html)


def test_the_page_asks_no_other_site_for_anything():
    html = (ROOT / "nflpred" / "ui" / "template.html").read_text(encoding="utf-8")
    assert not re.search(r"https?://|@import|<link|XMLHttpRequest", html)
    assert re.findall(r"fetch\(([^,)]*)", html) == ["'status.json'"]                       # only its own status file, next to the page


def test_saved_forecasts_are_internally_consistent_and_hold_no_market_number():
    files = [c for c in forward.load_captures(forward.record_dir(load_config())) if c.get("schema", 1) >= 2]
    assert files
    for c in files:
        text = json.dumps(c).lower()
        assert not re.search(r"spread|moneyline|total_line|market", text), c["file"]
        for g in c["games"]:
            p = g["p_home_win"]["QB2"]
            assert abs(1 / (1 + math.exp(-sum(f["logit"] for f in g["factors"]))) - p) < 1e-4, g["game_id"]       # the reasons add up to the number shown
            assert g["kickoff_utc"] > c["captured_at_utc"][:19] + "Z"


def test_reasons_are_the_same_as_the_saved_ones_and_a_neutral_field_has_no_home_edge():
    c = [c for c in forward.load_captures(forward.record_dir(load_config())) if c.get("schema", 1) >= 2][-1]
    for g in c["games"]:
        if g["neutral_site"]:
            continue
        parts, p = pd.Series({f["factor"]: f["logit"] for f in g["factors"]}), g["p_home_win"]["QB2"]
        assert [x["factor"] for x in forward.reasons(parts, p, False)] == [f["factor"] for f in g["factors"]]
        assert all(abs(a["points"] - b["points"]) < 0.02 for a, b in zip(forward.reasons(parts, p, False), g["factors"]))
    parts = pd.Series({"Team strength": 0.4, "Setting": -0.25, "Home field": 0.3})
    r = {x["factor"]: x for x in forward.reasons(parts, 1 / (1 + math.exp(-0.45)), True)}
    assert set(r) == {"Team strength", "Setting"} and r["Setting"]["logit"] == 0.05 and r["Setting"]["points"] > 0
    assert parts["Setting"] == -0.25


def test_a_game_with_a_missing_result_is_withheld_and_a_week_of_them_is_refused():
    ok = {"game_id": "2026_17_BAL_CIN", "home": "CIN", "away": "BAL", "missing_results": {"home": 0, "away": 0}}
    late = {"game_id": "2026_17_KC_LAC", "home": "LAC", "away": "KC", "missing_results": {"home": 1, "away": 0}}
    rows, held = forward.split_stale([ok, late])
    assert rows == [ok] and list(held) == ["2026_17_KC_LAC"]
    assert forward.split_stale([ok, {**late, "missing_results": {"home": 0, "away": 0}}], {"KC"})[1] == {"2026_17_KC_LAC": "the statistics of a team's last game are not in the data yet"}
    with pytest.raises(forward.NothingToSave, match="all 1 games wait") as ex:
        forward.split_stale([late])
    assert ex.value.kind == "waiting"


def test_a_team_whose_last_game_has_no_play_by_play_is_found():
    done = pd.DataFrame({"game_id": ["g1", "g2"], "season": [2026, 2026], "home_team": ["A", "C"], "away_team": ["B", "A"], "kickoff_utc": ["2026-12-01T18:00:00Z", "2026-12-08T18:00:00Z"]})
    tg = pd.DataFrame({"game_id": ["g1", "g1"], "team": ["A", "B"]})
    assert forward.without_statistics(done, tg, 2026) == {"A", "C"}


def test_a_saved_forecast_can_be_rebuilt_from_its_own_file_and_the_saved_model():
    """From git alone: the inputs in the forecast file through the saved model give the saved probability and margin."""
    model, mid = model_store.load(load_config(), 2026)
    files = [c for c in forward.load_captures(forward.record_dir(load_config())) if c["games"] and "inputs" in c["games"][0]]
    assert files
    for c in files:
        assert c["models"]["QB2"] == mid and len(c["code_sha256"]) == 64
        f = pd.DataFrame([{"game_id": g["game_id"], **g["inputs"]} for g in c["games"]])
        for g, p, m in zip(c["games"], model.predict(f), model.margin(f)):
            assert abs(p - g["p_home_win"]["QB2"]) < 1e-6 and abs(m - g["margin_home"]) < 1e-3, g["game_id"]


def test_the_built_page_shows_exactly_the_saved_numbers():
    d = shown()
    rec = forward.of_record([c for c in forward.load_captures(forward.record_dir(load_config())) if c.get("schema", 1) >= 2])
    led = forward.ledger_record(load_config(), d["season"])
    seen = 0
    for w in d["weeks"]:
        for g in w["games"]:
            src = rec if w["model"] == "QB2" else led
            assert g["p_home_win"] == src[g["game_id"]]["p_home_win"] and g["margin_home"] == src[g["game_id"]]["margin_home"], g["game_id"]
            seen += 1
    assert seen >= 60
    assert d["track"] == json.loads((ROOT / "experiments" / "qb2" / "track_record.json").read_text())


def test_closed_seasons_have_no_score_on_the_page():
    for w in shown()["track"]["windows"].values():
        for m in w["models"].values():
            assert not {str(s) for s in range(2022, 2024)} & set(m.get("by_season", {}))


def test_a_changed_model_file_is_refused_and_a_saved_one_is_never_replaced(tmp_path, monkeypatch):
    cfg = load_config()
    good = model_store.model_path(cfg, 2026)
    model, mid = model_store.load(cfg, 2026)
    assert mid.startswith("qb2-") and model.target_season == 2026 and model.train_seasons == (1999, 2025)
    bad = json.loads(good.read_text())
    bad["model"]["intercept"] += 0.01
    p = tmp_path / "qb2_2026.json"
    p.write_text(json.dumps(bad))
    monkeypatch.setattr(model_store, "model_path", lambda c, s: p)
    with pytest.raises(ValueError, match="changed"):
        model_store.load(cfg, 2026)
    with pytest.raises(FileExistsError):
        model_store.fit_and_save(cfg, 2026)
