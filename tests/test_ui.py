"""The web page: what it shows is exactly what was saved before kickoff; the betting line stays beside the pick; past figures repeat the reports; values cannot break the page."""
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
    assert not re.search(r"https?://|@import|XMLHttpRequest", html)
    assert set(re.findall(r'<link[^>]*href="([^"]*)"', html)) <= set(page.ASSETS)                 # the home-screen files, next to the page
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
    cfg, models = load_config(), {}
    files = [c for c in forward.load_captures(forward.record_dir(load_config())) if c["games"] and "inputs" in c["games"][0]]
    assert files
    for c in files:
        model, mid = models.setdefault(c["season"], model_store.load(cfg, c["season"]))                            # each season has its own saved model
        assert c["models"]["QB2"] == mid and len(c["code_sha256"]) == 64
        f = pd.DataFrame([{"game_id": g["game_id"], **g["inputs"]} for g in c["games"]])
        for g, p, m in zip(c["games"], model.predict(f), model.margin(f)):
            assert abs(p - g["p_home_win"]["QB2"]) < 1e-6 and abs(m - g["margin_home"]) < 1e-3, g["game_id"]


def test_the_built_page_shows_exactly_the_saved_numbers():
    d = shown()
    rec = forward.of_record([c for c in forward.load_captures(forward.record_dir(load_config())) if c.get("schema", 1) >= 2])
    led = forward.ledger_record(load_config(), d["season"])
    assert d["weeks"] and all(w["games"] for w in d["weeks"])
    for w in d["weeks"]:
        for g in w["games"]:
            src = rec if w["model"] == "QB2" else led
            assert g["p_home_win"] == src[g["game_id"]]["p_home_win"] and g["margin_home"] == src[g["game_id"]]["margin_home"], g["game_id"]
    assert d["track"] == json.loads((ROOT / "experiments" / "qb2" / "track_record.json").read_text())


def test_past_windows_repeat_the_registered_reports():
    t = shown()["track"]
    assert list(t["windows"]) == ["2022-2023", "2016-2021", "2009-2015", "2024-2025"] and "not_scored" not in t
    for w, file, name in (("2022-2023", "validation/final_2022_2023.json", "N1h"), ("2016-2021", "confirm/n1_confirm.json", "N1")):
        r = json.loads((ROOT / "experiments" / "phase3" / file).read_text())["models"]
        for shown_as, m in (("model", name), ("baseline", "B0"), ("elo", "original_elo"), ("favourite", "market")):
            for k in ("logloss", "brier") + (() if m == "market" else ("correct", "accuracy")):
                assert t["windows"][w]["models"][shown_as][k] == r[m][k], (w, m, k)
    b = t["bands_2016_2023"]
    assert sum(x["games"] for x in b) == t["seasons_2016_2023"]["games"] == 2182 and sum(x["correct"] for x in b) == t["seasons_2016_2023"]["correct"]


def test_history_keeps_every_change_and_every_stage_but_nothing_saved_after_kickoff():
    caps = [cap(at, [game(p=p)], at) for at, p in (("2026-12-28T10:00:00+00:00", 0.60), ("2026-12-28T12:00:00+00:00", 0.60), ("2026-12-29T10:00:00+00:00", 0.65), ("2026-12-31T10:00:00+00:00", 0.65), ("2027-01-01T01:15:00+00:00", 0.9))]
    assert [(x["stage"], x["p"]) for x in page.history(caps)["2026_17_BAL_CIN"]] == [("early", 0.60), ("midweek", 0.65), ("final", 0.65)]


def test_the_scoreboard_scores_each_track_on_its_own_saved_games_and_shows_no_short_window():
    gs = [{"game_id": f"g{i}", "season": 2026, "kickoff_utc": f"2027-01-{1 + i // 24:02d}T{i % 24:02d}:00:00Z", "final": {"home": int(i % 2), "away": 0 if i % 2 else 1}, "p_home_win": {"QB2": 0.7, **({"market": 0.2} if i < 10 else {})}} for i in range(60)]
    b = {(x["track"], x["model"]): x for x in page.scoreboard(gs)}
    assert (b["A", "QB2"]["all"]["games"], b["A", "QB2"]["all"]["correct"], b["A", "QB2"]["last50"]["games"], b["A", "QB2"]["last100"]) == (60, 30, 50, None)
    assert (b["B", "market"]["all"]["games"], b["B", "market"]["all"]["correct"], b["B", "market"]["last50"]) == (10, 5, None)
    assert b["A", "B0"]["all"]["games"] == 0


def test_the_betting_line_is_shown_beside_the_pick_and_never_changes_it():
    line = {"schema": 1, "model": "market-1", "season": 2026, "week": 17, "file": "x", "captured_at_utc": "2026-12-31T10:00:00+00:00", "lines_fetched_at_utc": "2026-12-31T09:00:00Z",
            "games": [{"game_id": "2026_17_BAL_CIN", "kickoff_utc": "2027-01-01T01:15:00Z", "home": "CIN", "away": "BAL", "p_home_win": 0.4, "margin_home": -2.0, "basis": "moneylines"}]}
    caps, args = [cap("2026-12-30T10:00:00+00:00", [game()], "a")], ({}, {}, {}, NOW)
    without, with_line = page.payload(load_config(), caps, *args), page.payload(load_config(), caps, *args, [line])
    a, b = without["weeks"][0]["games"][0], with_line["weeks"][0]["games"][0]
    assert a["line"] is None and b["line"]["p_home_win"] == 0.4
    assert {k: v for k, v in a.items() if k != "line"} == {k: v for k, v in b.items() if k != "line"}


def mixed(p=0.45, at="2026-12-31T11:00:00+00:00", kick="2027-01-01T01:15:00Z"):
    return {"captured_at_utc": at, "season": 2026, "week": 17, "file": "c", "games": [{"game_id": "2026_17_BAL_CIN", "kickoff_utc": kick, "p_home_win": p}]}


def test_the_combined_forecast_is_read_from_its_own_file_and_never_made_up():
    caps, args = [cap("2026-12-30T10:00:00+00:00", [game()], "a")], ({}, {"2026_17_BAL_CIN": {"home": 3, "away": 10}}, {}, NOW)
    w = page.payload(load_config(), caps, *args, [], [mixed()])["weeks"][0]
    assert w["games"][0]["both"]["p_home_win"] == 0.45 and w["games"][0]["line"] is None
    assert w["tally"]["combined"]["correct"] == 1 and w["tally"]["QB2"]["correct"] == 0 and w["tally"]["market"]["games"] == 0
    assert page.payload(load_config(), caps, *args, [], [mixed(at="2027-01-01T01:15:00+00:00")])["weeks"][0]["games"][0]["both"] is None            # saved after kickoff


def test_the_three_options_are_compared_on_the_same_past_games_as_the_report():
    o, r = page.options(ROOT), json.loads((ROOT / "experiments" / "phase3" / "round6" / "round6_market.json").read_text())["models"]
    for name, k in (("line", "market"), ("both", "blend_10")):
        assert o[name]["games"] == r[k]["games"] == o["games"] == 2947 and abs(o[name]["accuracy"] - r[k]["accuracy"]) < 1e-4 and abs(o[name]["logloss"] - r[k]["logloss"]) < 1e-4
        assert all(abs(a - b) < 0.001 for a, b in zip(o[name]["ci95"], r[k]["ci95"]))
    for name in ("football", "line", "both"):
        assert sum(b["games"] for b in o[name]["bands"]) == 2947 and sum(b["correct"] for b in o[name]["bands"]) == o[name]["correct"]
    assert o["seasons"] == [2011, 2021] and o["agree"]["games"] + o["disagree"]["games"] == 2947


def test_the_page_offers_the_saved_files_of_all_three_options():
    from nflpred.combined import live as C
    from nflpred.market import live as M
    d, cfg = shown(), load_config()
    folder = C.record_dir(cfg)
    line, both = M.of_record(M.load(M.record_dir(cfg))), C.of_record(C.load(folder)) if folder.exists() else {}
    for g in d["weeks"][-1]["games"]:
        if g.get("line"):
            assert g["line"]["p_home_win"] == line[g["game_id"]]["p_home_win"]
        if g.get("both"):
            assert g["both"]["p_home_win"] == both[g["game_id"]]["p_home_win"]


def test_the_next_quarterback_on_the_chart_is_found():
    chart = pd.DataFrame({"game_id": "g", "team": ["A", "A", "A", "A", "B"], "position_group": ["QB", "QB", "QB", "WR", "QB"], "gsis_id": ["q3", "q1", "q2", "w", "x"], "depth_rank": [3, 1, 2, 1, 1]})
    assert forward.backup(chart, "g", "A", "q1") == "q2" and forward.backup(chart, "g", "B", "x") is None


def test_the_page_can_be_put_on_a_home_screen():
    m = json.loads((ROOT / "nflpred" / "ui" / "app" / "manifest.webmanifest").read_text())
    assert {i["src"] for i in m["icons"]} | {"manifest.webmanifest", "icon-180.png"} == set(page.ASSETS)
    assert all((ROOT / "nflpred" / "ui" / "app" / a).stat().st_size > 0 for a in page.ASSETS)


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
