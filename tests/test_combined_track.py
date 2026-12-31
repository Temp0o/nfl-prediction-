"""The combined track: the registered mix of two saved forecasts, in its own files, feeding nothing back."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nflpred.combined import live as C
from nflpred.config import load_config

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 12, 31, 12, tzinfo=timezone.utc)


def football(p=0.4, kick="2027-01-03T18:00:00Z"):
    return {"g": {"kickoff_utc": kick, "home": "H", "away": "A", "week": 17, "file": "f.json", "p_home_win": {"QB2": p}}}


def line(p=0.7):
    return {"g": {"p_home_win": p, "file": "m.json"}}


def test_the_mix_is_the_one_that_was_registered_and_tested():
    d = pd.read_csv(ROOT / "experiments" / "phase3" / "round6" / "round6_market_per_game.csv.gz")
    d = d[d["season"] <= 2021]
    np.testing.assert_allclose([C.blend(m, f) for m, f in zip(d["market"], d["N1h"])], d["blend_10"], atol=1e-6)


def test_no_line_or_no_football_forecast_or_a_begun_game_gives_nothing():
    assert len(C.combine(football(), line(), NOW)) == 1
    assert C.combine(football(), {}, NOW) == C.combine(football(), line(None), NOW) == C.combine({}, line(), NOW) == []
    assert C.combine(football(kick="2026-12-31T12:00:00Z"), line(), NOW) == []
    row = C.combine(football(), line(), NOW)[0]
    assert (row["football_file"], row["line_file"]) == ("f.json", "m.json") and 0.4 < row["p_home_win"] < 0.7 and "margin_home" not in row


def test_a_file_is_saved_only_when_something_moved_and_never_replaced(tmp_path, monkeypatch):
    f, m = football(), line()
    monkeypatch.setattr(C, "record_dir", lambda cfg: tmp_path)
    monkeypatch.setattr(C.forward, "of_record", lambda x: f)
    monkeypatch.setattr(C.market, "of_record", lambda x: m)
    cfg = load_config()
    first = C.capture(cfg, 2026, NOW)
    assert first and C.capture(cfg, 2026, NOW.replace(hour=13)) is None
    m["g"]["p_home_win"] = 0.72
    second = C.capture(cfg, 2026, NOW.replace(hour=14))
    assert second and len(list(tmp_path.glob("*.json"))) == 2
    assert C.of_record(C.load(tmp_path))["g"]["file"] == second.name


def test_nothing_that_makes_a_forecast_can_reach_the_combined_track():
    for p in (ROOT / "nflpred").rglob("*.py"):
        rel = p.relative_to(ROOT / "nflpred").as_posix()
        if re.search(r"(from|import)\s+[\w.]*\bcombined\b", p.read_text()):
            assert rel.startswith("combined/") or rel == "ui/page.py", rel


def test_saved_combined_files_follow_from_the_files_they_name():
    folder = C.record_dir(load_config())
    for c in C.load(folder) if folder.exists() else []:
        assert c["track"] == "C" and c["model"] == (C.MODEL_BOOKS if any(g.get("model") == C.MODEL_BOOKS for g in c["games"]) else C.MODEL) and c["football_share"] == 0.1
        for g in c["games"]:
            assert g["kickoff_utc"] > c["captured_at_utc"][:19] + "Z"
            a = json.loads((ROOT / "experiments" / "forward" / g["football_file"]).read_text())
            b = json.loads((ROOT / "experiments" / "forward_market" / g["line_file"]).read_text())
            assert max(a["captured_at_utc"], b["captured_at_utc"]) <= c["captured_at_utc"]
            pf, pm = ({x["game_id"]: x for x in s["games"]}[g["game_id"]]["p_home_win"] for s in (a, b))
            assert (pf["QB2"], pm) == (g["p_football"], g["p_line"]) and g["p_home_win"] == pytest.approx(C.blend(pm, pf["QB2"]), abs=1e-6)
