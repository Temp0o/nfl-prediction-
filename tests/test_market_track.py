"""The market-informed track: the line read as a probability, kept in its own files, and out of reach of every football model."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.market import live as M

ROOT = Path(__file__).resolve().parent.parent


def _lines(**k):
    return pd.DataFrame({"spread_line": [np.nan], "home_moneyline": [np.nan], "away_moneyline": [np.nan], "total_line": [np.nan]} | {a: [b] for a, b in k.items()}, index=["g"])


def test_the_bookmakers_margin_is_removed_and_the_spread_is_only_a_stand_in():
    even = M.forecast(_lines(home_moneyline=-110, away_moneyline=-110, spread_line=7.0)).iloc[0]
    assert even["p_home_win"] == pytest.approx(0.5) and even["basis"] == "moneylines" and even["bookmaker_margin"] == pytest.approx(0.0476, abs=1e-4)
    by_spread = M.forecast(_lines(spread_line=7.0)).iloc[0]
    assert by_spread["basis"] == "point spread" and by_spread["p_home_win"] == pytest.approx(0.6932, abs=1e-3)
    none = M.forecast(_lines()).iloc[0]
    assert np.isnan(none["p_home_win"]) and none["basis"] == "no line"          # never a made-up 50%


def test_the_last_file_before_kickoff_is_the_record():
    f = lambda t, p: {"captured_at_utc": t, "week": 17, "file": t, "lines_fetched_at_utc": t, "games": [{"game_id": "g", "kickoff_utc": "2027-01-03T18:00:00Z", "p_home_win": p}]}  # noqa: E731
    r = M.of_record([f("2027-01-03T17:59:00+00:00", 0.6), f("2027-01-01T00:00:00+00:00", 0.5), f("2027-01-03T18:00:00+00:00", 0.9)])
    assert r["g"]["p_home_win"] == 0.6


def test_no_football_module_can_reach_the_market_track():
    for p in (ROOT / "nflpred").rglob("*.py"):
        rel = p.relative_to(ROOT / "nflpred").as_posix()
        if re.search(r"(from|import)\s+[\w.]*\bmarket\b", p.read_text()):
            assert rel.startswith(("market/", "combined/", "evaluation/")) or rel == "ui/page.py", rel


def test_saved_market_files_say_what_they_are():
    folder = M.record_dir(load_config())
    for c in M.load(folder) if folder.exists() else []:
        books = [g for g in c["games"] if g.get("model") == M.MODEL_BOOKS]
        assert c["track"] == "B" and c["model"] == (M.MODEL_BOOKS if books else M.MODEL) and c["lines_fetched_at_utc"] and c["lines_sha256"], c["file"]
        assert all(0 < g["p_home_win"] < 1 and g["bookmakers"] >= 3 and g["basis"] == f"median of {g['bookmakers']} bookmakers" and g["lines_fetched_at_utc"] for g in books), c["file"]
        if unnamed := [g for g in c["games"] if g not in books]:
            lines = pd.DataFrame(unnamed).set_index("game_id")
            np.testing.assert_allclose(M.forecast(lines)["p_home_win"], lines["p_home_win"], atol=1e-6)
        assert all(g["kickoff_utc"] > c["captured_at_utc"][:19] + "Z" for g in c["games"]), c["file"]
