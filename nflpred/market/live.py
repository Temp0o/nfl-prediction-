"""Market-informed forecasts (Track B) for the coming games, saved before kickoff in `experiments/forward_market/`.

The forecast is the betting line itself, read as a probability: the two moneylines with the bookmaker's margin removed proportionally, or, where a moneyline is missing,
the point spread through a normal curve. Nothing is fitted. Which rule to use was tested in round 6 (docs/research/ROUND6_2026-12-31.md).
Where `odds.py` has a fresh line from several bookmakers for a game, that one is used instead and the record is `market-2`.
The football models never import this package (tests/test_market_track.py). A file is never overwritten, and a game's record is the last file saved before its kickoff.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config, load_config
from ..data.pregame import PregameData
from ..data.settings import load_data_cfg
from ..evaluation.market import american_to_prob, devig_home_win
from . import odds

MODEL = "market-1"
MODEL_BOOKS = "market-2"         # median of several bookmakers, from odds.py
FRESH = timedelta(hours=36)
PREFERRED = timedelta(hours=12)  # this recent, the bookmakers' line wins even over a source file fetched later: the line inside that file is often a day old
TIMES = ("lines_fetched_at_utc", "line_updated_utc")        # they change on every fetch; alone they are no reason for a new file
SPREAD_SD = 13.86                # published constant: how far final margins scatter around the spread
COLUMNS = ("spread_line", "home_moneyline", "away_moneyline", "total_line")


def record_dir(cfg: Config) -> Path:
    return cfg.paths.root / "experiments" / "forward_market"


def forecast(lines: pd.DataFrame) -> pd.DataFrame:
    """p_home_win, which line it came from and the bookmaker's margin. No line at all: NaN, never a guess."""
    h, a = american_to_prob(lines["home_moneyline"]), american_to_prob(lines["away_moneyline"])
    money = devig_home_win(lines["home_moneyline"], lines["away_moneyline"])
    spread = lines["spread_line"].astype(float).to_numpy()
    by_spread = np.array([0.5 * (1 + math.erf(s / SPREAD_SD / math.sqrt(2))) if np.isfinite(s) else np.nan for s in spread])
    p = np.where(np.isfinite(money), money, by_spread)
    basis = np.where(np.isfinite(money), "moneylines", np.where(np.isfinite(by_spread), "point spread", "no line"))
    return pd.DataFrame({"p_home_win": p, "basis": basis, "bookmaker_margin": h + a - 1}, index=lines.index)


def _number(v):
    return None if v is None or not np.isfinite(v) else float(v)


def fresh(entry, kickoff, now: datetime, nflverse_fetched: str | None) -> dict | None:
    """The fields a saved bookmakers' entry puts into a game's record, or None if it is not to be used: old, not from before kickoff, more than 12 hours old and older than the nflverse file, or not believable."""
    try:
        at = odds.when(entry["fetched_at_utc"])
        p, n, m = float(entry["p_home_win"]), int(entry["bookmakers"]), entry["margin_home"]
        if not (0 < p < 1 and n >= odds.MIN_BOOKS and (m is None or abs(float(m)) <= 40) and timedelta(0) <= now - at <= FRESH and at < kickoff):
            return None
        if now - at > PREFERRED and nflverse_fetched and at <= odds.when(nflverse_fetched):
            return None
        m = None if m is None else float(m)
        return {"p_home_win": p, "margin_home": m, "basis": f"median of {n} bookmakers", "bookmaker_margin": None, "spread_line": m, "home_moneyline": None, "away_moneyline": None,
                "model": MODEL_BOOKS, **({"total_line": None} if m is None else {}), "bookmakers": n, "p_low": entry["p_low"], "p_high": entry["p_high"], "line_updated_utc": entry["last_update_utc"], "lines_fetched_at_utc": entry["fetched_at_utc"]}
    except (KeyError, TypeError, ValueError):
        return None


def load(folder: Path) -> list[dict]:
    return [json.loads(f.read_text()) | {"file": f.name} for f in sorted(folder.glob("*_w*_*.json"))]


def of_record(files: list[dict]) -> dict[str, dict]:
    """Per game, the last forecast saved before its kickoff."""
    out: dict[str, dict] = {}
    for c in sorted(files, key=lambda c: c["captured_at_utc"]):
        for g in c["games"]:
            if pd.Timestamp(c["captured_at_utc"]) < pd.Timestamp(g["kickoff_utc"]):
                out[g["game_id"]] = g | {"week": c["week"], "captured_at_utc": c["captured_at_utc"], "lines_fetched_at_utc": g.get("lines_fetched_at_utc", c["lines_fetched_at_utc"]), "model": g.get("model", MODEL), "file": c["file"]}
    return out


def capture(cfg: Config, season: int, now: datetime | None = None) -> Path | None:
    """Save the coming week's lines and forecasts if any of them moved since the last file. None: nothing new to save."""
    now = now or datetime.now(timezone.utc)
    dcfg = load_data_cfg(cfg)
    dg = PregameData(cfg, dcfg).table("dim_game")
    dg = dg[(dg["season"].astype(int) == season) & ~dg["is_played"].fillna(False).astype(bool) & (pd.to_datetime(dg["kickoff_utc"], utc=True) > pd.Timestamp(now))].sort_values(["kickoff_utc", "game_id"])
    if dg.empty:
        return None
    week = int(dg["week"].min())
    dg = dg[dg["week"] == week]
    source = dcfg.raw_dir / "games" / "games.csv"
    meta = json.loads(source.with_name(source.name + ".meta.json").read_text())
    lines = pd.read_csv(source, usecols=["game_id", *COLUMNS], low_memory=False).set_index("game_id").reindex(dg["game_id"])
    f = forecast(lines)
    games = [{"game_id": g.game_id, "kickoff_utc": f"{g.kickoff_utc:%Y-%m-%dT%H:%M:%SZ}", "home": g.home_team, "away": g.away_team, "p_home_win": None if not np.isfinite(r.p_home_win) else round(float(r.p_home_win), 6),
              "margin_home": _number(x.spread_line), "basis": r.basis, "bookmaker_margin": None if not np.isfinite(r.bookmaker_margin) else round(float(r.bookmaker_margin), 5), **{c: _number(getattr(x, c)) for c in COLUMNS}}
             for g, r, x in zip(dg.itertuples(), f.itertuples(), lines.itertuples())]
    books = odds.read(odds.path_of(cfg, season))["games"]
    for row, kickoff in zip(games, pd.to_datetime(dg["kickoff_utc"], utc=True)):
        row.update(fresh(books.get(row["game_id"]), kickoff, now, meta.get("fetched_at")) or {})
    used = any("model" in g for g in games)
    if all(g["p_home_win"] is None for g in games):
        return None
    folder = record_dir(cfg)
    before = [c for c in load(folder) if c["season"] == season and c["week"] == week] if folder.exists() else []
    if before:
        last = {g["game_id"]: g for g in before[-1]["games"]}
        same = lambda g: None if g is None else {k: v for k, v in g.items() if k not in TIMES}  # noqa: E731
        if all(same(last.get(g["game_id"])) == same(g) for g in games):
            return None
    note = "market-informed: made from betting lines only, by an unnamed bookmaker, as listed in the source file fetched at lines_fetched_at_utc; for information only, not betting advice"
    if used:
        note = f"market-informed: made from betting lines only; games marked {MODEL_BOOKS} use the median of several bookmakers from {odds.SOURCE}, read at that game's lines_fetched_at_utc, the others an unnamed bookmaker's line from the source file; for information only, not betting advice"
    body = {"schema": 1, "track": "B", "model": MODEL_BOOKS if used else MODEL, "note": note,
            "season": int(season), "week": week, "captured_at_utc": now.isoformat(timespec="seconds"), "lines_fetched_at_utc": meta.get("fetched_at"), "lines_source": meta.get("url"), "lines_sha256": meta.get("sha256"), "games": games}
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{season}_w{week:02d}_{now:%Y%m%dT%H%M%SZ}.json"
    with open(path, "x") as fh:
        fh.write(json.dumps(body, indent=1) + "\n")
    return path


if __name__ == "__main__":
    saved = capture(load_config(), int(sys.argv[1]))
    print(saved.name if saved else "nothing new: the lines have not moved")
