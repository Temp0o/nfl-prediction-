"""Combined forecasts (Track C) for the coming games, saved before kickoff in `experiments/forward_combined/`.

The mix is `blend_10` exactly as it was registered and tested in round 6 (docs/research/ROUND6_2026-12-31.md): nine tenths betting line and one tenth football model, on the log-odds scale. Nothing is
fitted here. On 2011-2021 it was level with the plain betting line (66.2% against 66.1% of winners), not better beyond luck; it is offered because the owner asked for it (docs/OWNER_DECISIONS.md).
It reads only files that were already saved, names them, and never feeds anything back. No line: no combined forecast. No margin: only the probability was tested. A file is never overwritten.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..config import Config, load_config
from ..market import live as market
from ..ui import forward

MODEL = "combined-1"
MODEL_BOOKS = "combined-2"        # the same mix, resting on a market-2 line
FOOTBALL_SHARE = 0.1
FOOTBALL = "QB2"


def record_dir(cfg: Config) -> Path:
    return cfg.paths.root / "experiments" / "forward_combined"


def blend(p_line: float, p_football: float, share: float = FOOTBALL_SHARE) -> float:
    z = lambda p: math.log(p / (1 - p))  # noqa: E731
    return 1 / (1 + math.exp(-((1 - share) * z(p_line) + share * z(p_football))))


def combine(football: dict[str, dict], lines: dict[str, dict], now: datetime) -> list[dict]:
    """One row per game not yet begun that has both forecasts. The two saved numbers and the files they came from stay beside the result."""
    out = []
    for gid, f in football.items():
        m, p = lines.get(gid), f["p_home_win"].get(FOOTBALL)
        if p is None or m is None or m["p_home_win"] is None or pd.Timestamp(f["kickoff_utc"]) <= pd.Timestamp(now):
            continue
        out.append({"game_id": gid, "week": f["week"], "kickoff_utc": f["kickoff_utc"], "home": f["home"], "away": f["away"], "p_home_win": round(blend(m["p_home_win"], p), 6),
                    "p_football": p, "p_line": m["p_home_win"], "football_file": f["file"], "line_file": m["file"]} | ({"model": MODEL_BOOKS} if m.get("model") == market.MODEL_BOOKS else {}))
    return sorted(out, key=lambda g: (g["kickoff_utc"], g["game_id"]))


def of_record(files: list[dict]) -> dict[str, dict]:
    """Per game, the last forecast saved before its kickoff."""
    out: dict[str, dict] = {}
    for c in sorted(files, key=lambda c: c["captured_at_utc"]):
        for g in c["games"]:
            if pd.Timestamp(c["captured_at_utc"]) < pd.Timestamp(g["kickoff_utc"]):
                out[g["game_id"]] = g | {"captured_at_utc": c["captured_at_utc"], "model": g.get("model", MODEL), "file": c["file"]}
    return out


load = market.load


def capture(cfg: Config, season: int, now: datetime | None = None) -> Path | None:
    """Save the combined forecasts of the coming week if either ingredient moved. None: nothing new, or nothing to combine."""
    now = now or datetime.now(timezone.utc)
    football = forward.of_record([c for c in forward.load_captures(forward.record_dir(cfg)) if c.get("schema", 1) >= 2 and c["season"] == season])
    lines = market.of_record([c for c in market.load(market.record_dir(cfg)) if c["season"] == season])
    games = combine(football, lines, now)
    if not games:
        return None
    week = min(g["week"] for g in games)
    games = [g for g in games if g["week"] == week]
    folder = record_dir(cfg)
    before = [c for c in load(folder) if c["season"] == season and c["week"] == week] if folder.exists() else []
    numbers = lambda g: (g["p_football"], g["p_line"], g["kickoff_utc"], g.get("model"))  # noqa: E731
    if before:
        last = {g["game_id"]: numbers(g) for g in before[-1]["games"]}
        if all(last.get(g["game_id"]) == numbers(g) for g in games):
            return None
    body = {"schema": 1, "track": "C", "model": MODEL_BOOKS if any("model" in g for g in games) else MODEL, "note": "combined: nine tenths betting line, one tenth football model (log-odds); level with the plain betting line in tests, not shown to beat it; for information only, not betting advice",
            "football_share": FOOTBALL_SHARE, "season": int(season), "week": int(week), "captured_at_utc": now.isoformat(timespec="seconds"), "games": games}
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{season}_w{week:02d}_{now:%Y%m%dT%H%M%SZ}.json"
    with open(path, "x") as fh:
        fh.write(json.dumps(body, indent=1) + "\n")
    return path


if __name__ == "__main__":
    saved = capture(load_config(), int(sys.argv[1]))
    print(saved.name if saved else "nothing new: neither forecast has moved")
