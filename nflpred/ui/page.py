"""Build the web page: one self-contained HTML file made only from saved files (forward captures, the ledger, track_record.json) and final scores.

The page computes no prediction. Every probability shown is read from a file that was saved before the game's kickoff.
"""
from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..data.pregame import PregameData
from ..data.settings import load_data_cfg
from . import forward

HERE = Path(__file__).resolve().parent
KEEP = ("game_id", "kickoff_utc", "home", "away", "stadium", "neutral_site", "division_game", "p_home_win", "margin_home", "factors", "teams", "games_before_this_one", "missing_results", "captured_at_utc",
        "stage", "warnings")


def page_path(cfg: Config) -> Path:
    return cfg.paths.root / "site" / "index.html"


def results(dim_game: pd.DataFrame, season: int) -> dict:
    d = dim_game[(dim_game["season"] == season) & dim_game["is_played"].fillna(False).astype(bool)]
    return {r.game_id: {"home": int(r.home_score), "away": int(r.away_score)} for r in d.itertuples()}


def tally(games: list[dict], model: str) -> dict:
    """Right and wrong picks of `model` over finished games it was saved for. Ties count as neither."""
    y, p, ties = [], [], 0
    for g in games:
        q = g["p_home_win"].get(model)
        if q is None or not g.get("final"):
            continue
        m = g["final"]["home"] - g["final"]["away"]
        if m == 0:
            ties += 1
            continue
        y.append(float(m > 0)), p.append(q)
    y, p = np.array(y), np.array(p)
    if not len(y):
        return {"games": 0, "ties": ties}
    return {"games": len(y), "correct": int(((p > 0.5) == (y == 1)).sum()), "ties": ties, "logloss": round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 4),
            "brier": round(float(np.mean((p - y) ** 2)), 4), "mean_confidence": round(float(np.maximum(p, 1 - p).mean()), 4)}


def payload(cfg: Config, captures: list[dict], ledger: dict, final: dict, track: dict, now: datetime) -> dict:
    """The page's data. A week comes from the forward captures if there are any for it, else from B0's ledger entries once every game of it is over."""
    rich = [c for c in captures if c.get("schema", 1) >= 2]
    if not rich:
        raise FileNotFoundError("no saved forecasts yet: run `python -m nflpred ui capture` first")
    season = rich[-1]["season"]
    rec = {g: r for g, r in forward.of_record([c for c in rich if c["season"] == season]).items()}
    covered = {r["week"] for r in rec.values()}
    old = {g: r for g, r in ledger.items() if r["week"] not in covered}
    done_weeks = {w for w in {r["week"] for r in old.values()} if all(g in final for g, r in old.items() if r["week"] == w)}
    weeks = []
    for w in sorted(covered | done_weeks):
        src = rec if w in covered else old
        games = [{**{k: r[k] for k in KEEP if k in r}, "final": final.get(g)} for g, r in src.items() if r["week"] == w]
        games.sort(key=lambda r: (r["kickoff_utc"], r["game_id"]))
        model = "QB2" if w in covered else "B0"
        weeks.append({"week": int(w), "model": model, "games": games, "tally": {m: tally(games, m) for m in (("QB2", "B0") if model == "QB2" else ("B0",))}})
    every = [g for w in weeks for g in w["games"]]
    last = rich[-1]
    return {"built_at_utc": now.isoformat(timespec="seconds"), "season": season, "weeks": weeks, "season_tally": {m: tally(every, m) for m in ("QB2", "B0")},
            "teams": last["teams"], "captured_at_utc": last["captured_at_utc"], "last_result_utc": last["last_result_utc"], "models": last["models"], "margin_sd": last["margin_sd"],
            "track": track, "sources": last.get("sources", []), "old_sources": last.get("old_sources", []), "withheld": last.get("withheld", {})}


def render(data: dict) -> str:
    """The template with its fonts and data built in. `<` is escaped so that no value can close the script element."""
    html = (HERE / "template.html").read_text(encoding="utf-8")
    for w in (600, 700):
        html = html.replace(f"@@FONT{w}@@", base64.b64encode((HERE / "fonts" / f"BarlowCondensed-{w}-latin.woff2").read_bytes()).decode())
    text = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return html.replace("@@DATA@@", text)


def build(cfg: Config, out: Path | None = None) -> Path:
    captures = forward.load_captures(forward.record_dir(cfg))
    season = max((c["season"] for c in captures if c.get("schema", 1) >= 2), default=None)
    if season is None:
        raise FileNotFoundError("no saved forecasts yet: run `python -m nflpred ui capture` first")
    final = results(PregameData(cfg, load_data_cfg(cfg)).table("dim_game"), season)
    track = json.loads((cfg.paths.root / "experiments" / "qb2" / "track_record.json").read_text())
    path = out or page_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(payload(cfg, captures, forward.ledger_record(cfg, season), final, track, datetime.now(timezone.utc))), encoding="utf-8")
    return path
