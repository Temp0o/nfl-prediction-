"""Build the web page: one self-contained HTML file made only from saved files (the three kinds of saved forecasts, the ledger, the test reports), final scores and facts about the teams.

The page computes no prediction. Every probability shown is read from a file that was saved before the game's kickoff.
"""
from __future__ import annotations

import base64
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..data.pregame import PregameData
from ..data.settings import load_data_cfg
from ..combined import live as combined
from ..market import live as market
from . import facts, forward

HERE = Path(__file__).resolve().parent
KEEP = ("game_id", "kickoff_utc", "home", "away", "stadium", "neutral_site", "division_game", "p_home_win", "margin_home", "factors", "teams", "games_before_this_one", "missing_results", "captured_at_utc",
        "stage", "warnings")
ASSETS = ("manifest.webmanifest", "icon-180.png", "icon-192.png", "icon-512.png")
LAST = (50, 100, 200)
BANDS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 1.0)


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


def options(root: Path) -> dict:
    """How the three options did on the same past games, 2011-2021: the saved per-game forecasts of round 6 (development seasons), counted here. The combined one was never scored on 2022-2023."""
    d = pd.read_csv(root / "experiments" / "phase3" / "round6" / "round6_market_per_game.csv.gz")
    out = {"games": len(d), "seasons": [int(d["season"].min()), int(d["season"].max())]}
    y, line = d["y"] == 1, d["market"] > 0.5
    for name, col in (("football", "N1h"), ("line", "market"), ("both", "blend_10")):
        p = d[col].to_numpy()
        sure, right = np.maximum(p, 1 - p), ((p > 0.5) == y).to_numpy()
        place = pd.Series(sure).groupby([d["season"], d["week"]]).rank(ascending=False, method="first").to_numpy()
        n, k = len(d), int(right.sum())
        mid, half = (k + 1.92) / (n + 3.84), 1.96 * np.sqrt(k * (n - k) / n + 0.96) / (n + 3.84)                         # Wilson
        out[name] = {"games": n, "correct": k, "accuracy": round(k / n, 4), "ci95": [round(mid - half, 4), round(mid + half, 4)],
                     "logloss": round(float(-np.mean(np.where(y, np.log(p), np.log(1 - p)))), 4),
                     "bands": [{"from": a, "to": b, "games": int(m.sum()), "correct": int(right[m].sum())} for a, b in zip(BANDS, BANDS[1:]) for m in [(sure >= a) & ((sure < b) | (b == 1))]],
                     "top": {str(t): {"games": int((place <= t).sum()), "correct": int(right[place <= t].sum())} for t in (1, 3, 5)}}
    same = ((d["N1h"] > 0.5) == line).to_numpy()
    out["agree"], out["disagree"] = ({"games": int(m.sum()), "line_correct": int((line == y)[m].sum())} for m in (same, ~same))
    return out


def history(captures: list[dict], read=lambda g: g["p_home_win"].get("QB2") if isinstance(g["p_home_win"], dict) else g["p_home_win"]) -> dict[str, list[dict]]:
    """Every forecast saved for a game before its kickoff, oldest first; a repeat that says the same within the same stage is left out."""
    out: dict[str, list[dict]] = {}
    for c in captures:
        for g in c["games"]:
            if read(g) is None or pd.Timestamp(c["captured_at_utc"]) >= pd.Timestamp(g["kickoff_utc"]):
                continue
            x = {"at": c["captured_at_utc"], "p": read(g), "stage": forward.stage(pd.Timestamp(g["kickoff_utc"]), pd.Timestamp(c["captured_at_utc"]))}
            seen = out.setdefault(g["game_id"], [])
            if not seen or (round(seen[-1]["p"], 3), seen[-1]["stage"]) != (round(x["p"], 3), x["stage"]):
                seen.append(x)
    return out


def scoreboard(games: list[dict]) -> list[dict]:
    """The forward record per track and model: all saved picks, and the last 50, 100 and 200 finished games once there are that many."""
    done = sorted((g for g in games if g.get("final")), key=lambda g: (g["kickoff_utc"], g["game_id"]))
    out = []
    for track, model, name in (("C", "combined", "Both combined"), ("B", "market", "Betting line"), ("A", "QB2", "Football model"), ("A", "B0", "Older football model")):
        mine = [g for g in done if g["p_home_win"].get(model) is not None and g["final"]["home"] != g["final"]["away"]]
        season = max((g["season"] for g in done), default=None)
        out.append({"track": track, "model": model, "name": name, "all": tally(mine, model), "season": tally([g for g in mine if g["season"] == season], model),
                    **{f"last{n}": tally(mine[-n:], model) if len(mine) >= n else None for n in LAST}})
    return out


def judge(g: dict) -> dict:
    """The game with all its saved forecasts side by side, for counting right and wrong."""
    more = {k: g[s]["p_home_win"] for k, s in (("market", "line"), ("combined", "both")) if g.get(s) and g[s]["p_home_win"] is not None}
    return {**g, "p_home_win": {**g["p_home_win"], **more}}


def payload(cfg: Config, captures: list[dict], ledger: dict, final: dict, track: dict, now: datetime, lines: list[dict] | None = None, mixed: list[dict] | None = None,
            about: dict | None = None, weather: dict | None = None) -> dict:
    """The page's data. A week comes from the forward captures if there are any for it, else from B0's ledger entries once every game of it is over."""
    rich = [c for c in captures if c.get("schema", 1) >= 2]
    if not rich:
        raise FileNotFoundError("no saved forecasts yet: run `python -m nflpred ui capture` first")
    season = rich[-1]["season"]
    rec = {g: r for g, r in forward.of_record([c for c in rich if c["season"] == season]).items()}
    covered = {r["week"] for r in rec.values()}
    old = {g: r for g, r in ledger.items() if r["week"] not in covered}
    done_weeks = {w for w in {r["week"] for r in old.values()} if all(g in final for g, r in old.items() if r["week"] == w)}
    lined, both, moves = market.of_record(lines or []), combined.of_record(mixed or []), history([c for c in rich if c["season"] == season])
    line_moves, both_moves = history(lines or []), history(mixed or [])
    about, weather = about or {}, weather or {}
    weeks = []
    for w in sorted(covered | done_weeks):
        src = rec if w in covered else old
        games = [{**{k: r[k] for k in KEEP if k in r}, "final": final.get(g)} for g, r in src.items() if r["week"] == w]
        games.sort(key=lambda r: (r["kickoff_utc"], r["game_id"]))
        for g in games:
            m = lined.get(g["game_id"])
            g["line"] = None if m is None or m["p_home_win"] is None else {k: m[k] for k in ("p_home_win", "margin_home", "basis", "captured_at_utc", "lines_fetched_at_utc", "total_line") if k in m} | {"moves": line_moves.get(g["game_id"], [])}
            b = both.get(g["game_id"])
            g["both"] = None if b is None else {"p_home_win": b["p_home_win"], "captured_at_utc": b["captured_at_utc"], "moves": both_moves.get(g["game_id"], [])}
            g["about"], g["weather"] = about.get("games", {}).get(g["game_id"]), weather.get(g["game_id"])
            g["history"] = moves.get(g["game_id"], [])
        model = "QB2" if w in covered else "B0"
        weeks.append({"week": int(w), "model": model, "games": games,
                      "tally": {m: tally([judge(g) for g in games], m) for m in (("QB2", "B0", "market", "combined") if model == "QB2" else ("B0",))}})
    every = [g for w in weeks for g in w["games"]]
    judged = [{**judge(g), "season": season} for g in every]
    earlier = {g: r for g, r in forward.of_record([c for c in rich if c["season"] != season]).items()}
    judged += [{"game_id": g, "season": r["season"], "kickoff_utc": r["kickoff_utc"], "final": final.get(g),
                "p_home_win": judge({"p_home_win": r["p_home_win"], "line": lined.get(g), "both": both.get(g)})["p_home_win"]} for g, r in earlier.items()]
    last = rich[-1]
    return {"built_at_utc": now.isoformat(timespec="seconds"), "season": season, "weeks": weeks, "season_tally": {m: tally(every, m) for m in ("QB2", "B0")},
            "teams": last["teams"], "captured_at_utc": last["captured_at_utc"], "last_result_utc": last["last_result_utc"], "models": last["models"], "margin_sd": last["margin_sd"],
            "scoreboard": scoreboard(judged), "line_model": max([market.MODEL, *(m.get("model", "") for m in lined.values())]), "both_model": max([combined.MODEL, *(b.get("model", "") for b in both.values())]), "options": options(cfg.paths.root), "scores": about.get("scores", {}), "held": about.get("held", []), "figures": about.get("figures", []),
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
    games = PregameData(cfg, load_data_cfg(cfg)).table("dim_game")
    final = {g: r for s in {c["season"] for c in captures if c.get("schema", 1) >= 2} for g, r in results(games, s).items()}
    track = json.loads((cfg.paths.root / "experiments" / "qb2" / "track_record.json").read_text())
    path = out or page_path(cfg)
    ledger = forward.ledger_record(cfg, season)
    wanted = {**ledger, **forward.of_record([c for c in captures if c.get("schema", 1) >= 2 and c["season"] == season])}
    try:                                                                         # facts are context: without them the forecasts are still shown, and the page says so
        about = facts.gather(cfg, [{**g, "game_id": k} for k, g in wanted.items()], season)
    except Exception as ex:
        print(f"the team facts could not be put together: {type(ex).__name__}: {ex}")
        about = {}
    folder = combined.record_dir(cfg)
    sky = cfg.paths.root / "experiments" / "live" / f"weather_{season}.json"
    weather = json.loads(sky.read_text()).get("games", {}) if sky.exists() else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(payload(cfg, captures, ledger, final, track, datetime.now(timezone.utc), market.load(market.record_dir(cfg)), combined.load(folder) if folder.exists() else [], about, weather)), encoding="utf-8")
    for a in ASSETS:                                                             # so that the page can be put on a phone's home screen
        shutil.copyfile(HERE / "app" / a, path.with_name(a))
    return path
