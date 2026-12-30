"""The weekly forward record: what QB2 and B0 say about upcoming games, saved BEFORE kickoff, with the reasons and the context a reader sees.

Informational: not the ledger, nothing official. A file is never overwritten; each run adds a new one, and a game's record is the LAST file saved before its kickoff.
The market is not read here (lines are saved separately by experiments/forward/save_lines.py, as a benchmark only).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..data.pregame import PregameData
from ..data.settings import load_data_cfg
from ..features import qb
from ..models import qb2
from ..provenance import sha256_file
from ..serving import preview, registry
from ..serving.ledger import Ledger, LedgerPolicy
from ..serving_config import load_serving_config
from . import model_store

SCHEMA = 2
REPORT = {"OUT": "Out", "DOUBTFUL": "Doubtful", "QUESTIONABLE": "Questionable"}


def record_dir(cfg: Config) -> Path:
    return cfg.paths.root / "experiments" / "forward"


def baseline_artifact(cfg: Config):
    """The frozen B0 artifact named by the primary ledger's registration (read only)."""
    sc = load_serving_config()
    led = Ledger(sc.ledger_file("primary"), LedgerPolicy("primary", (sc.primary_model,), sc.official_enabled, sc.write_tolerance_seconds, 90))
    regs = led.registrations()
    return registry.load_artifact(cfg.paths.experiments / "models", regs[-1]["model_id"])


def code_state(root: Path) -> dict:
    """What code made a file: the commit, whether tracked or new files under nflpred/ differed from it, and a fingerprint of the code itself."""
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=root).stdout.strip()  # noqa: E731
    h = hashlib.sha256()
    for f in sorted((root / "nflpred").rglob("*.py")):
        h.update(f.relative_to(root).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return {"code_commit": git("rev-parse", "HEAD") or None, "code_changed_since_commit": bool(git("status", "--porcelain", "--", "nflpred")), "code_sha256": h.hexdigest()}


def refuse_stale(rows: list[dict]) -> None:
    """A team with a finished game that is not in the data has an out-of-date rating: refuse to save a forecast made from it."""
    late = [r["game_id"] for r in rows if any((r["missing_results"] or {}).values())]
    if late:
        raise ValueError(f"nothing saved: {len(late)} of {len(rows)} games involve a team whose last result is not in the data yet ({', '.join(late[:4])}{', ...' if len(late) > 4 else ''}). "
                         "Run `python -m nflpred data update` and `python -m nflpred data build`, then try again")


def _num(x, digits=4):
    return None if x is None or pd.isna(x) else round(float(x), digits)


def _form(done: pd.DataFrame, team: str, n: int = 5) -> list[dict]:
    """The team's last n finished games, newest first."""
    g = done[(done["home_team"] == team) | (done["away_team"] == team)].sort_values("kickoff_utc").tail(n)
    out = []
    for r in g.iloc[::-1].itertuples():
        home = r.home_team == team
        out.append({"season": int(r.season), "week": int(r.week), "opponent": r.away_team if home else r.home_team, "home": bool(home),
                    "for": int(r.home_score if home else r.away_score), "against": int(r.away_score if home else r.home_score)})
    return out


def _record(done: pd.DataFrame, team: str, season: int) -> dict:
    g = done[(done["season"] == season) & (done["game_type"] == "REG") & ((done["home_team"] == team) | (done["away_team"] == team))]
    m = np.where(g["home_team"] == team, g["home_score"] - g["away_score"], g["away_score"] - g["home_score"]).astype(float)
    return {"won": int((m > 0).sum()), "lost": int((m < 0).sum()), "tied": int((m == 0).sum()), "margin_per_game": _num(m.mean(), 1) if len(m) else None}


def _epa(tg: pd.DataFrame, team: str, season: int, last: int | None = None) -> dict:
    """Expected points added per play, for and against, this season (or its last n games)."""
    g = tg[(tg["team"] == team) & (tg["season"] == season)].sort_values("week")
    g = g.tail(last) if last else g
    out = {}
    for side in ("off", "def"):
        n = g[f"{side}_dropback_n"].sum() + g[f"{side}_rush_n"].sum()
        out[side] = _num((g[f"{side}_dropback_epa_sum"].sum() + g[f"{side}_rush_epa_sum"].sum()) / n, 3) if n > 0 else None
    return out


def _quarterback(state: dict, prob: float, chart: set, names: dict, starts: pd.DataFrame, team: str, season: int) -> dict:
    who = state["c1"]
    s = starts[(starts["team"] == team) & (starts["season"] == season)].sort_values("week")
    last = s["qb_id"].iloc[-1] if len(s) else None
    known = who is not None and not pd.isna(who)
    return {"name": names.get(who) if known else None, "chance_to_start": _num(prob, 3), "source": "depth chart" if (state["game_id"], team) in chart else "last game's starter",
            "injury_status": state["category"], "starts_this_season": int((s["qb_id"] == who).sum()) if known else 0, "team_games": int(len(s)),
            "started_last_game": bool(known and last == who), "last_starter": names.get(last)}


def _if_starts(model: qb2.Fitted, row: pd.DataFrame, ctx, side: str, current: float, who: str, names: dict) -> dict:
    """What the model would say if `who` were certain to start for `side`: both quarterback columns move by the same difference in value. Hypothetical."""
    v = float(qb.value_lookup(ctx, [who], row["cutoff_utc"])["value"].iloc[0])
    d = (v - current) * (1.0 if side == "home" else -1.0)
    alt = row.assign(qb_exp_value_diff=row["qb_exp_value_diff"] + d, qb_change_diff=row["qb_change_diff"] + d)
    return {"name": names.get(who), "p_home_win": _num(model.predict(alt).iloc[0])}


def _injuries(status: pd.DataFrame, rows: pd.DataFrame, game_id: str, team: str) -> dict:
    """Listed players who are out, doubtful or questionable, or missed practice. No usable report is "unknown", never "healthy"."""
    st = status[(status["game_id"] == game_id) & (status["team"] == team)]
    if st.empty or st["availability"].iloc[0] != "available":
        return {"known": False, "players": []}
    r = rows[(rows["game_id"] == game_id) & (rows["team"] == team)]
    order = {"Out": 0, "Doubtful": 1, "Questionable": 2, "Did not practice": 3}
    out = []
    for x in r.itertuples():
        label = REPORT.get(x.report_status) or ("Did not practice" if x.practice_status == "DNP" else None)
        if label:
            injury = x.report_primary_injury if isinstance(x.report_primary_injury, str) else x.practice_primary_injury
            out.append({"name": x.full_name, "position": x.position_group, "status": label, "injury": injury if isinstance(injury, str) else None})
    return {"known": True, "final_status": bool(r["report_status"].notna().any()), "listed": int(len(r)), "players": sorted(out, key=lambda p: (order[p["status"]], str(p["name"])))}


def reasons(parts: pd.Series, p: float, neutral: bool) -> list[dict]:
    """The reader's factors for one game: each one's share of the logit, and how many points the home team's chance would change without it.
    On a neutral field nobody has home advantage, so the average home edge and its neutral-field correction are shown as one factor."""
    c = parts.astype(float).copy()
    if neutral:
        c["Setting"] += c["Home field"]
        c = c.drop("Home field")
    total = float(c.sum())
    return [{"factor": k, "logit": round(v, 5), "points": round(100 * (p - 1.0 / (1.0 + np.exp(-(total - v)))), 2)} for k, v in c.items()]


def capture(cfg: Config, season: int, week: int | None = None, out: Path | None = None) -> Path:
    """Save one file for the games of `week` (default: the next week) that have not kicked off."""
    now = datetime.now(timezone.utc)
    dcfg = load_data_cfg(cfg)
    pg = PregameData(cfg, dcfg)
    dg, tg, qg = pg.table("dim_game"), pg.table("team_game"), pg.table("qb_game")
    base = preview.preview_rows(cfg, baseline_artifact(cfg), dg, tg, now=now, season=season, week=week)
    refuse_stale(base)
    base = {r["game_id"]: r for r in base}
    model, model_id = model_store.load(cfg, season)
    frame, ctx = model_store.build_frame(cfg, pg)
    ids = list(base)
    f = frame.set_index("game_id", drop=False).loc[ids]
    p, margin, parts = model.predict(f), model.margin(f), model.factors(f)
    state = qb.starter_state(ctx).set_index(["game_id", "side"])
    mix = qb.expected_starter_mixture(ctx).set_index(["game_id", "side"])
    prob = mix["p1"]
    chart_status = pg.depth_asof("final")[0]
    chart = set(zip(*chart_status.loc[chart_status["availability"] == "available", ["game_id", "team"]].to_numpy().T))
    inj_status, inj_rows = pg.injuries_asof("final")
    players = pg.table("dim_player")
    names = dict(zip(players["gsis_id"], players["display_name"]))
    starts = qg[qg["started"].fillna(False).astype(bool)]
    done = dg[dg["is_played"].fillna(False).astype(bool)]
    sched = dg.set_index("game_id")
    full = dict(zip(pg.table("dim_team")["team"], pg.table("dim_team")["team_name"]))

    games = []
    for g in ids:
        r, b = f.loc[g], base[g]
        why = reasons(parts.loc[g], float(p[g]), bool(b["neutral_site"]))
        s = sched.loc[g]
        row = {"game_id": g, "kickoff_utc": b["kickoff_utc"], "home": b["home"], "away": b["away"], "stadium": s["stadium"] if isinstance(s["stadium"], str) else None,
               "neutral_site": bool(b["neutral_site"]), "division_game": bool(r["div_game"] == 1), "p_home_win": {"QB2": round(float(p[g]), 6), "B0": _num(b["p_home_win"], 6)},
               "margin_home": round(float(margin[g]), 3), "factors": why, "games_before_this_one": b["games_ahead"], "missing_results": b["missing_results"], "b0_status": b["status"],
               "rest_days_edge_home": _num(r["rest_diff"], 0), "inputs": {c: None if pd.isna(r[c]) else float(r[c]) for c in qb2.spec().features}, "teams": {}}
        for side in ("home", "away"):
            t = b[side]
            row["teams"][side] = {"team": t, "form": _form(done, t), "quarterback": _quarterback({**state.loc[(g, side)].to_dict(), "game_id": g}, prob[(g, side)], chart, names, starts, t, season),
                                  "injuries": _injuries(inj_status, inj_rows, g, t)}
            q, mine = row["teams"][side]["quarterback"], starts[(starts["team"] == t) & (starts["season"] == season)].sort_values("week")["qb_id"]
            if q["name"] and len(mine) and not q["started_last_game"]:                   # the chart and the last game disagree: show both cases
                q["if_starts"] = [_if_starts(model, f.loc[[g]], ctx, side, float(mix.loc[(g, side), "e_value"]), who, names) for who in (state.loc[(g, side), "c1"], mine.iloc[-1])]
        games.append(row)

    latest = frame[frame["season"] == season].sort_values("kickoff_utc")
    upcoming = latest[~latest["game_id"].isin(done["game_id"])]
    ratings = {}
    for r in upcoming.itertuples():                                              # a team's rating as of its next game
        for side in ("home", "away"):
            ratings.setdefault(sched.loc[r.game_id, f"{side}_team"], {"points": _num(getattr(r, f"score_margin_r_{side}"), 2), "elo": _num(getattr(r, f"elo_{side}"), 0)})
    teams = [{"team": t, "name": full.get(t, t), "rating": ratings.get(t, {}).get("points"), "elo": ratings.get(t, {}).get("elo"), "record": _record(done, t, season),
              "form": _form(done[done["season"] == season], t), "epa_season": _epa(tg, t, season), "epa_last5": _epa(tg, t, season, 5)} for t in sorted(full)]
    head = {"schema": SCHEMA, "captured_at_utc": now.isoformat(timespec="seconds"), "season": int(season), "week": int(f["week"].iloc[0]),
            "status": "informational: saved before kickoff, not official, not in the ledger",
            "models": {"QB2": model_id, "B0": baseline_artifact(cfg).model_id}, "margin_sd": round(model.margin_sd, 3),
            "last_result_utc": pd.to_datetime(done["kickoff_utc"], utc=True).max().strftime("%Y-%m-%dT%H:%M:%SZ"),
            **code_state(cfg.paths.root),
            "data_sha256": {n: sha256_file(dcfg.core_dir / f"{n}.csv.gz") for n in ("dim_game", "team_game", "qb_game", "depth_chart", "injury_report")}}
    folder = out or record_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{season}_w{head['week']:02d}_{now:%Y%m%dT%H%M%SZ}.json"
    text = json.dumps({**head, "games": games, "teams": teams}, indent=1, allow_nan=False) + "\n"
    with open(path, "x") as fh:
        fh.write(text)
    return path


def load_captures(folder: Path) -> list[dict]:
    """Every saved file, oldest first, schema 1 (probabilities only) and 2."""
    files = [p for p in folder.glob("[0-9]*_w*_*.json") if "_market_" not in p.name]
    return sorted((json.loads(p.read_text()) | {"file": p.name} for p in files), key=lambda d: d["captured_at_utc"])


def of_record(captures: list[dict]) -> dict:
    """{game_id: {..., captured_at_utc, file}}: for each game the last file saved strictly before its kickoff."""
    out = {}
    for c in captures:
        for g in c["games"]:
            if pd.Timestamp(c["captured_at_utc"]) < pd.Timestamp(g["kickoff_utc"]):
                out[g["game_id"]] = {**g, "captured_at_utc": c["captured_at_utc"], "file": c["file"], "season": c["season"], "week": c["week"]}
    return out


def ledger_record(cfg: Config, season: int) -> dict:
    """{game_id: {...}} of B0's provisional entries for the season in the primary ledger (read only), the last one issued before kickoff."""
    path = load_serving_config().ledger_file("primary")
    out = {}
    for line in Path(path).read_text().splitlines():
        e = json.loads(line)
        if e.get("kind") != "prediction":
            continue
        q = e["prediction"]
        if int(q["season"] if "season" in q else q["game_id"][:4]) == season and pd.Timestamp(q["issued_at"]) < pd.Timestamp(q["kickoff_utc"]):
            home, away = q["game_id"].split("_")[3], q["game_id"].split("_")[2]
            out[q["game_id"]] = {"game_id": q["game_id"], "week": int(q["game_id"].split("_")[1]), "season": season, "home": home, "away": away, "kickoff_utc": q["kickoff_utc"],
                                 "p_home_win": {"B0": float(q["p_home_win"])}, "margin_home": float(q["margin_mean"]), "captured_at_utc": q["issued_at"],
                                 "games_before_this_one": {"home": int(q["games_ahead_home"]), "away": int(q["games_ahead_away"])}}
    return out
