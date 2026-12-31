"""The weekly forward record: what QB2 and B0 say about upcoming games, saved BEFORE kickoff, with the reasons and the context a reader sees.

Informational: not the ledger, nothing official. A file is never overwritten; each run adds a new one, and a game's record is the LAST file saved before its kickoff.
The market is not read here (lines are saved separately by experiments/forward/save_lines.py, as a benchmark only).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..data.pregame import PregameData
from ..data.settings import load_data_cfg
from ..features import qb
from ..live import availability
from ..live.extra import name_key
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


class NothingToSave(ValueError):
    """No forecast file was written, and that is not a fault. `kind`: 'waiting' (results or statistics are not in the data yet) or 'unchanged'."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def split_stale(rows: list[dict], no_stats: set | None = None) -> tuple[list[dict], dict]:
    """(rows that may be forecast, {game_id: why it is withheld}). A team whose last finished game, or that game's play-by-play, is not in the data has an out-of-date
    rating, so its next game is withheld. Refuses when no game is left."""
    held = {}
    for r in rows:
        if any((r["missing_results"] or {}).values()):
            held[r["game_id"]] = "a team's last result is not in the data yet"
        elif no_stats and {r.get("home"), r.get("away")} & no_stats:
            held[r["game_id"]] = "the statistics of a team's last game are not in the data yet"
    if len(held) == len(rows):
        raise NothingToSave("waiting", f"nothing saved: all {len(rows)} games wait for a team's last result or statistics ({', '.join(list(held)[:4])}{', ...' if len(held) > 4 else ''}). "
                                       "Run `python -m nflpred data update` and `python -m nflpred data build` later")
    return [r for r in rows if r["game_id"] not in held], held


def without_statistics(done: pd.DataFrame, team_game: pd.DataFrame, season: int) -> set:
    """Teams whose latest finished game of the season has no play-by-play in the tables."""
    g = done[done["season"].astype(int) == season].sort_values("kickoff_utc")
    last = pd.concat([g[["game_id", "home_team"]].rename(columns={"home_team": "team"}), g[["game_id", "away_team"]].rename(columns={"away_team": "team"})]).groupby("team")["game_id"].agg(lambda x: max(x, key=list(g["game_id"]).index))
    have = set(zip(team_game["game_id"], team_game["team"]))
    return {t for t, gid in last.items() if (gid, t) not in have}


def sources(dcfg, dim_game: pd.DataFrame, depth: pd.DataFrame) -> list[dict]:
    """How old the data behind this file are: when each source file was last changed by its publisher and when we last confirmed our copy."""
    done = dim_game[dim_game["is_played"].fillna(False).astype(bool)]
    season = int(dim_game["season"].astype(int).max())
    covers = {"games": f"results through {pd.to_datetime(done['kickoff_utc'], utc=True).max():%Y-%m-%d}"}
    if len(depth):
        covers["depth_charts"] = f"charts through {pd.to_datetime(depth['known_at'], utc=True).max():%Y-%m-%d %H:%M} UTC"
    checks = {}
    if dcfg.source_checks.exists():
        for line in dcfg.source_checks.read_text().splitlines():
            c = json.loads(line)
            checks[c["key"]] = c["at"]
    out = []
    for source, file, what in (("games", "games.csv", "schedule and scores"), ("pbp", f"play_by_play_{season}.csv.gz", "play-by-play statistics"), ("injuries", f"injuries_{season}.csv", "injury reports"),
                               ("depth_charts", f"depth_charts_{season}.csv", "depth charts")):
        meta = dcfg.raw_dir / source / f"{file}.meta.json"
        m = json.loads(meta.read_text()) if meta.exists() else {}
        stamp = pd.to_datetime(m.get("last_modified"), utc=True, errors="coerce", format="%a, %d %b %Y %H:%M:%S GMT")
        out.append({"source": source, "what": what, "publisher": "nflverse", "updated_utc": None if pd.isna(stamp) else f"{stamp:%Y-%m-%dT%H:%M:%SZ}",
                    "checked_utc": max(filter(None, (checks.get(f"{source}/{file}"), m.get("checked_at"), m.get("fetched_at"))), default=None), "covers": covers.get(source)})
    return out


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


def _injuries(status: pd.DataFrame, rows: pd.DataFrame, game_id: str, team: str, extras: "Extras", kickoff: pd.Timestamp) -> dict:
    """Listed players who are out, doubtful or questionable, or missed practice. No usable report is "unknown", never "healthy"."""
    st = status[(status["game_id"] == game_id) & (status["team"] == team)]
    if st.empty or st["availability"].iloc[0] != "available":
        return {"known": False, "final": False, "due_utc": f"{pd.Timestamp(availability.final_report_due(kickoff)).tz_convert('UTC'):%Y-%m-%dT%H:%M:%SZ}", "players": []}
    r = rows[(rows["game_id"] == game_id) & (rows["team"] == team)]
    seen = pd.to_datetime(r["known_at"], utc=True).max()
    final = availability.is_final(kickoff, None if pd.isna(seen) else seen)
    order = {"Out": 0, "Doubtful": 1, "Questionable": 2, "Did not practice": 3}
    out = []
    for x in r.itertuples():
        label = REPORT.get(x.report_status) or ("Did not practice" if x.practice_status == "DNP" else None)
        if label:
            injury = x.report_primary_injury if isinstance(x.report_primary_injury, str) else x.practice_primary_injury
            state, why = availability.state(x.report_status if isinstance(x.report_status, str) else None, extras.roster.get(x.gsis_id), final)
            out.append({"name": x.full_name, "position": x.position_group, "status": label, "injury": injury if isinstance(injury, str) else None, "state": state, "why": why,
                        "second_source": extras.espn.get((team, name_key(x.full_name)))})
    return {"known": True, "final": final, "final_status": bool(r["report_status"].notna().any()), "due_utc": f"{pd.Timestamp(availability.final_report_due(kickoff)).tz_convert('UTC'):%Y-%m-%dT%H:%M:%SZ}",
            "first_seen_utc": None if pd.isna(seen) else f"{seen:%Y-%m-%dT%H:%M:%SZ}", "listed": int(len(r)), "players": sorted(out, key=lambda p: (order[p["status"]], str(p["name"])))}


@dataclass(frozen=True)
class Extras:
    """Context that is shown but never fed to the model: this week's roster statuses and ESPN's dated injury list."""
    roster: dict = field(default_factory=dict)              # gsis_id -> ACT, RES, INA ...
    espn: dict = field(default_factory=dict)                # (team, name key) -> Out, Questionable ...
    sources: tuple = ()


STALE_HOURS = {"injuries": 30, "depth_charts": 48, "weekly_rosters": 48, "pbp": 96}


def stage(kickoff: pd.Timestamp, now: datetime) -> str:
    """How close to kickoff this forecast was made."""
    hours = (kickoff - pd.Timestamp(now)).total_seconds() / 3600
    return "early" if hours > 72 else "midweek" if hours > 24 else "final"


def old_sources(found: list[dict], now: datetime) -> list[str]:
    """Sources whose newest file is older than it should be in season."""
    out = []
    for s in found:
        limit, t = STALE_HOURS.get(s["source"]), s["updated_utc"]
        if limit and t and (pd.Timestamp(now) - pd.Timestamp(t)).total_seconds() > 3600 * limit:
            out.append(f"{s['what']}: the newest file is from {t[:16].replace('T', ' ')} UTC")
    return out


ROSTER = {"RES": "reserve list, such as injured reserve", "INA": "inactive", "DEV": "practice squad", "CUT": "released", "PUP": "physically unable to perform list", "NWT": "not with the team"}


OUT = ("Out", "Injured Reserve", "Doubtful")


def backup(chart: pd.DataFrame, game_id: str, team: str, starter: str) -> str | None:
    """The next quarterback on the team's newest depth chart after `starter`."""
    r = chart[(chart["game_id"] == game_id) & (chart["team"] == team) & (chart["position_group"] == "QB") & (chart["gsis_id"] != starter) & chart["gsis_id"].notna()].sort_values("depth_rank")
    return r["gsis_id"].iloc[0] if len(r) else None


def warnings(game: dict) -> list[str]:
    """What a reader should know is missing or in doubt about this game's inputs."""
    out = []
    for side in ("home", "away"):
        t = game["teams"][side]
        q, i = t["quarterback"], t["injuries"]
        if not i["known"]:
            out.append(f"{game[side]}: no injury report for this week yet")
        if q["name"] is None:
            out.append(f"{game[side]}: the quarterback is unknown")
            continue
        if not q["started_last_game"]:
            out.append(f"{game[side]}: {q['name']} did not start the last game")
        if q.get("roster_status") not in (None, "ACT"):
            out.append(f"{game[side]}: {q['name']} is not on the active roster ({ROSTER.get(q['roster_status'], q['roster_status'])})")
        if q.get("second_source") in OUT:
            out.append(f"{game[side]}: ESPN lists {q['name']} as {q['second_source'].lower()}")
    return out


def differences(old: dict | None, new: dict) -> list[str]:
    """What a reader would want to know changed since the last saved file for these games; empty when nothing did."""
    if old is None:
        return ["first forecast for this week"]
    before, out = {g["game_id"]: g for g in old["games"]}, []
    for g in new["games"]:
        b, tag = before.get(g["game_id"]), f"{g['away']} at {g['home']}"
        if b is None:
            out.append(f"{tag}: first forecast")
            continue
        if b.get("stage") != g.get("stage"):                                       # every game gets an early, a midweek and a final file, even when nothing else moved
            out.append(f"{tag}: {g['stage']} forecast")
        if b.get("warnings", []) != g.get("warnings", []):
            out.append(f"{tag}: warnings")
        if b["kickoff_utc"] != g["kickoff_utc"]:
            out.append(f"{tag}: kickoff moved")
        for side in ("home", "away"):
            q0, q1 = b["teams"][side]["quarterback"], g["teams"][side]["quarterback"]
            if q0["name"] != q1["name"]:
                out.append(f"{tag}: {g[side]} quarterback {q0['name']} to {q1['name']}")
            elif q0["injury_status"] != q1["injury_status"]:
                out.append(f"{tag}: {q1['name']} injury status {q0['injury_status']} to {q1['injury_status']}")
            i0, i1 = b["teams"][side]["injuries"], g["teams"][side]["injuries"]
            if (i0["known"], i0.get("final"), [(p["name"], p["status"], p.get("state")) for p in i0["players"]]) != (i1["known"], i1.get("final"), [(p["name"], p["status"], p.get("state")) for p in i1["players"]]):
                out.append(f"{tag}: {g[side]} injury report")
        if any(abs((b["p_home_win"].get(m) or 0) - (p or 0)) >= 0.0005 for m, p in g["p_home_win"].items()):
            out.append(f"{tag}: probability {100 * b['p_home_win']['QB2']:.1f}% to {100 * g['p_home_win']['QB2']:.1f}% for {g['home']}")
    return out


def reasons(parts: pd.Series, p: float, neutral: bool) -> list[dict]:
    """The reader's factors for one game: each one's share of the logit, and how many points the home team's chance would change without it.
    On a neutral field nobody has home advantage, so the average home edge and its neutral-field correction are shown as one factor."""
    c = parts.astype(float).copy()
    if neutral:
        c["Setting"] += c["Home field"]
        c = c.drop("Home field")
    total = float(c.sum())
    return [{"factor": k, "logit": round(v, 5), "points": round(100 * (p - 1.0 / (1.0 + np.exp(-(total - v)))), 2)} for k, v in c.items()]


def check(body: dict, now: datetime | None = None) -> None:
    """The file's own sanity, before it is written: it can never be corrected afterwards. `now` is the moment of writing, a little after the capture began."""
    made = max(pd.Timestamp(body["captured_at_utc"]), pd.Timestamp(now or body["captured_at_utc"]))
    if not body["games"]:
        raise ValueError("no game in the forecast")
    for g in body["games"]:
        p = g["p_home_win"]["QB2"]
        if not (isinstance(p, float) and 0.02 < p < 0.98):
            raise ValueError(f"{g['game_id']}: probability {p} is missing or not believable")
        if (g["margin_home"] > 0) != (p > 0.5) and abs(g["margin_home"]) > 3:
            raise ValueError(f"{g['game_id']}: margin {g['margin_home']} and probability {p} point to different teams")
        if pd.Timestamp(g["kickoff_utc"]) <= made:
            raise ValueError(f"{g['game_id']}: already kicked off")
    if len({g["game_id"] for g in body["games"]}) != len(body["games"]):
        raise ValueError("a game appears twice")


def capture(cfg: Config, season: int, week: int | None = None, out: Path | None = None, extras: Extras | None = None, only_if_changed: bool = False) -> Path:
    """Save one file for the games of `week` (default: the next week) that have not kicked off. With `only_if_changed`, raise NothingToSave when the last file says the same."""
    now, extras = datetime.now(timezone.utc), extras or Extras()
    dcfg = load_data_cfg(cfg)
    pg = PregameData(cfg, dcfg)
    dg, tg, qg = pg.table("dim_game"), pg.table("team_game"), pg.table("qb_game")
    base = preview.preview_rows(cfg, baseline_artifact(cfg), dg, tg, now=now, season=season, week=week)
    done = dg[dg["is_played"].fillna(False).astype(bool)]
    base, held = split_stale(base, without_statistics(done, tg, season))
    base = {r["game_id"]: r for r in base}
    model, model_id = model_store.load(cfg, season)
    frame, ctx = model_store.build_frame(cfg, pg)
    ids = list(base)
    f = frame.set_index("game_id", drop=False).loc[ids]
    p, margin, parts = model.predict(f), model.margin(f), model.factors(f)
    state = qb.starter_state(ctx).set_index(["game_id", "side"])
    mix = qb.expected_starter_mixture(ctx).set_index(["game_id", "side"])
    prob = mix["p1"]
    chart_status, chart_rows = pg.depth_asof("final")
    chart = set(zip(*chart_status.loc[chart_status["availability"] == "available", ["game_id", "team"]].to_numpy().T))
    inj_status, inj_rows = pg.injuries_asof("final")
    players = pg.table("dim_player")
    names = dict(zip(players["gsis_id"], players["display_name"]))
    starts = qg[qg["started"].fillna(False).astype(bool)]
    sched = dg.set_index("game_id")
    full = dict(zip(pg.table("dim_team")["team"], pg.table("dim_team")["team_name"]))

    games = []
    for g in ids:
        r, b = f.loc[g], base[g]
        why = reasons(parts.loc[g], float(p[g]), bool(b["neutral_site"]))
        s = sched.loc[g]
        row = {"game_id": g, "kickoff_utc": b["kickoff_utc"], "home": b["home"], "away": b["away"], "stadium": s["stadium"] if isinstance(s["stadium"], str) else None,
               "neutral_site": bool(b["neutral_site"]), "division_game": bool(r["div_game"] == 1), "stage": stage(pd.Timestamp(b["kickoff_utc"]), now), "p_home_win": {"QB2": round(float(p[g]), 6), "B0": _num(b["p_home_win"], 6)},
               "margin_home": round(float(margin[g]), 3), "factors": why, "games_before_this_one": b["games_ahead"], "missing_results": b["missing_results"], "b0_status": b["status"],
               "rest_days_edge_home": _num(r["rest_diff"], 0), "inputs": {c: None if pd.isna(r[c]) else float(r[c]) for c in qb2.spec().features}, "teams": {}}
        for side in ("home", "away"):
            t = b[side]
            row["teams"][side] = {"team": t, "form": _form(done, t), "quarterback": _quarterback({**state.loc[(g, side)].to_dict(), "game_id": g}, prob[(g, side)], chart, names, starts, t, season),
                                  "injuries": _injuries(inj_status, inj_rows, g, t, extras, pd.Timestamp(b["kickoff_utc"]))}
            row["teams"][side]["quarterback"] |= {"roster_status": extras.roster.get(state.loc[(g, side), "c1"]), "second_source": extras.espn.get((t, name_key(names.get(state.loc[(g, side), "c1"], ""))))}
            q, mine = row["teams"][side]["quarterback"], starts[(starts["team"] == t) & (starts["season"] == season)].sort_values("week")["qb_id"]
            if q["name"] and len(mine) and not q["started_last_game"]:                   # the chart and the last game disagree: show both cases
                q["if_starts"] = [_if_starts(model, f.loc[[g]], ctx, side, float(mix.loc[(g, side), "e_value"]), who, names) for who in (state.loc[(g, side), "c1"], mine.iloc[-1])]
            elif q["name"] and q["second_source"] in OUT:                                 # another source rules the expected starter out: show the next one on the chart too
                nxt = backup(chart_rows, g, t, state.loc[(g, side), "c1"])
                if nxt in names:
                    q["if_starts"] = [_if_starts(model, f.loc[[g]], ctx, side, float(mix.loc[(g, side), "e_value"]), who, names) for who in (state.loc[(g, side), "c1"], nxt)]
        row["warnings"] = warnings(row)
        games.append(row)
    found = sources(dcfg, dg, pg.depth_asof("final")[1]) + list(extras.sources)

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
            "withheld": held, "sources": found, "old_sources": old_sources(found, now),
            "last_result_utc": pd.to_datetime(done["kickoff_utc"], utc=True).max().strftime("%Y-%m-%dT%H:%M:%SZ"),
            **code_state(cfg.paths.root),
            "data_sha256": {n: sha256_file(dcfg.core_dir / f"{n}.csv.gz") for n in ("dim_game", "team_game", "qb_game", "depth_chart", "injury_report")}}
    folder = out or record_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    body = {**head, "games": games, "teams": teams}
    last = [c for c in load_captures(folder) if c.get("schema", 1) >= 2 and (c["season"], c["week"]) == (season, head["week"])]
    body["changes"] = differences(last[-1] if last else None, body)
    if only_if_changed and not body["changes"]:
        raise NothingToSave("unchanged", f"no new file: nothing has changed since {last[-1]['file']}")
    check(body, datetime.now(timezone.utc))
    path = folder / f"{season}_w{head['week']:02d}_{now:%Y%m%dT%H%M%SZ}.json"
    text = json.dumps(body, separators=(",", ":"), allow_nan=False) + "\n"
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
