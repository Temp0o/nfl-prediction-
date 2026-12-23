"""A read-only look at the model's picks for upcoming games, from the tables currently on disk.

A preview is NOT a prediction of record. It writes nothing (no snapshot, no horizon file, nothing under experiments/), it is never official or
provisional in the ledger sense, and every rendering says so. It uses the same artifact, as-of context, feature extracts and input guard as the
ledger path, so for the same tables and the same `as_of` its numbers equal a dry-run issue.

Freshness is judged from the schedule, not asserted: a game that should have finished by now but has no result in the tables is counted as
missing for both of its teams, and the rows that depend on it are flagged so stale data cannot pass as current.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from ..config import Config
from ..features import pit
from ..features import provenance as prov
from ..features.availability import PHASE1_RULE
from ..features.config import load_phase2_config
from ..predictions.artifact import ModelArtifact
from ..predictions.engine import check_inputs, predict_from_extract
from ..predictions.status import kickoff_listed_late, plausible_kickoff
from ..predictions.types import utc
from .extract import build_extracts

EASTERN = ZoneInfo("America/New_York")
# A game whose kickoff is this far in the past should have a result in up-to-date tables (the longest games, with overtime and delays, are shorter).
FINISHED_AFTER = pd.Timedelta(hours=8)


class PreviewError(ValueError):
    """The request cannot be answered from these tables (no upcoming game matches it, or the model cannot serve the season)."""


def missing_results(dim_game: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Games that kicked off long enough ago to be over but have no result in the tables: the data is stale for both teams."""
    ko = pd.to_datetime(dim_game["kickoff_utc"], utc=True)
    played = dim_game["is_played"].fillna(False).astype(bool)
    return dim_game.loc[(ko + FINISHED_AFTER < pd.Timestamp(now)) & ~played, ["game_id", "season", "week", "home_team", "away_team", "kickoff_utc"]]


def select_week(upcoming: pd.DataFrame, season: int | None, week: int | None, all_weeks: bool) -> pd.DataFrame:
    """The upcoming games to show: a named week, everything left, or (default) the earliest week that still has a game to play."""
    u = upcoming
    if season is not None:
        u = u[u["season"] == season]
    if week is not None:
        u = u[u["week"] == week]
    if u.empty:
        raise PreviewError("no upcoming game matches (season/week already played, or not in the schedule you have; try `data update`)")
    if week is None and not all_weeks:
        first = u.sort_values("kickoff_utc").iloc[0]
        u = u[(u["season"] == first["season"]) & (u["week"] == first["week"])]
    return u.sort_values(["kickoff_utc", "game_id"], kind="stable")


def home_stadiums(dim_game: pd.DataFrame) -> dict:
    """(season, team) -> the stadium the team plays its home games in that season (the most common one among its non-neutral home games)."""
    d = dim_game[~dim_game["neutral_site"].fillna(False).astype(bool)].dropna(subset=["stadium_id"])
    top = d.groupby(["season", "home_team"])["stadium_id"].agg(lambda s: s.value_counts().idxmax())
    return {(int(season), str(team)): str(stadium) for (season, team), stadium in top.items()}


def preview_rows(cfg: Config, art: ModelArtifact, dim_game: pd.DataFrame, team_game: pd.DataFrame, *, now: datetime,
                 season: int | None = None, week: int | None = None, all_weeks: bool = False) -> list[dict]:
    """One dict per shown game, in kickoff order. `status` is "ok" or "withheld" (the input guard refused it; `why` says why)."""
    now = utc(now)
    ctx = pit.make_asof_context(dim_game, now, load_phase2_config(), cfg.asof, PHASE1_RULE, team_game=team_game)
    if ctx.targets.empty:
        raise PreviewError("no upcoming games in the schedule you have; try `data update`")
    shown = select_week(ctx.targets, season, week, all_weeks)
    target_season = int(art.train["target_season"])
    later = sorted({int(s) for s in shown["season"] if int(s) != target_season})
    if later:
        raise PreviewError(f"model {art.model_id} is fitted to serve season {target_season}, not {later}: "
                           "fit and register a new model first (docs/OPERATOR_GUIDE.md)")
    witness = prov.schedule_witness(dim_game, None, list(ctx.targets["game_id"]))
    extracts = build_extracts(ctx, art.features, witness)
    stale = missing_results(dim_game, now)
    stadiums = home_stadiums(dim_game)
    rows = []
    for g in shown.itertuples(index=False):
        ex = extracts[g.game_id]
        notes, why = check_inputs(art, ex, now)
        ko = pd.Timestamp(g.kickoff_utc)
        venue = ex["schedule"].get("stadium_id")
        neutral = bool(ex["schedule"].get("neutral_site"))
        at_home = [str(t) for t in (g.home_team, g.away_team) if neutral and stadiums.get((int(g.season), str(t))) == venue]
        earlier = stale[(stale["season"] == g.season) & (pd.to_datetime(stale["kickoff_utc"], utc=True) < ko)]
        missing = {side: int(((earlier["home_team"] == team) | (earlier["away_team"] == team)).sum())
                   for side, team in (("home", g.home_team), ("away", g.away_team))}
        row = {"game_id": g.game_id, "season": int(g.season), "week": int(g.week), "home": str(g.home_team), "away": str(g.away_team),
               "kickoff_utc": ko.strftime("%Y-%m-%dT%H:%M:%SZ"), "kickoff_eastern": ko.tz_convert(EASTERN).strftime("%a %m-%d %H:%M"),
               "neutral_site": neutral, "neutral_at_home_of": at_home, "kickoff_plausible": plausible_kickoff(ko.to_pydatetime(), venue),
               "kickoff_listed_late": kickoff_listed_late(ko.to_pydatetime(), venue),
               "missing_results": missing,
               "games_ahead": ex["games_ahead"], "elo_stale": {s: int(ex["elo"][s]["stale"]) for s in ("home", "away")},
               "status": "ok", "why": None, "p_home_win": None, "pick": None, "pick_probability": None, "margin_home": None, "margin_sd": None,
               "notes": list(notes)}
        if why is not None:
            row.update(status="withheld", why=why)
        else:
            raw, _ = predict_from_extract(art, ex)
            home = raw.p_home_win >= 0.5
            row.update(p_home_win=raw.p_home_win, pick=row["home"] if home else row["away"],
                       pick_probability=raw.p_home_win if home else 1 - raw.p_home_win, margin_home=raw.margin_mean, margin_sd=raw.margin_sd)
        rows.append(row)
    return rows


def _marks(r: dict) -> str:
    out = []
    if r["kickoff_listed_late"]:
        out.append("CHECK: kickoff looks listed too late (this game cannot be official)")
    elif not r["kickoff_plausible"]:
        out.append("CHECK: kickoff time or venue looks wrong")
    if r["neutral_at_home_of"]:
        out.append(f"neutral site, but it is {r['neutral_at_home_of'][0]}'s own stadium: home advantage is not counted")
    elif r["neutral_site"]:
        out.append("neutral site")
    miss = r["missing_results"]
    if miss["home"] or miss["away"]:
        out.append(f"STALE: {r['home'] if miss['home'] else r['away']} has a finished game with no result in your data"
                   if not (miss["home"] and miss["away"]) else "STALE: both teams have finished games with no result in your data")
    elif r["games_ahead"]["home"] or r["games_ahead"]["away"]:
        out.append("projection: a team plays again before this game")
    elif r["elo_stale"]["home"] or r["elo_stale"]["away"]:
        out.append("last result not yet available under the 36-hour rule")
    return "; ".join(out)


def render(rows: list[dict], *, model_id: str, model_name: str, as_of: datetime, warnings: list[str]) -> str:
    """The plain-text table. It always says that nothing is recorded."""
    lines = [f"PREVIEW ONLY: not recorded, not an official or provisional prediction. Model {model_name} ({model_id}); "
             f"data as known at {utc(as_of):%Y-%m-%d %H:%M} UTC."]
    lines += [f"WARNING: {w}" for w in warnings]
    week = None
    for r in rows:
        if (r["season"], r["week"]) != week:
            week = (r["season"], r["week"])
            lines += ["", f"{r['season']} week {r['week']}",
                      f"{'kickoff (US Eastern)':<20} {'away':>4} @ {'home':<4} {'home win':>8}  {'pick':<9} {'home margin':>11}  note"]
        if r["status"] == "withheld":
            lines.append(f"{r['kickoff_eastern']:<20} {r['away']:>4} @ {r['home']:<4} {'-':>8}  {'-':<9} {'-':>11}  withheld: {r['why']}")
            continue
        lines.append(f"{r['kickoff_eastern']:<20} {r['away']:>4} @ {r['home']:<4} {r['p_home_win']:>7.0%}   "
                     f"{r['pick'] + ' ' + format(r['pick_probability'], '.0%'):<9} {round(r['margin_home'], 1) + 0.0:>+10.1f}   {_marks(r)}".rstrip())
    lines += ["", "Home margin is the expected home score minus away score. A pick is the side with more than 50%; a probability near 50% is a toss-up."]
    return "\n".join(lines)
