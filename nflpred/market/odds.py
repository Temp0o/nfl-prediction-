"""Fresh betting lines from several bookmakers, from The Odds API (the-odds-api.com), into `experiments/live/odds_<season>.json`. Without the environment variable ODDS_API_KEY nothing happens.

The key is part of the address the service asks for, so no address and no error text from the network library ever leaves this module. One request per run, costing 2 credits.
Only values derived from the answer are stored, never the answer itself: per game the median over bookmakers of the home win chance (each bookmaker's margin removed proportionally) and of the spread.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from ..config import Config, load_config
from ..data.pregame import PregameData
from ..data.settings import load_data_cfg

SOURCE = "The Odds API"
KEY_VAR = "ODDS_API_KEY"
HOST = "api.the-odds-api.com"
ADDRESS = f"https://{HOST}/v4/sports/americanfootball_nfl/odds/"
AGENT = "nfl-forecast-page"
TIMEOUT, MAX_BYTES = 20, 5_000_000
AHEAD = timedelta(days=8)                                 # no game this close: no request
NEAR = timedelta(hours=36)                                # how far the service's kickoff may be from the schedule's
OLD_LINE = timedelta(hours=24)                            # a bookmaker's line not updated for this long is left out
MIN_BOOKS, MIN_CREDITS = 3, 20


class OddsError(RuntimeError):
    """A failed request. The message is one of this module's own fixed texts, never the library's: theirs can contain the address."""

    def __init__(self, message: str, remaining: int | None = None):
        super().__init__(message)
        self.remaining = remaining


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):                   # the address holds the key: it is sent to HOST and nowhere else
        return None


def stamp(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def when(text: str) -> datetime:
    t = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("time without a zone")
    return t


def _remaining(headers) -> int | None:
    try:
        return int(float(headers.get("x-requests-remaining")))
    except (TypeError, ValueError, AttributeError, OverflowError):
        return None


def _open(url: str):
    return urllib.request.build_opener(_NoRedirect).open(urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept": "application/json"}), timeout=TIMEOUT)


def fetch(key: str) -> tuple[list, int | None]:
    """(the games, credits left). One request, no retry: every try is paid for."""
    url = ADDRESS + "?" + urlencode({"apiKey": key, "regions": "us", "markets": "h2h,spreads", "oddsFormat": "american", "dateFormat": "iso"})
    failed, left = None, None
    try:
        with _open(url) as r:
            left = _remaining(r.headers)
            body = r.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            failed = "the answer was too large"
        else:
            games = json.loads(body)
            if not isinstance(games, list):
                failed = "the answer was not a list of games"
    except urllib.error.HTTPError as ex:
        left = _remaining(ex.headers)
        failed = {401: "the key was refused (401)", 429: "too many requests, or the month's credits are used up (429)"}.get(ex.code, f"the service answered with status {int(ex.code)}")
    except Exception as ex:
        failed = f"no usable answer ({type(ex).__name__})"
    if failed:                                             # raised out here so that the library's error is not attached to ours
        raise OddsError(failed, left)
    return games, left


def implied(price) -> float:
    """The chance an American price stands for, margin included. Refuses what cannot be a price."""
    if isinstance(price, bool) or not isinstance(price, (int, float)) or not math.isfinite(price) or not 100 <= abs(price) <= 100_000:
        raise ValueError("not a price")
    return 100 / (price + 100) if price > 0 else -price / (-price + 100)


def _sides(bookmaker: dict, key: str, names: dict[str, str], home: str, away: str, now: datetime) -> tuple[dict, dict, datetime] | None:
    """(home outcome, away outcome, last update) of one market, or None if it is missing, incomplete or old."""
    for m in bookmaker.get("markets") or []:
        if m.get("key") != key:
            continue
        updated = when(m.get("last_update") or bookmaker.get("last_update"))
        out = {names.get(o.get("name")): o for o in m.get("outcomes") or []}
        if len(m["outcomes"]) != 2 or set(out) != {home, away} or not -timedelta(minutes=10) <= now - updated <= OLD_LINE:
            return None
        return out[home], out[away], updated
    return None


def consensus(event: dict, names: dict[str, str], home: str, away: str, now: datetime) -> dict | None:
    """The bookmakers' middle view of one game, seen from the schedule's home team. None with fewer than MIN_BOOKS usable ones."""
    probs, spreads, updates, seen = [], [], [], set()
    for b in event.get("bookmakers") or []:
        try:
            if b["key"] in seen:
                continue
            seen.add(b["key"])
            money = _sides(b, "h2h", names, home, away, now)
            if money is None:
                continue
            h, a = implied(money[0]["price"]), implied(money[1]["price"])
            if not 0.98 <= h + a <= 1.25:
                continue
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        probs.append(h / (h + a))
        updates.append(money[2])
        try:
            line = _sides(b, "spreads", names, home, away, now)
            if line is not None:
                ph, pa = float(line[0]["point"]), float(line[1]["point"])
                if abs(ph) <= 40 and ph == -pa:
                    spreads.append(-ph)                    # the project's sign: positive means the home side is favoured; the bookmaker writes the favourite with a minus
                    updates.append(line[2])
        except (KeyError, TypeError, ValueError, AttributeError):
            pass
    if len(probs) < MIN_BOOKS:
        return None
    return {"p_home_win": round(statistics.median(probs), 6), "margin_home": statistics.median(spreads) + 0.0 if len(spreads) >= MIN_BOOKS else None,
            "bookmakers": len(probs), "p_low": round(min(probs), 6), "p_high": round(max(probs), 6), "last_update_utc": stamp(max(updates))}


def match(events: list, schedule: list[dict], names: dict[str, str], now: datetime) -> tuple[dict[str, dict], list[str]]:
    """({game_id: entry}, what was left out and why). `schedule`: game_id, home, away, kickoff."""
    pairs, dropped = {}, []
    for e in events:
        try:
            label = f"{str(e['away_team'])[:40]} at {str(e['home_team'])[:40]}"
            teams = {names.get(e["home_team"]), names.get(e["away_team"])}
            start = when(e["commence_time"])
        except (KeyError, TypeError, ValueError, AttributeError):
            dropped.append("a game that could not be read")
            continue
        if None in teams or len(teams) != 2:
            dropped.append(f"{label}: team name not known")
            continue
        fits = [g for g in schedule if {g["home"], g["away"]} == teams and abs(g["kickoff"] - start) <= NEAR]
        if len(fits) != 1:
            dropped.append(f"{label}: {'fits two games' if fits else 'not in the schedule'}")
            continue
        pairs.setdefault(fits[0]["game_id"], []).append((e, fits[0], start, label))
    found = {}
    for gid, got in pairs.items():
        if len(got) > 1:
            dropped.append(f"{got[0][3]}: listed twice")
            continue
        e, g, start, label = got[0]
        if start <= now or g["kickoff"] <= now:            # live odds are not a forecast
            continue
        entry = consensus(e, names, g["home"], g["away"], now)
        if entry is None:
            dropped.append(f"{label}: fewer than {MIN_BOOKS} bookmakers with a fresh, usable line")
            continue
        found[gid] = entry | {"fetched_at_utc": stamp(now), "kickoff_utc": stamp(g["kickoff"])}
    return found, dropped


def path_of(cfg: Config, season: int) -> Path:
    return cfg.paths.root / "experiments" / "live" / f"odds_{season}.json"


def read(path: Path) -> dict:
    """The saved file, or an empty one if there is none or it cannot be read."""
    try:
        d = json.loads(path.read_text())
        return d if isinstance(d, dict) and isinstance(d.get("games"), dict) else {"games": {}}
    except (OSError, ValueError):
        return {"games": {}}


def _write(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(body, indent=1, sort_keys=True, allow_nan=False) + "\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def out_of_credits(saved: dict, now: datetime) -> bool:
    """The last answer left fewer than MIN_CREDITS. The count starts again each month, so an older month's number says nothing."""
    left, at = saved.get("requests_remaining"), saved.get("checked_at_utc")
    return isinstance(left, int) and left < MIN_CREDITS and str(at)[:7] == stamp(now)[:7]


def update(path: Path, key: str, schedule: list[dict], names: dict[str, str], now: datetime, get=fetch) -> str:
    """One run. Returns a line for the log; raises OddsError if the request failed (the saved games stay as they were)."""
    if not any(now < g["kickoff"] <= now + AHEAD for g in schedule):
        return "odds: no game within 8 days, not asked"
    saved = read(path)
    if out_of_credits(saved, now):
        return f"odds: not asked, only {saved['requests_remaining']} credits left this month"

    def keep(left):
        saved.update({"schema": 1, "source": SOURCE})
        if left is not None:
            saved.update({"requests_remaining": left, "checked_at_utc": stamp(now)})
        _write(path, saved)

    try:
        events, left = get(key)
    except OddsError as ex:
        if ex.remaining is not None:
            keep(ex.remaining)
        raise
    found, dropped = match(events, schedule, names, now)
    saved["games"].update(found)
    keep(left)
    out = f"odds: {len(found)} games priced, {'?' if left is None else left} credits left"       # one line: the runner logs only the last
    return out + (f"; left out: {'; '.join(' '.join(d.split()) for d in dropped)}" if dropped else "")


def main(season: int, cfg: Config | None = None, now: datetime | None = None, get=fetch) -> int:
    key = os.environ.get(KEY_VAR, "").strip()
    if not key:
        print("odds: no key")
        return 0
    try:
        cfg = cfg or load_config()
        now = now or datetime.now(timezone.utc)
        data = PregameData(cfg, load_data_cfg(cfg))
        teams = data.table("dim_team")
        games = data.table("dim_game")
        games = games[(games["season"].astype(int) == season) & ~games["is_played"].fillna(False).astype(bool)]
        schedule = [{"game_id": g, "home": h, "away": a, "kickoff": k.to_pydatetime()}
                    for g, h, a, k in zip(games["game_id"], games["home_team"], games["away_team"], pd.to_datetime(games["kickoff_utc"], utc=True)) if pd.notna(k)]
        print(update(path_of(cfg, season), key, schedule, dict(zip(teams["team_name"], teams["team"])), now, get))
        return 0
    except OddsError as ex:
        print(f"odds: {ex}")
    except Exception as ex:                                # only the kind of error: its text is not ours to vouch for
        print(f"odds: failed ({type(ex).__name__})")
    return 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1])))
