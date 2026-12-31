"""The weather forecast at kickoff for the coming games, from the US National Weather Service (api.weather.gov). Shown on the web page as context, never a model input."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

from ..config import Config, load_config
from ..data.pregame import PregameData
from ..data.settings import DataCfg, load_data_cfg
from .state import folder

SOURCE = "US National Weather Service"
HOST = "api.weather.gov"
AGENT = "nfl-forecast-page"                               # the service requires one; it names no person and no address
TIMEOUT, TRIES, PAUSE = 20, 3, 2.0
AHEAD = timedelta(days=7)
GIVE_UP = 2                                               # after this many stadiums in a row without an answer the service is down: ask no more, keep the earlier forecasts
FEED_END = timedelta(days=5)                              # the hourly feed stops before 7 days, so a later kickoff may simply not be in it yet

# Home stadiums of the 32 teams, by dim_game.stadium_id: (latitude, longitude, roof). Stadiums abroad are left out: there is no US forecast for them.
STADIUMS = {
    "ATL97": (33.7554, -84.4008, "retractable"), "BAL00": (39.2780, -76.6227, "open"), "BOS00": (42.0909, -71.2643, "open"), "BUF00": (42.7738, -78.7870, "open"),
    "CAR00": (35.2258, -80.8528, "open"), "CHI98": (41.8623, -87.6167, "open"), "CIN00": (39.0954, -84.5160, "open"), "CLE00": (41.5061, -81.6995, "open"),
    "DAL00": (32.7473, -97.0945, "retractable"), "DEN00": (39.7439, -105.0201, "open"), "DET00": (42.3400, -83.0456, "fixed"), "GNB00": (44.5013, -88.0622, "open"),
    "HOU00": (29.6847, -95.4107, "retractable"), "IND00": (39.7601, -86.1639, "retractable"), "JAX00": (30.3239, -81.6373, "open"), "KAN00": (39.0489, -94.4839, "open"),
    "LAX01": (33.9535, -118.3392, "fixed"), "MIA00": (25.9580, -80.2389, "open"), "MIN01": (44.9736, -93.2575, "fixed"), "NAS00": (36.1665, -86.7713, "open"),
    "NOR00": (29.9511, -90.0812, "fixed"), "NYC01": (40.8135, -74.0745, "open"), "PHI00": (39.9008, -75.1675, "open"), "PHO00": (33.5276, -112.2626, "retractable"),
    "PIT00": (40.4468, -80.0158, "open"), "SEA00": (47.5952, -122.3316, "open"), "SFO01": (37.4030, -121.9700, "open"), "TAM00": (27.9759, -82.5033, "open"),
    "VEG00": (36.0909, -115.1833, "fixed"), "WAS00": (38.9077, -76.8645, "open"),
}


def stamp(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def when(text: str) -> datetime:
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError(f"time without a zone: {text}")
    return t


def venue(stadium_id: str, neutral: bool, game_type: str) -> tuple[float, float, str] | None:
    """dim_game files some games abroad under the home team's stadium, so a neutral site is trusted only for the Super Bowl."""
    return None if neutral and game_type != "SB" else STADIUMS.get(stadium_id)


def check_url(url: str) -> str:
    u = urlsplit(url)
    if u.scheme != "https" or u.netloc != HOST:
        raise ValueError(f"refused a link that is not https://{HOST}")
    return url


class _SameHost(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, check_url(newurl))


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(check_url(url), headers={"User-Agent": AGENT, "Accept": "application/geo+json"})
    with urllib.request.build_opener(_SameHost).open(req, timeout=TIMEOUT) as r:
        return json.load(r)


def _get(fetch, url: str) -> dict:
    for i in range(TRIES):
        try:
            return fetch(url)
        except Exception:                                                      # a cut-off body or bad JSON is as passing as a timeout
            if i + 1 == TRIES:
                raise
            time.sleep(PAUSE)


def hourly(lat: float, lon: float, fetch) -> dict:
    """The `properties` of the hourly forecast for one place."""
    at = ",".join(f"{v:.4f}".rstrip("0").rstrip(".") for v in (lat, lon))     # the service redirects trailing zeros
    link = _get(fetch, f"https://{HOST}/points/{at}")["properties"]["forecastHourly"]
    return _get(fetch, check_url(link))["properties"]


def _within(v, low: float, high: float, what: str) -> int:
    if not low <= float(v) <= high:                                            # also refuses NaN
        raise ValueError(f"{what} out of range: {v}")
    return round(float(v))


def _wind(text: str) -> int:
    if not re.fullmatch(r"\d+(\.\d+)?( to \d+(\.\d+)?)? mph", text):
        raise ValueError(f"wind speed not understood: {text!r}")
    return max(_within(x, 0, 100, "wind") for x in re.findall(r"\d+(?:\.\d+)?", text))


def at_kickoff(properties: dict, kickoff: datetime) -> dict | None:
    """The hour containing kickoff and the two after it. None if the feed ends before those three hours do."""
    periods = sorted(((when(p["startTime"]), when(p["endTime"]), p) for p in properties["periods"]), key=lambda x: x[0])
    first = next((i for i, (a, b, _) in enumerate(periods) if a <= kickoff < b), None)
    if first is None:
        if periods and kickoff >= periods[-1][1]:
            return None
        raise ValueError("no forecast hour contains the kickoff")
    three = periods[first:first + 3]
    if any(three[i][1] != three[i + 1][0] for i in range(len(three) - 1)):
        raise ValueError("hours are missing after the kickoff")
    if len(three) < 3:
        return None
    hours = [p for _, _, p in three]
    now = hours[0]
    unit, temp = now["temperatureUnit"], float(now["temperature"])
    if unit not in ("F", "C"):
        raise ValueError(f"temperature unit not understood: {unit!r}")
    rain = [_within(v, 0, 100, "rain chance") for v in ((p.get("probabilityOfPrecipitation") or {}).get("value") for p in hours) if v is not None]
    return {"temperature_f": _within(temp * 9 / 5 + 32 if unit == "C" else temp, -40, 130, "temperature"), "wind_mph": max(_wind(p["windSpeed"]) for p in hours),
            "wind_direction": str(now.get("windDirection") or "")[:3], "rain_chance": max(rain) if rain else None, "text": str(now.get("shortForecast") or "")[:80],
            "issued_utc": stamp(when(properties.get("updateTime") or properties["generatedAt"]))}


def forecast(games: pd.DataFrame, dcfg: DataCfg, now: datetime, fetch=fetch_json) -> dict:
    """{game_id: entry} for every game not yet begun. state: 'forecast', 'indoors', 'too early', 'no forecast source' or 'failed'."""
    found, seen, down = {}, {}, 0
    kickoffs = pd.to_datetime(games["kickoff_utc"], utc=True)
    for g, k in zip(games.itertuples(), kickoffs):
        if pd.isna(k) or k <= now:
            continue
        kickoff = k.to_pydatetime()
        place = venue(g.stadium_id, bool(pd.notna(g.neutral_site) and g.neutral_site), g.game_type)
        entry = found[g.game_id] = {"state": "too early", "stadium_id": None if pd.isna(g.stadium_id) else str(g.stadium_id), "kickoff_utc": stamp(kickoff), "fetched_at_utc": stamp(now)}
        if place is None:
            entry["state"] = "no forecast source"
            continue
        lat, lon, entry["roof"] = place
        if entry["roof"] == "fixed":
            entry["state"] = "indoors"
        elif kickoff - now <= AHEAD:
            if g.stadium_id not in seen:
                try:
                    if down >= GIVE_UP:
                        raise ConnectionError("not asked: the service did not answer for the stadiums before")
                    seen[g.stadium_id], down = hourly(lat, lon, fetch), 0
                except Exception as ex:                                        # one stadium's failure does not stop the others
                    seen[g.stadium_id], down = ex, down + 1
            try:
                got = seen[g.stadium_id]
                if isinstance(got, Exception):
                    raise got
                values = at_kickoff(got, kickoff)
                if values is not None:
                    entry.update(values, state="forecast")
                elif kickoff - now > FEED_END:
                    entry["beyond_feed"] = True
                else:
                    raise ValueError("the forecast ends before the game does")
            except Exception as ex:
                entry.update(state="failed", error=" ".join(f"{type(ex).__name__}: {ex}".split())[:140])
    return found


def path_of(cfg: Config, season: int) -> Path:
    return folder(cfg) / f"weather_{season}.json"


def save(cfg: Config, season: int, found: dict, now: datetime) -> Path:
    """Merge into the season's file. A game that has begun is never touched; a failed request, or a feed that ends too soon, leaves an earlier forecast as it was."""
    path = path_of(cfg, season)
    games = json.loads(path.read_text())["games"] if path.exists() else {}
    for gid, new in found.items():
        if when(new["kickoff_utc"]) <= now or ((new["state"] == "failed" or new.get("beyond_feed")) and games.get(gid, {}).get("state") == "forecast"):
            continue
        games[gid] = new
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"schema": 1, "source": SOURCE, "fetched_at_utc": stamp(now), "games": games}
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(body, indent=1, sort_keys=True) + "\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return path


def main(season: int, cfg: Config | None = None) -> int:
    cfg = cfg or load_config()
    dcfg = load_data_cfg(cfg)
    games = PregameData(cfg, dcfg).table("dim_game")
    found = forecast(games[games["season"] == season], dcfg, datetime.now(timezone.utc))
    path = save(cfg, season, found, datetime.now(timezone.utc))              # a fresh time: retries can run past a kickoff
    count = {s: sum(e["state"] == s for e in found.values()) for s in ("forecast", "failed", "indoors", "too early", "no forecast source")}
    print(f"weather: {', '.join(f'{n} {s}' for s, n in count.items())} -> {path}")
    answered = count["forecast"] or any(e.get("beyond_feed") for e in found.values())
    return 1 if count["failed"] and not answered else 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1])))
