"""Two small extra downloads for the forecasts' context: current roster statuses (nflverse) and a second opinion on injuries (dated ESPN snapshots republished on GitHub by
the sportsdataverse project). Neither is a model input. If one fails the forecasts still go out and the page says so."""
from __future__ import annotations

import json
import re
import tempfile
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd

from ..config import Config
from ..data import download
from ..data.settings import DataCfg
from .state import folder

ROSTERS = "https://github.com/nflverse/nflverse-data/releases/download/weekly_rosters/roster_weekly_{season}.csv"
ESPN_COLUMNS = ("as_of_date", "team_display_name", "athlete_display_name", "status")
ESPN = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nfl_injuries/injuries_{season}.parquet"


def fetch(url: str, dcfg: DataCfg, tries: int = 3) -> tuple[Path, str | None]:
    """(temporary file, the source's Last-Modified as UTC text). Raises download.DownloadError after `tries`."""
    err = None
    for _ in range(tries):
        try:
            h = download.head(url, dcfg)
            if h.status != 200:
                raise download.DownloadError(f"{url.rsplit('/', 1)[-1]}: not published (HTTP {h.status})")
            path = Path(tempfile.mkdtemp(prefix="nflpred-")) / url.rsplit("/", 1)[-1]
            download._download(url, path, dcfg)
            download.verify_file(path, h.length, path.name)
            return path, to_utc_text(h.last_modified)
        except (OSError, download.DownloadError) as ex:                       # URLError is an OSError
            err = ex
    raise download.DownloadError(str(err))


def to_utc_text(http_date: str | None) -> str | None:
    return parsedate_to_datetime(http_date).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if http_date else None


def rosters(cfg: Config, dcfg: DataCfg, season: int, team_alias=lambda t: t) -> dict:
    """{'by_player': {gsis_id: status}, 'updated_utc', 'week', 'changes'}; every change of a player's status or team is appended to experiments/live/roster_changes_<season>.jsonl."""
    path, updated = fetch(ROSTERS.format(season=season), dcfg)
    d = pd.read_csv(path, dtype="string", usecols=["week", "team", "position", "full_name", "gsis_id", "status", "status_description_abbr"])
    d["week"] = d["week"].astype(int)
    week = int(d["week"].max())
    now = d[(d["week"] == week) & d["gsis_id"].notna()].drop_duplicates("gsis_id", keep="last")
    seen_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    log = folder(cfg) / f"roster_changes_{season}.jsonl"
    last: dict = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            last[r["id"]] = (r["team"], r["status"])
    new, first = [], not last
    here = {}
    for r in now.itertuples():
        t, s = team_alias(r.team), str(r.status)
        here[r.gsis_id] = s
        if last.get(r.gsis_id) != (t, s):
            new.append({"seen_utc": seen_at, "source_utc": updated, "week": week, "id": r.gsis_id, "name": r.full_name, "position": r.position, "team": t, "status": s,
                        **({"start": True} if first else {})})
    new += [{"seen_utc": seen_at, "source_utc": updated, "week": week, "id": i, "name": None, "position": None, "team": None, "status": "GONE"}
            for i, (t, s) in last.items() if i not in here and s != "GONE"]
    if new:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as fh:
            fh.writelines(json.dumps(r, separators=(",", ":"), default=lambda v: None) + "\n" for r in new)
    return {"by_player": here, "updated_utc": updated, "week": week, "changes": 0 if first else len(new)}


def name_key(name: str) -> str:
    return re.sub(r"\b(jr|sr|ii|iii|iv|v)\b|[^a-z]", "", str(name).lower())


def espn(dcfg: DataCfg, season: int, team_of: dict) -> dict:
    """{'by_player': {(team, name key): status}, 'as_of'} from the latest dated snapshot. `team_of`: full team name -> our code.

    The file is parquet. It is read with DuckDB (requirements-live.txt), not with pyarrow: with pyarrow installed pandas changes its text type everywhere, and the frozen
    data code does not work with that."""
    import duckdb
    path, updated = fetch(ESPN.format(season=season), dcfg)
    rows = duckdb.connect().execute(f"SELECT {', '.join(ESPN_COLUMNS)} FROM read_parquet(?)", [str(path)]).fetchall()
    return {**latest_espn(pd.DataFrame(rows, columns=list(ESPN_COLUMNS)), team_of), "updated_utc": updated}


def latest_espn(d: pd.DataFrame, team_of: dict) -> dict:
    """Only the status is kept: ESPN's own text stays with ESPN."""
    last = d[d["as_of_date"].astype(str) == d["as_of_date"].astype(str).max()]
    unknown = sorted(set(last["team_display_name"]) - set(team_of))
    if unknown:
        raise ValueError(f"the ESPN snapshot names teams we cannot match: {unknown[:3]}")
    return {"by_player": {(team_of[t], name_key(n)): str(s) for t, n, s in zip(last["team_display_name"], last["athlete_display_name"], last["status"])}, "as_of": str(last["as_of_date"].iloc[0])[:10]}
