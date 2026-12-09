"""Registry of raw data sources (nflverse). Pure data: no network access happens here.

A `Source` knows its URL pattern, which seasons exist, and how its files are laid out locally. Facts that
were established by probing (and that the build relies on) are recorded in `docs/DATA_SOURCES.md`.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
NFLDATA = "https://raw.githubusercontent.com/nflverse/nfldata/master/data"


@dataclass(frozen=True)
class Source:
    name: str                    # local folder under data/v1/raw/
    url: str                     # may contain {season}
    filename: str                # local file name; may contain {season}
    first_season: int | None     # None for single-file sources
    per_season: bool
    ledger: str | None = None    # first-seen ledger kind: 'pbp_games' | 'injury_rows' | None
    purpose: str = "input"       # 'input' | 'validation_only'
    note: str = ""

    def items(self, last_season: int) -> list["Item"]:
        if not self.per_season:
            return [Item(self, None)]
        return [Item(self, s) for s in range(self.first_season, last_season + 1)]


@dataclass(frozen=True)
class Item:
    source: Source
    season: int | None

    @property
    def url(self) -> str:
        return self.source.url.format(season=self.season)

    @property
    def filename(self) -> str:
        return self.source.filename.format(season=self.season)

    @property
    def key(self) -> str:
        return f"{self.source.name}/{self.filename}"


SOURCES: dict[str, Source] = {s.name: s for s in [
    Source("games", f"{NFLDATA}/games.csv", "games.csv", None, False,
           note="schedule, scores, kickoff, roof/weather, starters; also carries market columns (isolated downstream)"),
    Source("pbp", f"{NFLVERSE}/pbp/play_by_play_{{season}}.csv.gz", "play_by_play_{season}.csv.gz", 1999, True,
           ledger="pbp_games", note="372 columns; re-published after nflverse model refreshes"),
    Source("injuries", f"{NFLVERSE}/injuries/injuries_{{season}}.csv", "injuries_{season}.csv", 2009, True,
           ledger="injury_rows", note="`date_modified` exists only for 2009-2024"),
    Source("depth_charts", f"{NFLVERSE}/depth_charts/depth_charts_{{season}}.csv", "depth_charts_{season}.csv", 2001, True,
           note="two regimes: weekly (2001-2024, no timestamp) and daily-timestamped (2025+)"),
    Source("snap_counts", f"{NFLVERSE}/snap_counts/snap_counts_{{season}}.csv", "snap_counts_{season}.csv", 2013, True,
           note="2012 file exists but is empty, 2010-2011 do not exist"),
    Source("players", f"{NFLVERSE}/players/players.csv", "players.csv", None, False,
           note="static attributes are whitelisted; current-state columns are never joined to history"),
    Source("stats_team", f"{NFLVERSE}/stats_team/stats_team_week_{{season}}.csv.gz", "stats_team_week_{season}.csv.gz",
           1999, True, purpose="validation_only", note="used only to reconcile our own aggregates"),
]}

# Not downloaded in Phase 1 (approved decision 4). Listed so the omission is explicit and documented.
DEFERRED = ("participation", "weekly_rosters", "officials", "contracts")


def current_season(today: dt.date | None = None) -> int:
    """NFL season in progress (or just finished): a February Super Bowl still belongs to the prior season."""
    today = today or dt.date.today()
    return today.year if today.month >= 3 else today.year - 1


def all_items(last_season: int | None = None, names: list[str] | None = None) -> list[Item]:
    last = last_season or current_season()
    out: list[Item] = []
    for name, src in SOURCES.items():
        if names and name not in names:
            continue
        out.extend(src.items(last))
    return out
