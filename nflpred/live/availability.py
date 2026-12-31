"""Five plain states for a listed player, from the official report, the roster and the clock. Missing information is always "unknown", never "healthy".

    confirmed out      ruled out on the game-status report, or on a reserve / suspended / released list this week
    likely out         doubtful (under 2% have played since 2024)
    questionable       about 65% play
    expected to play   the FINAL report is in and gives the player no game status
    unknown            no final report yet, or no report at all

A blank game status means "not decided yet" before the team's final report and "cleared" after it, so the time we first saw the team's latest row decides which.
Sources and play rates: docs/research/INJURY_ROSTER_SOURCES_2026-12-31.md.
"""
from __future__ import annotations

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

EASTERN = ZoneInfo("America/New_York")
OUT, LIKELY_OUT, QUESTIONABLE, EXPECTED, UNKNOWN = "confirmed out", "likely out", "questionable", "expected to play", "unknown"
# Game day -> how many days earlier, at 4 pm Eastern, teams must file game statuses (Friday for Sunday games, Saturday for Monday games, Thursday for Saturday games ...).
DAYS_BEFORE = {"Monday": 2, "Tuesday": 1, "Wednesday": 1, "Thursday": 1, "Friday": 1, "Saturday": 2, "Sunday": 2}
OFF_ROSTER = {"RES": "on a reserve list", "PUP": "physically unable to perform", "SUS": "suspended", "EXE": "on the exempt list", "RET": "retired", "CUT": "released"}


def final_report_due(kickoff_utc: datetime) -> datetime:
    """When the game statuses for this game are due (aware, Eastern time)."""
    local = kickoff_utc.astimezone(EASTERN)
    return datetime.combine(local.date() - timedelta(days=DAYS_BEFORE[local.strftime("%A")]), time(16, 0), EASTERN)


def is_final(kickoff_utc: datetime, team_last_change: datetime | None) -> bool:
    """The team's own final report is in: something in THIS TEAM's rows for the week was first seen after the deadline. The age of the whole file proves nothing about one
    team, whose report may be late or missing; when a final report changes nothing the state stays "unknown", the cautious side."""
    return bool(team_last_change is not None and team_last_change == team_last_change and team_last_change > final_report_due(kickoff_utc))


def state(report_status: str | None, roster_status: str | None, final: bool) -> tuple[str, str]:
    """(state, why). `report_status` as in the tables: OUT, DOUBTFUL, QUESTIONABLE or missing."""
    if report_status == "OUT":
        return OUT, "ruled out on the injury report"
    if roster_status in OFF_ROSTER:
        return OUT, OFF_ROSTER[roster_status]
    if report_status == "DOUBTFUL":
        return LIKELY_OUT, "doubtful on the injury report"
    if report_status == "QUESTIONABLE":
        return QUESTIONABLE, "questionable on the injury report"
    if final:
        return EXPECTED, "no game status on the final report"
    return UNKNOWN, "the final injury report is not in yet"
