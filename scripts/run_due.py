#!/usr/bin/env python3
"""Whether a timed run has anything to do. GitHub starts timed runs hours late (1.5 to 3.5 seen on 2026-12-31), so the
workflow asks every half hour and this decides, from the files already saved. Standard library only: it runs before
anything is installed. Prints run=true or run=false for the workflow."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

HOUR = timedelta(hours=1)
BEFORE, GAP = 2.5 * HOUR, 0.75 * HOUR          # a game this close: refresh, but not more often than this
IDLE = 8 * HOUR                                # refresh anyway after this long
ENDED, TOO_OLD = 3.5 * HOUR, 12 * HOUR         # a game is over this long after kickoff: fetch its result once
UNREADABLE = (OSError, ValueError, KeyError, TypeError, AttributeError)


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def kickoffs(root: Path) -> set[datetime]:
    out = set()
    for f in [*root.glob("experiments/forward*/*.json"), *root.glob("experiments/live/odds_*.json")]:
        try:
            games = json.loads(f.read_text())["games"]
            out |= {utc(g["kickoff_utc"]) for g in (games.values() if isinstance(games, dict) else games)}
        except UNREADABLE:
            continue
    return out


def reason(root: Path, now: datetime) -> str | None:
    """Why to run now, or None when there is nothing to do."""
    try:
        last = utc(json.loads((root / "site" / "status.json").read_text())["finished_utc"])
    except UNREADABLE:
        return "no record of an earlier run"
    if now - last >= IDLE:
        return "nothing has run for 8 hours"
    for k in sorted(kickoffs(root)):
        if timedelta(0) < k - now <= BEFORE and now - last >= GAP:
            return f"a game kicks off at {k:%H:%M} UTC"
        if ENDED <= now - k <= TOO_OLD and last < k + ENDED:
            return "a game has ended since the last run"
    return None


if __name__ == "__main__":
    why = reason(Path(__file__).resolve().parents[1], datetime.now(timezone.utc))
    print(f"run={'true' if why else 'false'}")
    print(f"# {why or 'nothing to do'}")
