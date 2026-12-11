"""Which windows have closed, and recording them (decision D13).

A game's official window is `final cutoff <= now < kickoff`. When the real clock passes kickoff without an official entry in a role's ledger, the window is
over for good. `close_due` writes one permanent `window_closed` entry per such game (the ledger itself decides whether it may: real clock only, only after
kickoff, never for a game with an official entry, idempotent). It reads a schedule and writes nothing but those entries; it builds no prediction, so it has no
way to fill a missed window in.

Why a record at all: without it a missed window is only an ABSENT line, indistinguishable from a game nobody ever tried to predict, and the printed `started`
list of an issue run is not kept. With it, the audit can tell "issuance was held (D10)" from "issuance was enabled and nobody issued", and can prove that the
official sample was never topped up after the fact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from ..predictions.types import iso, utc
from . import ledger as lg


def entry_time(e: dict) -> str | None:
    return {"registration": e.get("registered_at"), "prediction": e.get("written_at"), "window_closed": e.get("recorded_at")}.get(e.get("kind"))


def began_at(entries: list[dict]) -> datetime | None:
    """When this ledger began: its first registration. A game that kicked off before that never had a window here."""
    regs = [e for e in entries if e["kind"] == "registration"]
    return utc(regs[0]["registered_at"]) if regs else None


def due_games(dim_game: pd.DataFrame, began: datetime, now: datetime) -> pd.DataFrame:
    """Scheduled games that kicked off after the ledger began and at or before `now`."""
    ko = pd.to_datetime(dim_game["kickoff_utc"], utc=True)
    d = dim_game[(ko > pd.Timestamp(began)) & (ko <= pd.Timestamp(now))]
    return d[["game_id", "season", "week", "kickoff_utc"]].sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)


@dataclass
class CloseReport:
    role: str
    closed: list[str] = field(default_factory=list)
    already_closed: list[str] = field(default_factory=list)
    has_official: list[str] = field(default_factory=list)
    refused: list[tuple[str, str]] = field(default_factory=list)
    none_due: bool = False


def close_due(ledger: lg.Ledger, dim_game: pd.DataFrame, snapshot_id: str, *, dry_run: bool = False) -> CloseReport:
    """Close every due window that is not already closed and has no official entry. `dry_run` only reports what would be written."""
    rep = CloseReport(ledger.role)
    entries = ledger.entries()
    began = began_at(entries)
    if began is None:
        rep.none_due = True
        return rep
    now = utc(ledger.clock.now())
    official = {(e["game_id"], e["prediction"]["kickoff_utc"]) for e in entries if e["kind"] == "prediction" and e["prediction"]["status"] == "official"}
    closed = {(e["game_id"], e["kickoff_utc"]) for e in entries if e["kind"] == "window_closed"}
    due = due_games(dim_game, began, now)
    rep.none_due = due.empty
    for r in due.itertuples(index=False):
        ko = utc(pd.Timestamp(r.kickoff_utc).to_pydatetime())
        if (r.game_id, iso(ko)) in official:
            rep.has_official.append(r.game_id)
        elif (r.game_id, iso(ko)) in closed:
            rep.already_closed.append(r.game_id)
        elif dry_run:
            rep.closed.append(r.game_id)
        else:
            try:
                _, new = ledger.close_window(r.game_id, ko, season=int(r.season), week=int(r.week), schedule_snapshot_id=snapshot_id)
                (rep.closed if new else rep.already_closed).append(r.game_id)
            except lg.LedgerError as e:
                rep.refused.append((r.game_id, str(e)))
    return rep
