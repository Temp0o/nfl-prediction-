"""Which windows have closed, and recording the ones that were MISSED (decisions D13 and D15).

A game's official window is `final cutoff <= now < kickoff`. When the real clock passes kickoff without an official entry in a role's ledger, the window
is over for good. Two different things can have happened, and they are never confused:

  * a HELD window (official issuance off, the window opened before the rollout started, or the slate was never armed): an intended outcome, no failure.
    Nothing is written for it, ever (D15);
  * an EXPECTED window (rollout active before its cutoff and the slate armed): the system was supposed to issue, did not, and that is a recorded miss.

`close_due` writes one permanent `window_closed` entry per EXPECTED window only. It asks `rollout.classify` (the same function the ledger and the audit use)
so a dry run and a real run cannot disagree. The ledger itself decides whether it may write (real clock only, only after kickoff, never for a game with an
official entry, idempotent). It reads a schedule and writes nothing but those entries; it builds no prediction, so it has no way to fill a window in.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from ..predictions.types import iso, utc
from . import ledger as lg
from . import rollout


def entry_time(e: dict) -> str | None:
    return {"registration": e.get("registered_at"), "prediction": e.get("written_at"), "window_closed": e.get("recorded_at"),
            rollout.KIND_MARKER: e.get("activated_at"), rollout.KIND_ARMED: e.get("recorded_at")}.get(e.get("kind"))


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
    held: list[tuple[str, str]] = field(default_factory=list)          # (game_id, why): held windows, never recorded as missed
    refused: list[tuple[str, str]] = field(default_factory=list)
    none_due: bool = False
    issuance_held: bool = False


def close_due(ledger: lg.Ledger, dim_game: pd.DataFrame, snapshot_id: str, *, dry_run: bool = False) -> CloseReport:
    """Close every EXPECTED due window that is not already closed and has no official entry. Held windows are reported, never written.
    `dry_run` only reports what would be written; both paths use `rollout.classify`."""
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
    rep.issuance_held = not ledger.policy.official_enabled
    mins = lg.pd_minutes(ledger.policy.final_minutes_before_kickoff)
    for r in due.itertuples(index=False):
        ko = utc(pd.Timestamp(r.kickoff_utc).to_pydatetime())
        key = (r.game_id, iso(ko))
        if key in official:
            rep.has_official.append(r.game_id)
        elif key in closed:
            rep.already_closed.append(r.game_id)
        elif rep.issuance_held:
            rep.held.append((r.game_id, "official issuance is held (official_enabled = false)"))
        else:
            cls = rollout.classify(entries, r.game_id, key[1], ko - mins)
            if cls != rollout.EXPECTED:
                rep.held.append((r.game_id, rollout.EXPLAIN[cls]))
            elif dry_run:
                rep.closed.append(r.game_id)
            else:
                try:
                    _, new = ledger.close_window(r.game_id, ko, season=int(r.season), week=int(r.week), schedule_snapshot_id=snapshot_id)
                    (rep.closed if new else rep.already_closed).append(r.game_id)
                except lg.LedgerError as e:
                    rep.refused.append((r.game_id, str(e)))
    return rep
