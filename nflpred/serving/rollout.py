"""Which windows may count as missed? (decision D15, owner-approved 2026-12-14)

A game's official window [final cutoff, kickoff) is either a HELD window (an intended outcome of the owner's hold, never a failure) or an EXPECTED
production window (the system was supposed to issue an official entry and, if it did not, that is a recorded miss). The distinction is decided
only by the ledger's own hash-chained entries and the real clock, never by today's value of `official_enabled` and never by an editable file:

  rollout_started  written once, by the real clock, only while official issuance is enabled; its `activated_at` is the moment official issuance
                   actually became active. A window whose final cutoff is at or before `activated_at` is a historical held window, for ever.
  slate_armed      the owner's explicit declaration, made strictly BEFORE the slate's earliest final cutoff, that the system is expected to issue
                   official entries for exactly these (game, kickoff) pairs (action `arm`), or no longer is (action `disarm`, also before the cutoff).
                   During the supervised rollout (mode `supervised`) only armed windows are expected; every other window is held.

`classify` is the single place that applies this. The ledger (refusing a closure or an official entry), `close_due` (dry run and real run) and the
audit (re-deriving every closure, official entry and unrecorded window) all call it, so they cannot disagree. It reads entries only and writes nothing.
"""
from __future__ import annotations

from datetime import datetime

from ..predictions.types import utc

KIND_MARKER = "rollout_started"
KIND_ARMED = "slate_armed"
MODE_SUPERVISED = "supervised"
ACTIONS = ("arm", "disarm")

HELD_NOT_STARTED = "held:rollout_not_started"       # the ledger has no (valid) rollout marker: official issuance has never been activated
HELD_BEFORE_ROLLOUT = "held:before_rollout"         # the window's final cutoff is at or before the moment issuance became active
HELD_NOT_ARMED = "held:not_armed"                   # the rollout was active but this window was never armed (before its cutoff) or was disarmed
EXPECTED = "expected"

EXPLAIN = {
    HELD_NOT_STARTED: "official issuance has not been activated in this ledger (no rollout_started entry)",
    HELD_BEFORE_ROLLOUT: "the window opened at or before official issuance became active",
    HELD_NOT_ARMED: "the slate was not armed for supervised rollout before its window opened",
    EXPECTED: "an expected production window",
}


def is_held(cls: str) -> bool:
    return cls.startswith("held:")


def marker_problem(m: dict) -> str | None:
    """Why a rollout_started entry is not usable as the activation marker (None if it is)."""
    if m.get("mode") != MODE_SUPERVISED:
        return f"mode {m.get('mode')!r} is not {MODE_SUPERVISED!r}: only the supervised rollout is defined"
    if m.get("official_enabled") is not True:
        return "the marker does not record official issuance as enabled"
    try:
        utc(m["activated_at"])
    except (KeyError, ValueError, TypeError, AttributeError):
        return "the marker has no valid activation time"
    return None


def marker(entries: list[dict], *, upto_seq: int | None = None) -> dict | None:
    """The activation marker: the FIRST rollout_started entry, if it is usable. A second marker never moves the activation time."""
    for e in entries:
        if upto_seq is not None and e["seq"] >= upto_seq:
            break
        if e["kind"] == KIND_MARKER:
            return e if marker_problem(e) is None else None
    return None


def armed_by(entries: list[dict], game_id: str, kickoff_iso: str, cutoff: datetime, *, upto_seq: int | None = None) -> dict | None:
    """The slate_armed entry that currently arms (game, kickoff), or None. Only arm/disarm entries recorded strictly before the game's cutoff
    count: one written later (which the ledger refuses, and the audit reports) arms nothing."""
    cur = None
    for e in entries:
        if upto_seq is not None and e["seq"] >= upto_seq:
            break
        if e["kind"] != KIND_ARMED or e.get("action") not in ACTIONS:
            continue
        try:
            late = utc(e["recorded_at"]) >= cutoff
        except (KeyError, ValueError, TypeError, AttributeError):
            continue
        if late or not any(g.get("game_id") == game_id and g.get("kickoff_utc") == kickoff_iso for g in e.get("games", [])):
            continue
        cur = e if e["action"] == "arm" else None
    return cur


def classify(entries: list[dict], game_id: str, kickoff_iso: str, cutoff: datetime, *, upto_seq: int | None = None) -> str:
    """HELD_* or EXPECTED for the window of (game, kickoff) whose final cutoff is `cutoff`, judged from the entries with seq < upto_seq (all if None)."""
    m = marker(entries, upto_seq=upto_seq)
    if m is None:
        return HELD_NOT_STARTED
    if utc(m["activated_at"]) >= cutoff:
        return HELD_BEFORE_ROLLOUT
    a = armed_by(entries, game_id, kickoff_iso, cutoff, upto_seq=upto_seq)
    if a is None or utc(a["recorded_at"]) < utc(m["activated_at"]):
        return HELD_NOT_ARMED
    return EXPECTED


def armed_windows(entries: list[dict]) -> set[tuple[str, str]]:
    """Every (game, kickoff) that ends up armed, for comparing the two role ledgers."""
    out: dict[tuple[str, str], bool] = {}
    for e in entries:
        if e["kind"] == KIND_ARMED and e.get("action") in ACTIONS:
            for g in e.get("games", []):
                out[(g["game_id"], g["kickoff_utc"])] = e["action"] == "arm"
    return {k for k, v in out.items() if v}
