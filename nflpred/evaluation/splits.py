"""Season splits and the lockbox guard.

Seasons are partitioned (see config [splits]): dev, validation, lockbox (sealed), live. A run declares
its *purpose*; scoring seasons outside that purpose's partition is an error. Only a `ScoredSeasons` token,
minted by `Splits.authorize`, can drive the walk-forward engine, so the guard cannot be skipped by accident.

The lockbox seasons (2024-2025) were already seen by the v0 evaluation before the lockbox existed, so they
are "mostly clean", not pristine. The live ledger from 2026 on is the only truly clean test. The one
sanctioned exception is `legacy_reproduction`, which needs a stated reason and is logged as contaminating.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..config import SplitsCfg

PURPOSES = ("dev", "validation", "lockbox", "live", "legacy_reproduction")


class SplitError(ValueError):
    pass


class LockboxError(SplitError):
    pass


@dataclass(frozen=True)
class ScoredSeasons:
    """Proof that a set of seasons was authorised for scoring. Mint via Splits.authorize()."""
    seasons: tuple[int, ...]
    purpose: str
    reason: str | None
    touches_lockbox: bool
    _token: object

    def __iter__(self):
        return iter(self.seasons)


_TOKEN = object()


class Splits:
    def __init__(self, cfg: SplitsCfg):
        self.cfg = cfg

    def _range(self, name: str) -> range:
        a, b = getattr(self.cfg, name)
        return range(a, b + 1)

    def seasons(self, name: str, max_season: int | None = None) -> list[int]:
        if name == "live":
            return list(range(self.cfg.live_start, (max_season or self.cfg.live_start) + 1))
        return list(self._range(name))

    def partition_of(self, season: int) -> str:
        for name in ("dev", "validation", "lockbox"):
            if season in self._range(name):
                return name
        return "live" if season >= self.cfg.live_start else "warmup"

    def authorize(self, seasons: Iterable[int], purpose: str, reason: str | None = None) -> ScoredSeasons:
        seasons = tuple(sorted(set(int(s) for s in seasons)))
        if purpose not in PURPOSES:
            raise SplitError(f"unknown purpose {purpose!r}; expected one of {PURPOSES}")
        if not seasons:
            raise SplitError("no seasons to score")
        parts = {s: self.partition_of(s) for s in seasons}
        touches = any(p == "lockbox" for p in parts.values())

        if purpose == "legacy_reproduction":
            if not reason:
                raise SplitError("legacy_reproduction requires an explicit reason")
        elif purpose == "lockbox":
            if not reason:
                raise LockboxError("scoring the lockbox requires an explicit reason; it may be done once")
            wrong = [s for s, p in parts.items() if p != "lockbox"]
            if wrong:
                raise SplitError(f"purpose 'lockbox' can only score lockbox seasons, got {wrong}")
        else:
            if touches:
                bad = [s for s, p in parts.items() if p == "lockbox"]
                raise LockboxError(f"seasons {bad} are in the sealed lockbox; purpose {purpose!r} may not score them")
            wrong = {s: p for s, p in parts.items() if p != purpose}
            if wrong:
                raise SplitError(f"purpose {purpose!r} cannot score seasons outside its partition: {wrong}")
        return ScoredSeasons(seasons, purpose, reason, touches, _TOKEN)
