"""Phase 2 scoring windows on top of the Phase 0 guard.

tune (2009-2015) and confirm (2016-2021) are Phase 0 'dev'; validation (2022-2023) is Phase 0 'validation'; live (2026+)
is informational only. The contaminated seasons (2024-2025: inspected before any lockbox existed) are never scored in
Phase 2 and have no authorisation path here: a clean untouched evaluation needs the owner's explicit decision.
"""
from __future__ import annotations

from ..config import Config
from ..features.config import Phase2Cfg
from .splits import ScoredSeasons, Splits

PURPOSE = {"tune": "dev", "confirm": "dev", "validation": "validation", "live": "live"}


class Phase2ScopeError(PermissionError):
    pass


def authorize_window(cfg: Config, p2: Phase2Cfg, window: str, reason: str, *, live_through: int | None = None) -> ScoredSeasons:
    if window == "contaminated":
        raise Phase2ScopeError("2024-2025 are contaminated (inspected before any lockbox existed) and are not scored in Phase 2; "
                               "a genuinely clean evaluation needs an explicit decision from the project owner")
    if window not in PURPOSE:
        raise Phase2ScopeError(f"unknown Phase 2 window {window!r}; expected one of {sorted(PURPOSE)}")
    if not reason:
        raise Phase2ScopeError("a reason is required to authorise scoring")
    if window == "live":
        if live_through is None or live_through < p2.live_start:
            raise Phase2ScopeError("live scoring needs live_through >= the live start season")
        seasons = range(p2.live_start, live_through + 1)
    else:
        seasons = p2.seasons(window)
    return Splits(cfg.splits).authorize(seasons, PURPOSE[window], reason)
