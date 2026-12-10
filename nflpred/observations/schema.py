"""Schema of a user-provided observation (a fact someone reports about a team, player or game).

An observation records WHO said it (`source`), WHEN it was entered into the system (`entered_at`, set by the system, never by the user), WHEN
the user says it became known (`stated_known_at`, a claim) and how much it has been checked (`verification`). What can be USED is decided by
`observations.asof`, which computes availability from `entered_at`; the user's claim can only make an observation LATER, never earlier.

An injury observation never defaults to healthy: the absence of an observation is `UNKNOWN`, and `HEALTHY` must be stated explicitly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

from ..predictions.types import ContractError, utc

OBS_PREFIX = "obs-"
SOURCES = ("user", "llm_extracted", "official_feed")
VERIFICATION = ("unverified", "user_verified", "source_verified")
KINDS = ("injury_status", "starter_report", "weather", "lineup_note", "other")
INJURY_STATES = ("OUT", "DOUBTFUL", "QUESTIONABLE", "PROBABLE", "HEALTHY", "UNKNOWN")


@dataclass(frozen=True)
class Observation:
    obs_id: str
    kind: str
    game_id: str | None
    team: str | None
    player_id: str | None
    value: str | float | None          # e.g. an injury state for `injury_status`; None means "no value reported", never 0
    source: str
    entered_at: datetime               # system clock at entry (UTC); authoritative
    stated_known_at: datetime | None = None   # the user's CLAIM of when it became known; can delay availability, never advance it
    verification: str = "unverified"
    text: str = ""

    def __post_init__(self) -> None:
        if not self.obs_id.startswith(OBS_PREFIX):
            raise ContractError(f"an observation id must start with {OBS_PREFIX!r}")
        if self.kind not in KINDS:
            raise ContractError(f"kind must be one of {KINDS}")
        if self.source not in SOURCES:
            raise ContractError(f"source must be one of {SOURCES}")
        if self.verification not in VERIFICATION:
            raise ContractError(f"verification must be one of {VERIFICATION}")
        if self.source == "llm_extracted" and self.verification != "unverified":
            raise ContractError("an llm_extracted observation can only be 'unverified' until a person or a source verifies it as a new observation")
        if isinstance(self.value, float) and not math.isfinite(self.value):
            raise ContractError("an observation value cannot be NaN or infinite")
        if self.kind == "injury_status" and self.value not in INJURY_STATES:
            raise ContractError(f"an injury_status value must be one of {INJURY_STATES}")
        if self.kind == "injury_status" and not (self.player_id and self.team):
            raise ContractError("an injury_status observation names a team and a player")
        object.__setattr__(self, "entered_at", utc(self.entered_at))
        if self.stated_known_at is not None:
            object.__setattr__(self, "stated_known_at", utc(self.stated_known_at))
