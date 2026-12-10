"""As-of rules for user-provided observations (pure functions over values; no store, no clock).

Effective availability = max(entered_at, stated_known_at): a person cannot make information available EARLIER than the moment it was
entered, however the claim is worded. A strict backtest at cutoff T may use an observation only if its effective availability is strictly
before T. Official predictions additionally accept only verified observations; unverified and LLM-extracted ones are for scenarios and
for display, never for an official forecast. Excluded observations are returned with a reason, not dropped silently.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from ..data.asof import LeakageError
from ..predictions.types import utc
from .schema import Observation

OFFICIAL_VERIFICATION = ("user_verified", "source_verified")


def effective_known_at(o: Observation) -> datetime:
    return o.entered_at if o.stated_known_at is None else max(o.entered_at, o.stated_known_at)


@dataclass(frozen=True)
class Exclusion:
    obs_id: str
    reason: str


def partition(observations: Iterable[Observation], cutoff: datetime, *, purpose: str) -> tuple[tuple[Observation, ...], tuple[Exclusion, ...]]:
    """Split into (usable, excluded-with-reason) for `purpose` in {"official", "scenario"}. Deterministic order (by availability, then id)."""
    if purpose not in ("official", "scenario"):
        raise ValueError("purpose must be 'official' or 'scenario'")
    cutoff = utc(cutoff)
    use, out = [], []
    for o in sorted(observations, key=lambda o: (effective_known_at(o), o.obs_id)):
        if effective_known_at(o) >= cutoff:
            out.append(Exclusion(o.obs_id, f"not known strictly before the cutoff (effective availability {effective_known_at(o).isoformat()})"))
        elif purpose == "official" and o.verification not in OFFICIAL_VERIFICATION:
            out.append(Exclusion(o.obs_id, f"verification {o.verification!r} is not accepted for an official prediction"))
        elif purpose == "official" and o.source == "llm_extracted":
            out.append(Exclusion(o.obs_id, "llm_extracted observations never enter an official prediction"))
        else:
            use.append(o)
    return tuple(use), tuple(out)


def assert_all_known_before(observations: Iterable[Observation], cutoff: datetime) -> None:
    """Guard for code about to hand observations to a model: raises LeakageError if any is not known strictly before the cutoff."""
    cutoff = utc(cutoff)
    late = [o.obs_id for o in observations if effective_known_at(o) >= cutoff]
    if late:
        raise LeakageError(f"observations {late} were not known strictly before the cutoff {cutoff.isoformat()}")


def injury_state(observations: Iterable[Observation], team: str, player_id: str, cutoff: datetime, *, purpose: str = "official") -> str:
    """Latest usable injury state of a player at the cutoff. With no usable observation the answer is UNKNOWN, never HEALTHY."""
    use, _ = partition((o for o in observations if o.kind == "injury_status" and o.team == team and o.player_id == player_id), cutoff, purpose=purpose)
    return str(use[-1].value) if use else "UNKNOWN"
